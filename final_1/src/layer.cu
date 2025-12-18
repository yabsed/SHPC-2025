#include "layer.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <cfloat>

// ============================================================================
// Macros & Helper Functions
// ============================================================================

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))
#define TILE_SIZE 32
#define WARP_SIZE 32

// Vectorized Memory Access Helper
#define FETCH_FLOAT4(pointer) (reinterpret_cast<const float4*>(&(pointer))[0])
#define STORE_FLOAT4(pointer, value) (reinterpret_cast<float4*>(&(pointer))[0] = value)

// Warp Reduce Sum
__device__ inline float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Block Reduce Sum
__device__ inline float block_reduce_sum(float val) {
    static __shared__ float shared[32]; 
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);

    return val;
}

// ============================================================================
// 1. High-Performance MatMul Transposed (Tiled + Register Blocking + Double Buffering)
// ============================================================================

// C = A × B^T where A is (M, K) and B is (N, K) stored row-major
// Each block computes a 128×128 tile of C
// Each thread computes an 8×8 sub-tile
// Double buffering hides memory latency

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8

// ============================================================================
// Fused RMSNorm + MatMul Transposed Kernel
// ============================================================================
// Step 1: Compute inverse RMS for each row (lightweight kernel)
__global__ void compute_inv_rms_kernel(const float* __restrict__ x, 
                                       float* __restrict__ inv_rms,
                                       float eps, int M, int K) {
    int row = blockIdx.x;
    if (row >= M) return;
    
    int tid = threadIdx.x;
    extern __shared__ float sdata[];
    
    const float* x_row = x + row * K;
    float sum_sq = 0.0f;
    
    // Vectorized accumulation
    int vec_loop = K / 4;
    const float4* x_vec = reinterpret_cast<const float4*>(x_row);
    
    for (int i = tid; i < vec_loop; i += blockDim.x) {
        float4 v = x_vec[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = vec_loop * 4 + tid; i < K; i += blockDim.x) {
        float val = x_row[i];
        sum_sq += val * val;
    }
    
    sdata[tid] = sum_sq;
    __syncthreads();
    
    // Reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    
    if (tid == 0) {
        inv_rms[row] = rsqrtf(sdata[0] / K + eps);
    }
}

// Step 2: Fused RMSNorm + MatMul Transposed
// C = (A * inv_rms * weight) × B^T
// where inv_rms[i] is precomputed per row, weight[k] is RMSNorm weight
__global__ __launch_bounds__(256)
void rms_norm_matmul_transposed_kernel(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       const float* __restrict__ inv_rms,
                                       const float* __restrict__ rms_weight,
                                       float* __restrict__ C,
                                       int M, int K, int N) {
    // Shared memory with double buffering
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];
    // Cache inv_rms for rows in this block
    __shared__ float inv_rms_cache[BM];

    float accum[TM][TN] = {0.0f};

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int A_row_base = by * BM;
    int B_row_base = bx * BN;

    // Load inv_rms for this block's rows
    if (tid < BM) {
        int g_r = A_row_base + tid;
        inv_rms_cache[tid] = (g_r < M) ? inv_rms[g_r] : 0.0f;
    }
    __syncthreads();

    int write_idx = 0;
    int read_idx = 0;

    int t_row = tid / 2;
    int t_col = (tid % 2) * 8;

    // Load first tile with RMSNorm applied
    {
        int row = t_row;
        int col = t_col;
        int g_r = A_row_base + row;
        int g_c = col;

        if (g_r < M && g_c + 7 < K) {
            float scale = inv_rms_cache[row];
            float4 v1 = reinterpret_cast<const float4*>(&A[g_r * K + g_c])[0];
            float4 v2 = reinterpret_cast<const float4*>(&A[g_r * K + g_c + 4])[0];
            float4 w1 = reinterpret_cast<const float4*>(&rms_weight[g_c])[0];
            float4 w2 = reinterpret_cast<const float4*>(&rms_weight[g_c + 4])[0];
            // Apply RMSNorm: x * inv_rms * weight
            As[0][col + 0][row] = v1.x * scale * w1.x;
            As[0][col + 1][row] = v1.y * scale * w1.y;
            As[0][col + 2][row] = v1.z * scale * w1.z;
            As[0][col + 3][row] = v1.w * scale * w1.w;
            As[0][col + 4][row] = v2.x * scale * w2.x;
            As[0][col + 5][row] = v2.y * scale * w2.y;
            As[0][col + 6][row] = v2.z * scale * w2.z;
            As[0][col + 7][row] = v2.w * scale * w2.w;
        } else if (g_r < M) {
            float scale = inv_rms_cache[row];
            for (int i = 0; i < 8; ++i) {
                int gc = g_c + i;
                As[0][col + i][row] = (gc < K) ? A[g_r * K + gc] * scale * rms_weight[gc] : 0.0f;
            }
        } else {
            for (int i = 0; i < 8; ++i) As[0][col + i][row] = 0.0f;
        }

        int g_n = B_row_base + row;
        int g_k = col;
        if (g_n < N && g_k + 7 < K) {
            float4 v1 = reinterpret_cast<const float4*>(&B[g_n * K + g_k])[0];
            float4 v2 = reinterpret_cast<const float4*>(&B[g_n * K + g_k + 4])[0];
            Bs[0][col + 0][row] = v1.x; Bs[0][col + 1][row] = v1.y;
            Bs[0][col + 2][row] = v1.z; Bs[0][col + 3][row] = v1.w;
            Bs[0][col + 4][row] = v2.x; Bs[0][col + 5][row] = v2.y;
            Bs[0][col + 6][row] = v2.z; Bs[0][col + 7][row] = v2.w;
        } else if (g_n < N) {
            for (int i = 0; i < 8; ++i) {
                int gk = g_k + i;
                Bs[0][col + i][row] = (gk < K) ? B[g_n * K + gk] : 0.0f;
            }
        } else {
            for (int i = 0; i < 8; ++i) Bs[0][col + i][row] = 0.0f;
        }
    }
    __syncthreads();

    // Main loop
    for (int k = BK; k < K; k += BK) {
        write_idx = 1 - read_idx;

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    accum[r][c] += As[read_idx][kk][threadIdx.y * TM + r] *
                                   Bs[read_idx][kk][threadIdx.x * TN + c];
                }
            }
        }

        // Load next A tile with RMSNorm
        {
            int row = t_row;
            int col = t_col;
            int g_r = A_row_base + row;
            int g_c = k + col;

            if (g_r < M && g_c + 7 < K) {
                float scale = inv_rms_cache[row];
                float4 v1 = reinterpret_cast<const float4*>(&A[g_r * K + g_c])[0];
                float4 v2 = reinterpret_cast<const float4*>(&A[g_r * K + g_c + 4])[0];
                float4 w1 = reinterpret_cast<const float4*>(&rms_weight[g_c])[0];
                float4 w2 = reinterpret_cast<const float4*>(&rms_weight[g_c + 4])[0];
                As[write_idx][col + 0][row] = v1.x * scale * w1.x;
                As[write_idx][col + 1][row] = v1.y * scale * w1.y;
                As[write_idx][col + 2][row] = v1.z * scale * w1.z;
                As[write_idx][col + 3][row] = v1.w * scale * w1.w;
                As[write_idx][col + 4][row] = v2.x * scale * w2.x;
                As[write_idx][col + 5][row] = v2.y * scale * w2.y;
                As[write_idx][col + 6][row] = v2.z * scale * w2.z;
                As[write_idx][col + 7][row] = v2.w * scale * w2.w;
            } else if (g_r < M) {
                float scale = inv_rms_cache[row];
                for (int i = 0; i < 8; ++i) {
                    int gc = g_c + i;
                    As[write_idx][col + i][row] = (gc < K) ? A[g_r * K + gc] * scale * rms_weight[gc] : 0.0f;
                }
            } else {
                for (int i = 0; i < 8; ++i) As[write_idx][col + i][row] = 0.0f;
            }
        }

        // Load next B tile
        {
            int row = t_row;
            int col = t_col;
            int g_n = B_row_base + row;
            int g_k = k + col;

            if (g_n < N && g_k + 7 < K) {
                float4 v1 = reinterpret_cast<const float4*>(&B[g_n * K + g_k])[0];
                float4 v2 = reinterpret_cast<const float4*>(&B[g_n * K + g_k + 4])[0];
                Bs[write_idx][col + 0][row] = v1.x; Bs[write_idx][col + 1][row] = v1.y;
                Bs[write_idx][col + 2][row] = v1.z; Bs[write_idx][col + 3][row] = v1.w;
                Bs[write_idx][col + 4][row] = v2.x; Bs[write_idx][col + 5][row] = v2.y;
                Bs[write_idx][col + 6][row] = v2.z; Bs[write_idx][col + 7][row] = v2.w;
            } else if (g_n < N) {
                for (int i = 0; i < 8; ++i) {
                    int gk = g_k + i;
                    Bs[write_idx][col + i][row] = (gk < K) ? B[g_n * K + gk] : 0.0f;
                }
            } else {
                for (int i = 0; i < 8; ++i) Bs[write_idx][col + i][row] = 0.0f;
            }
        }

        __syncthreads();
        read_idx = write_idx;
    }

    // Process last tile
    #pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                accum[r][c] += As[read_idx][kk][threadIdx.y * TM + r] *
                               Bs[read_idx][kk][threadIdx.x * TN + c];
            }
        }
    }

    // Write results
    int g_row_start = by * BM + threadIdx.y * TM;
    int g_col_start = bx * BN + threadIdx.x * TN;

    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
            int g_r = g_row_start + r;
            int g_c = g_col_start + c;
            if (g_r < M && g_c < N) {
                C[g_r * N + g_c] = accum[r][c];
            }
        }
    }
}

// ============================================================================
// Original MatMul Transposed (without RMSNorm fusion)
// ============================================================================

__global__ __launch_bounds__(256)
void matmul_transposed_tiled_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int K, int N) {
    // Shared memory with double buffering
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    // Accumulators in registers (8×8 per thread)
    float accum[TM][TN] = {0.0f};

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int A_row_base = by * BM;
    int B_row_base = bx * BN;  // B is (N, K), so this is the N dimension

    int write_idx = 0;
    int read_idx = 0;

    // Vectorized loading indices
    int t_row = tid / 2;       // 0..127
    int t_col = (tid % 2) * 8; // 0 or 8

    // Load first tile into buffer 0
    {
        // Load A tile
        int row = t_row;
        int col = t_col;
        int g_r = A_row_base + row;
        int g_c = col;

        if (g_r < M) {
            float4 v1 = reinterpret_cast<const float4*>(&A[g_r * K + g_c])[0];
            float4 v2 = reinterpret_cast<const float4*>(&A[g_r * K + g_c + 4])[0];
            As[0][col + 0][row] = v1.x; As[0][col + 1][row] = v1.y;
            As[0][col + 2][row] = v1.z; As[0][col + 3][row] = v1.w;
            As[0][col + 4][row] = v2.x; As[0][col + 5][row] = v2.y;
            As[0][col + 6][row] = v2.z; As[0][col + 7][row] = v2.w;
        } else {
            for (int i = 0; i < 8; ++i) As[0][col + i][row] = 0.0f;
        }

        // Load B tile
        int g_n = B_row_base + row;
        int g_k = col;

        if (g_n < N) {
            float4 v1 = reinterpret_cast<const float4*>(&B[g_n * K + g_k])[0];
            float4 v2 = reinterpret_cast<const float4*>(&B[g_n * K + g_k + 4])[0];
            Bs[0][col + 0][row] = v1.x; Bs[0][col + 1][row] = v1.y;
            Bs[0][col + 2][row] = v1.z; Bs[0][col + 3][row] = v1.w;
            Bs[0][col + 4][row] = v2.x; Bs[0][col + 5][row] = v2.y;
            Bs[0][col + 6][row] = v2.z; Bs[0][col + 7][row] = v2.w;
        } else {
            for (int i = 0; i < 8; ++i) Bs[0][col + i][row] = 0.0f;
        }
    }

    __syncthreads();

    // Main loop over K dimension
    for (int k = BK; k < K; k += BK) {
        write_idx = 1 - read_idx;

        // Compute using current buffer
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    accum[r][c] += As[read_idx][kk][threadIdx.y * TM + r] *
                                   Bs[read_idx][kk][threadIdx.x * TN + c];
                }
            }
        }

        // Load next A tile
        {
            int row = t_row;
            int col = t_col;
            int g_r = A_row_base + row;
            int g_c = k + col; // Next tile

            if (g_r < M && g_c < K) { // Check K boundary for safety
                float4 v1 = reinterpret_cast<const float4*>(&A[g_r * K + g_c])[0];
                float4 v2 = reinterpret_cast<const float4*>(&A[g_r * K + g_c + 4])[0];
                As[write_idx][col + 0][row] = v1.x; As[write_idx][col + 1][row] = v1.y;
                As[write_idx][col + 2][row] = v1.z; As[write_idx][col + 3][row] = v1.w;
                As[write_idx][col + 4][row] = v2.x; As[write_idx][col + 5][row] = v2.y;
                As[write_idx][col + 6][row] = v2.z; As[write_idx][col + 7][row] = v2.w;
            } else {
                for (int i = 0; i < 8; ++i) As[write_idx][col + i][row] = 0.0f;
            }
        }

        // Load next B tile
        {
            int row = t_row;
            int col = t_col;
            int g_n = B_row_base + row;
            int g_k = k + col; // Next tile

            if (g_n < N && g_k < K) {
                float4 v1 = reinterpret_cast<const float4*>(&B[g_n * K + g_k])[0];
                float4 v2 = reinterpret_cast<const float4*>(&B[g_n * K + g_k + 4])[0];
                Bs[write_idx][col + 0][row] = v1.x; Bs[write_idx][col + 1][row] = v1.y;
                Bs[write_idx][col + 2][row] = v1.z; Bs[write_idx][col + 3][row] = v1.w;
                Bs[write_idx][col + 4][row] = v2.x; Bs[write_idx][col + 5][row] = v2.y;
                Bs[write_idx][col + 6][row] = v2.z; Bs[write_idx][col + 7][row] = v2.w;
            } else {
                for (int i = 0; i < 8; ++i) Bs[write_idx][col + i][row] = 0.0f;
            }
        }

        __syncthreads();
        read_idx = write_idx;
    }

    // Process last tile
    #pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                accum[r][c] += As[read_idx][kk][threadIdx.y * TM + r] *
                               Bs[read_idx][kk][threadIdx.x * TN + c];
            }
        }
    }

    // Write results to global memory
    int g_row_start = by * BM + threadIdx.y * TM;
    int g_col_start = bx * BN + threadIdx.x * TN;

    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
            int g_r = g_row_start + r;
            int g_c = g_col_start + c;
            if (g_r < M && g_c < N) {
                C[g_r * N + g_c] = accum[r][c];
            }
        }
    }
}

// ============================================================================
// 2. Tiled Matrix Multiplication (Attention)
// ============================================================================

// Standard Tiling with Coalesced Loading + Unrolling
// Grid: (CEIL(N/32), CEIL(M/32)), Block: (32, 32)
__global__ void matmul_tiled_kernel(const float* __restrict__ A, 
                                    const float* __restrict__ B, 
                                    float* __restrict__ C, 
                                    int M, int K, int N) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float acc = 0.0f;

    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        int tile_k = t * TILE_SIZE;

        // Load A (Coalesced)
        if (row < M && (tile_k + tx) < K) {
            As[ty][tx] = A[row * K + tile_k + tx];
        } else {
            As[ty][tx] = 0.0f;
        }

        // Load B (Coalesced)
        if ((tile_k + ty) < K && col < N) {
            Bs[ty][tx] = B[(tile_k + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Compute (Unrolled for ILP)
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// ============================================================================
// 3. Vectorized Element-wise Kernels
// ============================================================================

#define VEC_KERNEL_BINARY(name, op) \
__global__ void name##_kernel_vec(const float* a, const float* b, float* c, size_t n) { \
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4; \
    if (idx + 3 < n) { \
        float4 va = FETCH_FLOAT4(a[idx]), vb = FETCH_FLOAT4(b[idx]); \
        STORE_FLOAT4(c[idx], make_float4(va.x op vb.x, va.y op vb.y, va.z op vb.z, va.w op vb.w)); \
    } else for (int i = idx; i < n && i < idx + 4; i++) c[i] = a[i] op b[i]; \
}

#define VEC_KERNEL_SCALAR(name, op) \
__global__ void name##_scalar_kernel_vec(const float* a, float b, float* c, size_t n) { \
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4; \
    if (idx + 3 < n) { \
        float4 va = FETCH_FLOAT4(a[idx]); \
        STORE_FLOAT4(c[idx], make_float4(va.x op b, va.y op b, va.z op b, va.w op b)); \
    } else for (int i = idx; i < n && i < idx + 4; i++) c[i] = a[i] op b; \
}

VEC_KERNEL_BINARY(add, +)
VEC_KERNEL_SCALAR(add, +)
VEC_KERNEL_BINARY(mul, *)
VEC_KERNEL_SCALAR(mul, *)

__global__ void silu_kernel_vec(const float* x, float* y, size_t n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 vx = FETCH_FLOAT4(x[idx]);
        STORE_FLOAT4(y[idx], make_float4(
            vx.x / (1.0f + expf(-vx.x)), vx.y / (1.0f + expf(-vx.y)),
            vx.z / (1.0f + expf(-vx.z)), vx.w / (1.0f + expf(-vx.w))));
    } else for (int i = idx; i < n && i < idx + 4; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

// ============================================================================
// Fused Kernels for Reduced Memory Bandwidth
// ============================================================================

// Fused SiLU + Element-wise Multiply: out = silu(gate) * up
// Eliminates intermediate storage for silu result
__global__ void silu_mul_kernel_vec(const float* gate, const float* up, float* out, size_t n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 vgate = FETCH_FLOAT4(gate[idx]);
        float4 vup = FETCH_FLOAT4(up[idx]);
        float4 vout;
        // SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
        vout.x = (vgate.x / (1.0f + expf(-vgate.x))) * vup.x;
        vout.y = (vgate.y / (1.0f + expf(-vgate.y))) * vup.y;
        vout.z = (vgate.z / (1.0f + expf(-vgate.z))) * vup.z;
        vout.w = (vgate.w / (1.0f + expf(-vgate.w))) * vup.w;
        STORE_FLOAT4(out[idx], vout);
    } else {
        for (int i = idx; i < n && i < idx + 4; i++) {
            float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }
}

__global__ void sigmoid_kernel_vec(const float* x, float* y, size_t n) {
    size_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 vx = FETCH_FLOAT4(x[idx]);
        float4 vy;
        vy.x = 1.0f / (1.0f + expf(-vx.x));
        vy.y = 1.0f / (1.0f + expf(-vx.y));
        vy.z = 1.0f / (1.0f + expf(-vx.z));
        vy.w = 1.0f / (1.0f + expf(-vx.w));
        STORE_FLOAT4(y[idx], vy);
    } else {
        for (size_t i = idx; i < n && i < idx + 4; i++) {
            y[i] = 1.0f / (1.0f + expf(-x[i]));
        }
    }
}

// 4. Optimized RMS Norm (Vectorized Load + ILP)
__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    // ILP: Use local accumulator
    float sum_sq = 0.0f;
    
    int vec_loop = hidden_size / 4;
    int stride = blockDim.x;
    
    const float4* x_vec = reinterpret_cast<const float4*>(x + row * hidden_size);
    
    for (int i = tid; i < vec_loop; i += stride) {
        float4 v = x_vec[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    
    for (int i = vec_loop * 4 + tid; i < hidden_size; i += stride) {
        float val = x[row * hidden_size + i];
        sum_sq += val * val;
    }

    sdata[tid] = sum_sq;
    __syncthreads();

    // Reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    float rms = rsqrtf(sdata[0] / hidden_size + eps);

    // Write back (Vectorized)
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* y_vec = reinterpret_cast<float4*>(y + row * hidden_size);

    for (int i = tid; i < vec_loop; i += stride) {
        float4 vx = x_vec[i];
        float4 vw = w_vec[i];
        float4 vy;
        vy.x = vx.x * rms * vw.x;
        vy.y = vx.y * rms * vw.y;
        vy.z = vx.z * rms * vw.z;
        vy.w = vx.w * rms * vw.w;
        y_vec[i] = vy;
    }
    
    for (int i = vec_loop * 4 + tid; i < hidden_size; i += stride) {
        y[row * hidden_size + i] = (x[row * hidden_size + i] * rms) * weight[i];
    }
}

// 5. Optimized Softmax with float4 Vectorization
__global__ void softmax_kernel(const float* x, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    const float* x_row = x + row * hidden_size;
    float* y_row = y + row * hidden_size;
    
    int vec_size = hidden_size / 4;
    const float4* x_vec = reinterpret_cast<const float4*>(x_row);
    float4* y_vec = reinterpret_cast<float4*>(y_row);

    // Phase 1: Find max (vectorized)
    float local_max = -FLT_MAX;
    for (int i = tid; i < vec_size; i += blockDim.x) {
        float4 v = x_vec[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    // Handle remainder
    for (int i = vec_size * 4 + tid; i < hidden_size; i += blockDim.x) {
        local_max = fmaxf(local_max, x_row[i]);
    }
    sdata[tid] = local_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();

    // Phase 2: Compute exp and sum (vectorized)
    float local_sum = 0.0f;
    for (int i = tid; i < vec_size; i += blockDim.x) {
        float4 vx = x_vec[i];
        float4 vy;
        vy.x = expf(vx.x - max_val);
        vy.y = expf(vx.y - max_val);
        vy.z = expf(vx.z - max_val);
        vy.w = expf(vx.w - max_val);
        y_vec[i] = vy;
        local_sum += vy.x + vy.y + vy.z + vy.w;
    }
    // Handle remainder
    for (int i = vec_size * 4 + tid; i < hidden_size; i += blockDim.x) {
        float val = expf(x_row[i] - max_val);
        y_row[i] = val;
        local_sum += val;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float sum_val = sdata[0];
    
    float inv_sum = 1.0f / sum_val;
    
    // Phase 3: Normalize (vectorized)
    for (int i = tid; i < vec_size; i += blockDim.x) {
        float4 vy = y_vec[i];
        vy.x *= inv_sum;
        vy.y *= inv_sum;
        vy.z *= inv_sum;
        vy.w *= inv_sum;
        y_vec[i] = vy;
    }
    // Handle remainder
    for (int i = vec_size * 4 + tid; i < hidden_size; i += blockDim.x) {
        y_row[i] *= inv_sum;
    }
}

// 6. RoPE Kernels
__global__ void compute_rope_kernel(int head_dim, size_t max_seq_len, float theta, float* cos, float* sin) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= max_seq_len) return;

    for (int i = 0; i < head_dim / 2; i++) {
        float angle = pos / powf(theta, (float)(2 * i) / head_dim);
        float c = cosf(angle), s = sinf(angle);
        cos[pos * head_dim + i] = c; cos[pos * head_dim + i + head_dim/2] = c;
        sin[pos * head_dim + i] = s; sin[pos * head_dim + i + head_dim/2] = s;
    }
}

__global__ void apply_rope_kernel(float* q, float* k, const float* cos, const float* sin,
                                  int batch, int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    size_t total_q = (size_t)batch * num_q_heads * seq_len * half_dim;
    size_t total_k = (size_t)batch * num_kv_heads * seq_len * half_dim;

    if (idx < total_q) {
        int d = idx % half_dim, s = (idx / half_dim) % seq_len;
        int h = (idx / half_dim / seq_len) % num_q_heads, b = idx / half_dim / seq_len / num_q_heads;
        int base = ((b * num_q_heads + h) * seq_len + s) * head_dim;
        float c = cos[s * head_dim + d], sv = sin[s * head_dim + d];
        float q1 = q[base + d], q2 = q[base + d + half_dim];
        q[base + d] = q1 * c - q2 * sv;
        q[base + d + half_dim] = q2 * c + q1 * sv;
    }
    if (idx < total_k) {
        int d = idx % half_dim, s = (idx / half_dim) % seq_len;
        int h = (idx / half_dim / seq_len) % num_kv_heads, b = idx / half_dim / seq_len / num_kv_heads;
        int base = ((b * num_kv_heads + h) * seq_len + s) * head_dim;
        float c = cos[s * head_dim + d], sv = sin[s * head_dim + d];
        float k1 = k[base + d], k2 = k[base + d + half_dim];
        k[base + d] = k1 * c - k2 * sv;
        k[base + d + half_dim] = k2 * c + k1 * sv;
    }
}

__global__ void repeat_kv_kernel(const float* x, float* y, 
                                 int batch, int num_kv_heads, int n_rep, int seq_len, int head_dim) {
    // Vectorized: each thread processes 4 consecutive elements in head_dim
    size_t vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int head_dim_vec = head_dim / 4;
    size_t total_vec = (size_t)batch * num_kv_heads * n_rep * seq_len * head_dim_vec;
    
    if (vec_idx >= total_vec) return;
    
    int d_vec = vec_idx % head_dim_vec;
    size_t rem = vec_idx / head_dim_vec;
    int s = rem % seq_len;
    rem /= seq_len;  // skip n_rep dimension
    int h = (rem / n_rep) % num_kv_heads;
    int b = rem / n_rep / num_kv_heads;
    
    size_t src_offset = ((b * num_kv_heads + h) * seq_len + s) * head_dim + d_vec * 4;
    size_t dst_offset = vec_idx * 4;
    
    float4 val = FETCH_FLOAT4(x[src_offset]);
    STORE_FLOAT4(y[dst_offset], val);
}

__global__ void causal_conv1d_kernel(const float* x, const float* weight, const float* bias, float* y,
                                     int batch, int channels, int seq_len, int kernel_size) {
    int s = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, b = blockIdx.z;
    if (s >= seq_len) return;
    
    float sum = bias ? bias[c] : 0.0f;
    for (int k = 0; k < kernel_size; k++) {
        int pos = s - (kernel_size - 1) + k;
        if (pos >= 0) sum += x[(b * channels + c) * seq_len + pos] * weight[c * kernel_size + k];
    }
    y[(b * channels + c) * seq_len + s] = sum;
}

// ============================================================================
// Tensor Operations Implementation (Host Launchers)
// ============================================================================

namespace tensor_ops {

void matmul(const Tensor& a, const Tensor& b, Tensor& c) {
    int M = a.size(0), K = a.size(1), N = b.size(1);
    dim3 block(TILE_SIZE, TILE_SIZE), grid(CEIL_DIV(N, TILE_SIZE), CEIL_DIV(M, TILE_SIZE));
    matmul_tiled_kernel<<<grid, block>>>(a.data(), b.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    int M = a.size(0), K = a.size(1), N = b.size(0);
    dim3 block(16, 16), grid(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    matmul_transposed_tiled_kernel<<<grid, block, 0, stream>>>(a.data(), b.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

// Fused RMSNorm + MatMul Transposed: C = RMSNorm(A, weight, eps) × B^T
// Eliminates intermediate RMSNorm output buffer
void rms_norm_matmul_transposed(const Tensor& a, const Tensor& b, 
                                 const Tensor& rms_weight, float eps,
                                 Tensor& c, float* inv_rms_buffer, cudaStream_t stream) {
    int M = a.size(0), K = a.size(1), N = b.size(0);
    
    // Step 1: Compute inverse RMS for each row
    int threads = std::min(256, (K <= 256 ? 256 : K <= 512 ? 512 : 1024));
    compute_inv_rms_kernel<<<M, threads, threads * sizeof(float), stream>>>(
        a.data(), inv_rms_buffer, eps, M, K);
    
    // Step 2: Fused RMSNorm + MatMul
    dim3 block(16, 16), grid(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    rms_norm_matmul_transposed_kernel<<<grid, block, 0, stream>>>(
        a.data(), b.data(), inv_rms_buffer, rms_weight.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

// Compute only inv_rms (for reuse across multiple matmuls)
void compute_inv_rms(const Tensor& a, float eps, float* inv_rms_buffer, cudaStream_t stream) {
    int M = a.size(0), K = a.size(1);
    int threads = std::min(256, (K <= 256 ? 256 : K <= 512 ? 512 : 1024));
    compute_inv_rms_kernel<<<M, threads, threads * sizeof(float), stream>>>(
        a.data(), inv_rms_buffer, eps, M, K);
    CHECK_CUDA(cudaGetLastError());
}

// MatMul with precomputed inv_rms: C = (A * inv_rms * weight) × B^T
void matmul_transposed_with_rms(const Tensor& a, const Tensor& b,
                                 const float* inv_rms_buffer, const Tensor& rms_weight,
                                 Tensor& c, cudaStream_t stream) {
    int M = a.size(0), K = a.size(1), N = b.size(0);
    dim3 block(16, 16), grid(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    rms_norm_matmul_transposed_kernel<<<grid, block, 0, stream>>>(
        a.data(), b.data(), inv_rms_buffer, rms_weight.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

#define VEC_LAUNCH(kernel, n, ...) \
    kernel<<<CEIL_DIV(CEIL_DIV(n, 4), 256), 256, 0, stream>>>(__VA_ARGS__, n)

void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(add_kernel_vec, a.size(), a.data(), b.data(), c.data()); }
void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(add_scalar_kernel_vec, a.size(), a.data(), b, c.data()); }
void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(mul_kernel_vec, a.size(), a.data(), b.data(), c.data()); }
void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(mul_scalar_kernel_vec, a.size(), a.data(), b, c.data()); }
void silu(const Tensor& x, Tensor& y, cudaStream_t stream) { VEC_LAUNCH(silu_kernel_vec, x.size(), x.data(), y.data()); }

// Fused SiLU + Mul: out = silu(gate) * up
void silu_mul(const Tensor& gate, const Tensor& up, Tensor& out, cudaStream_t stream) {
    VEC_LAUNCH(silu_mul_kernel_vec, gate.size(), gate.data(), up.data(), out.data());
}

void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream) {
    VEC_LAUNCH(sigmoid_kernel_vec, x.size(), x.data(), y.data());
}

void softmax(const Tensor& x, Tensor& y, int dim, cudaStream_t stream) {
    size_t outer = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) outer *= x.size(i);
    size_t inner = x.size(-1);
    int threads = std::min(1024, (int)inner <= 256 ? 256 : (int)inner <= 512 ? 512 : 1024);
    softmax_kernel<<<outer, threads, threads * sizeof(float), stream>>>(x.data(), y.data(), inner);
}

void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y, cudaStream_t stream) {
    size_t outer = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) outer *= x.size(i);
    size_t hidden = x.size(-1);
    int threads = std::min(1024, (int)hidden <= 256 ? 256 : (int)hidden <= 512 ? 512 : 1024);
    rms_norm_kernel<<<outer, threads, threads * sizeof(float), stream>>>(x.data(), weight.data(), eps, y.data(), hidden);
}

void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin, cudaStream_t stream) {
    compute_rope_kernel<<<CEIL_DIV(max_seq_len, 256), 256, 0, stream>>>(head_dim, max_seq_len, theta, cos.data(), sin.data());
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin, cudaStream_t stream) {
    size_t batch = q.size(0), num_q = q.size(1), num_kv = k.size(1), seq = q.size(2), dim = q.size(3);
    size_t max_total = std::max(batch * num_q * seq * dim/2, batch * num_kv * seq * dim/2);
    apply_rope_kernel<<<CEIL_DIV(max_total, 256), 256, 0, stream>>>(q.data(), k.data(), cos.data(), sin.data(),
                                                                     batch, num_q, num_kv, seq, dim);
}

void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y, cudaStream_t stream) {
    if (n_rep == 1) {
        CHECK_CUDA(cudaMemcpyAsync(y.data(), x.data(), x.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    // Vectorized launch: total elements / 4
    size_t total_vec = y.size() / 4;
    repeat_kv_kernel<<<CEIL_DIV(total_vec, 256), 256, 0, stream>>>(x.data(), y.data(),
        x.size(0), x.size(1), n_rep, x.size(2), x.size(3));
}

void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y, cudaStream_t stream) {
    size_t batch = x.size(0), ch = x.size(1), seq = x.size(2), ks = weight.size(2);
    dim3 grid(CEIL_DIV(seq, 256), ch, batch);
    causal_conv1d_kernel<<<grid, 256, 0, stream>>>(x.data(), weight.data(), bias ? bias->data() : nullptr,
                                                    y.data(), batch, ch, seq, ks);
}

} // namespace tensor_ops

// ============================================================================
// Layer Classes Implementation
// ============================================================================

RMSNorm::RMSNorm(const std::string& weight_file) {
    weight_ = Tensor::load_from_file(weight_file);
}

void RMSNorm::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    tensor_ops::rms_norm(x, weight_, RMS_NORM_EPS, y, stream);
}

RotaryEmbedding::RotaryEmbedding() : max_seq_len_(MAX_POSITION_EMBEDDINGS) {
    cos_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    sin_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    tensor_ops::compute_rope_embeddings(HEAD_DIM, max_seq_len_, ROPE_THETA, cos_cached_, sin_cached_);
    CHECK_CUDA(cudaDeviceSynchronize());
}

void RotaryEmbedding::forward(size_t seq_len, Tensor& cos, Tensor& sin, cudaStream_t stream) {
    size_t copy_size = seq_len * HEAD_DIM * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(cos.data(), cos_cached_.data(), copy_size, cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(sin.data(), sin_cached_.data(), copy_size, cudaMemcpyDeviceToDevice, stream));
}