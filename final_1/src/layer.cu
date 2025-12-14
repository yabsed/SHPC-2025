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
// 3. Vectorized Element-wise Kernels (with ILP)
// ============================================================================

__global__ void add_kernel_vec(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = idx * 4;
    
    if (vec_idx + 3 < n) {
        float4 va = FETCH_FLOAT4(a[vec_idx]);
        float4 vb = FETCH_FLOAT4(b[vec_idx]);
        float4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        STORE_FLOAT4(c[vec_idx], vc);
    } else {
        for (int i = vec_idx; i < n && i < vec_idx + 4; i++) c[i] = a[i] + b[i];
    }
}

__global__ void add_scalar_kernel_vec(const float* a, float b, float* c, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = idx * 4;

    if (vec_idx + 3 < n) {
        float4 va = FETCH_FLOAT4(a[vec_idx]);
        float4 vc;
        vc.x = va.x + b;
        vc.y = va.y + b;
        vc.z = va.z + b;
        vc.w = va.w + b;
        STORE_FLOAT4(c[vec_idx], vc);
    } else {
        for (int i = vec_idx; i < n && i < vec_idx + 4; i++) c[i] = a[i] + b;
    }
}

__global__ void mul_kernel_vec(const float* a, const float* b, float* c, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = idx * 4;
    if (vec_idx + 3 < n) {
        float4 va = FETCH_FLOAT4(a[vec_idx]);
        float4 vb = FETCH_FLOAT4(b[vec_idx]);
        float4 vc;
        vc.x = va.x * vb.x;
        vc.y = va.y * vb.y;
        vc.z = va.z * vb.z;
        vc.w = va.w * vb.w;
        STORE_FLOAT4(c[vec_idx], vc);
    } else {
        for (int i = vec_idx; i < n && i < vec_idx + 4; i++) c[i] = a[i] * b[i];
    }
}

__global__ void mul_scalar_kernel_vec(const float* a, float b, float* c, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = idx * 4;
    if (vec_idx + 3 < n) {
        float4 va = FETCH_FLOAT4(a[vec_idx]);
        float4 vc;
        vc.x = va.x * b;
        vc.y = va.y * b;
        vc.z = va.z * b;
        vc.w = va.w * b;
        STORE_FLOAT4(c[vec_idx], vc);
    } else {
        for (int i = vec_idx; i < n && i < vec_idx + 4; i++) c[i] = a[i] * b;
    }
}

__global__ void silu_kernel_vec(const float* x, float* y, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = idx * 4;
    
    if (vec_idx + 3 < n) {
        float4 vx = FETCH_FLOAT4(x[vec_idx]);
        float4 vy;
        // Approximation using fast math implicitly or explicitly
        vy.x = vx.x / (1.0f + expf(-vx.x));
        vy.y = vx.y / (1.0f + expf(-vx.y));
        vy.z = vx.z / (1.0f + expf(-vx.z));
        vy.w = vx.w / (1.0f + expf(-vx.w));
        STORE_FLOAT4(y[vec_idx], vy);
    } else {
        for (int i = vec_idx; i < n && i < vec_idx + 4; i++) {
            float val = x[i];
            y[i] = val / (1.0f + expf(-val));
        }
    }
}

__global__ void sigmoid_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] = 1.0f / (1.0f + expf(-x[idx]));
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

// 5. Standard Softmax (Kept Robust)
__global__ void softmax_kernel(const float* x, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    float local_max = -FLT_MAX;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        local_max = fmaxf(local_max, x[row * hidden_size + i]);
    }
    sdata[tid] = local_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = expf(x[row * hidden_size + i] - max_val);
        y[row * hidden_size + i] = val; 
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
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        y[row * hidden_size + i] *= inv_sum;
    }
}

// 6. RoPE Kernels
__global__ void compute_rope_kernel(int head_dim, size_t max_seq_len, float theta, float* cos, float* sin) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= max_seq_len) return;

    for (int i = 0; i < head_dim / 2; i++) {
        float freq = 1.0f / powf(theta, (float)(2 * i) / head_dim);
        float angle = pos * freq;
        int idx1 = pos * head_dim + i;
        int idx2 = pos * head_dim + i + head_dim / 2;
        float c = cosf(angle);
        float s = sinf(angle);
        cos[idx1] = c; cos[idx2] = c;
        sin[idx1] = s; sin[idx2] = s;
    }
}

__global__ void apply_rope_kernel(float* q, float* k, const float* cos, const float* sin,
                                  int batch, int num_q_heads, int num_kv_heads, 
                                  int seq_len, int head_dim) {
    int total_q = batch * num_q_heads * seq_len * (head_dim / 2);
    int total_k = batch * num_kv_heads * seq_len * (head_dim / 2);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;

    if (idx < total_q) {
        int d = idx % half_dim;
        int rem = idx / half_dim;
        int s = rem % seq_len;
        rem /= seq_len;
        int h = rem % num_q_heads;
        int b = rem / num_q_heads;
        
        int idx_base = ((b * num_q_heads + h) * seq_len + s) * head_dim;
        int idx1 = idx_base + d;
        int idx2 = idx_base + d + half_dim;
        
        float q1 = q[idx1];
        float q2 = q[idx2];
        float c = cos[s * head_dim + d];
        float s_val = sin[s * head_dim + d];
        
        q[idx1] = q1 * c - q2 * s_val;
        q[idx2] = q2 * c + q1 * s_val;
    }
    
    if (idx < total_k) {
        int d = idx % half_dim;
        int rem = idx / half_dim;
        int s = rem % seq_len;
        rem /= seq_len;
        int h = rem % num_kv_heads;
        int b = rem / num_kv_heads;
        
        int idx_base = ((b * num_kv_heads + h) * seq_len + s) * head_dim;
        int idx1 = idx_base + d;
        int idx2 = idx_base + d + half_dim;
        
        float k1 = k[idx1];
        float k2 = k[idx2];
        float c = cos[s * head_dim + d];
        float s_val = sin[s * head_dim + d];
        
        k[idx1] = k1 * c - k2 * s_val;
        k[idx2] = k2 * c + k1 * s_val;
    }
}

__global__ void repeat_kv_kernel(const float* x, float* y, 
                                 int batch, int num_kv_heads, int n_rep, int seq_len, int head_dim) {
    size_t total_elements = batch * num_kv_heads * n_rep * seq_len * head_dim;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        int d = idx % head_dim;
        size_t rem = idx / head_dim;
        int s = rem % seq_len;
        rem /= seq_len;
        int r = rem % n_rep;
        int h = (rem / n_rep) % num_kv_heads;
        int b = rem / (n_rep * num_kv_heads);
        
        size_t in_idx = ((b * num_kv_heads + h) * seq_len + s) * head_dim + d;
        y[idx] = x[in_idx];
    }
}

__global__ void causal_conv1d_kernel(const float* x, const float* weight, const float* bias, float* y,
                                     int batch, int channels, int seq_len, int kernel_size) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    int b = blockIdx.z;
    
    if (s < seq_len) {
        float sum = 0.0f;
        for (int k = 0; k < kernel_size; k++) {
            int input_pos = s - (kernel_size - 1) + k;
            if (input_pos >= 0) {
                float x_val = x[(b * channels + c) * seq_len + input_pos];
                float w_val = weight[c * kernel_size + k];
                sum += x_val * w_val;
            }
        }
        if (bias != nullptr) sum += bias[c];
        y[(b * channels + c) * seq_len + s] = sum;
    }
}

// ============================================================================
// Tensor Operations Implementation (Host Launchers)
// ============================================================================

namespace tensor_ops {

void matmul(const Tensor& a, const Tensor& b, Tensor& c) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);
    
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(CEIL_DIV(N, TILE_SIZE), CEIL_DIV(M, TILE_SIZE));
    
    matmul_tiled_kernel<<<grid, block>>>(a.data(), b.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

// [MODIFIED] Uses High-Performance Tiled Kernel (128×128 tiles, 8×8 per thread)
void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(0); // b is (N, K)
    
    // Block: 16×16 = 256 threads, each computes 8×8 outputs
    // Grid: covers M×N output with 128×128 tiles
    dim3 dimBlock(16, 16);
    dim3 dimGrid(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    
    matmul_transposed_tiled_kernel<<<dimGrid, dimBlock, 0, stream>>>(a.data(), b.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int threads = 256;
    int vec_n = CEIL_DIV(n, 4);
    int blocks = CEIL_DIV(vec_n, threads);
    add_kernel_vec<<<blocks, threads, 0, stream>>>(a.data(), b.data(), c.data(), n);
}

void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int threads = 256;
    int vec_n = CEIL_DIV(n, 4);
    int blocks = CEIL_DIV(vec_n, threads);
    add_scalar_kernel_vec<<<blocks, threads, 0, stream>>>(a.data(), b, c.data(), n);
}

void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int threads = 256;
    int vec_n = CEIL_DIV(n, 4);
    int blocks = CEIL_DIV(vec_n, threads);
    mul_kernel_vec<<<blocks, threads, 0, stream>>>(a.data(), b.data(), c.data(), n);
}

void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int threads = 256;
    int vec_n = CEIL_DIV(n, 4);
    int blocks = CEIL_DIV(vec_n, threads);
    mul_scalar_kernel_vec<<<blocks, threads, 0, stream>>>(a.data(), b, c.data(), n);
}

void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream) {
    size_t n = x.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    sigmoid_kernel<<<blocks, threads, 0, stream>>>(x.data(), y.data(), n);
}

void silu(const Tensor& x, Tensor& y, cudaStream_t stream) {
    size_t n = x.size();
    int threads = 256;
    int vec_n = CEIL_DIV(n, 4);
    int blocks = CEIL_DIV(vec_n, threads);
    silu_kernel_vec<<<blocks, threads, 0, stream>>>(x.data(), y.data(), n);
}

void softmax(const Tensor& x, Tensor& y, int dim, cudaStream_t stream) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) outer_size *= x.size(i);
    size_t inner_size = x.size(-1);
    
    int threads = 256;
    while (threads < inner_size && threads < 1024) threads *= 2;
    if (threads > 1024) threads = 1024;
    
    size_t shared_mem = threads * sizeof(float);
    softmax_kernel<<<outer_size, threads, shared_mem, stream>>>(x.data(), y.data(), inner_size);
}

void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y, cudaStream_t stream) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) outer_size *= x.size(i);
    size_t hidden_size = x.size(-1);
    
    int threads = 256;
    while (threads < hidden_size && threads < 1024) threads *= 2;
    if (threads > 1024) threads = 1024;
    
    size_t shared_mem = threads * sizeof(float);
    rms_norm_kernel<<<outer_size, threads, shared_mem, stream>>>(x.data(), weight.data(), eps, y.data(), hidden_size);
}

void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin, cudaStream_t stream) {
    int threads = 256;
    int blocks = CEIL_DIV(max_seq_len, threads);
    compute_rope_kernel<<<blocks, threads, 0, stream>>>(head_dim, max_seq_len, theta, cos.data(), sin.data());
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin, cudaStream_t stream) {
    size_t batch = q.size(0);
    size_t num_q_heads = q.size(1);
    size_t num_kv_heads = k.size(1);
    size_t seq_len = q.size(2);
    size_t head_dim = q.size(3);
    
    size_t total_q = batch * num_q_heads * seq_len * (head_dim / 2);
    size_t total_k = batch * num_kv_heads * seq_len * (head_dim / 2);
    size_t max_total = std::max(total_q, total_k);
    
    int threads = 256;
    int blocks = CEIL_DIV(max_total, threads);
    
    apply_rope_kernel<<<blocks, threads, 0, stream>>>(q.data(), k.data(), cos.data(), sin.data(),
                                           batch, num_q_heads, num_kv_heads, seq_len, head_dim);
}

void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y, cudaStream_t stream) {
    if (n_rep == 1) {
        CHECK_CUDA(cudaMemcpyAsync(y.data(), x.data(), x.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    
    size_t batch = x.size(0);
    size_t num_kv_heads = x.size(1);
    size_t seq_len = x.size(2);
    size_t head_dim = x.size(3);
    
    size_t total_elements = y.size();
    int threads = 256;
    int blocks = CEIL_DIV(total_elements, threads);
    repeat_kv_kernel<<<blocks, threads, 0, stream>>>(x.data(), y.data(), batch, num_kv_heads, n_rep, seq_len, head_dim);
}

void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y, cudaStream_t stream) {
    size_t batch = x.size(0);
    size_t channels = x.size(1);
    size_t seq_len = x.size(2);
    size_t kernel_size = weight.size(2);
    
    dim3 threads(256);
    dim3 grid(CEIL_DIV(seq_len, 256), channels, batch);
    const float* bias_ptr = (bias != nullptr) ? bias->data() : nullptr;
    
    causal_conv1d_kernel<<<grid, threads, 0, stream>>>(x.data(), weight.data(), bias_ptr, y.data(),
                                            batch, channels, seq_len, kernel_size);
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