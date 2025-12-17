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

// ============================================================================
// 1. High-Performance MatMul Transposed (Keep this for MLP)
// ============================================================================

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
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    float accum[TM][TN] = {0.0f};

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int A_row_base = by * BM;
    int B_row_base = bx * BN;  

    int write_idx = 0;
    int read_idx = 0;

    int t_row = tid / 2;       
    int t_col = (tid % 2) * 8; 

    // Load first tile
    {
        int row = t_row; int col = t_col;
        int g_r = A_row_base + row; int g_c = col;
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
        int g_n = B_row_base + row; int g_k = col;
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

    for (int k = BK; k < K; k += BK) {
        write_idx = 1 - read_idx;
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    accum[r][c] += As[read_idx][kk][threadIdx.y * TM + r] * Bs[read_idx][kk][threadIdx.x * TN + c];
                }
            }
        }
        // Load next tile
        {
            int row = t_row; int col = t_col;
            int g_r = A_row_base + row; int g_c = k + col;
            if (g_r < M && g_c < K) {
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
        {
            int row = t_row; int col = t_col;
            int g_n = B_row_base + row; int g_k = k + col; 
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
    // Final accumulation
    #pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                accum[r][c] += As[read_idx][kk][threadIdx.y * TM + r] * Bs[read_idx][kk][threadIdx.x * TN + c];
            }
        }
    }
    // Store
    int g_row_start = by * BM + threadIdx.y * TM;
    int g_col_start = bx * BN + threadIdx.x * TN;
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
            int g_r = g_row_start + r;
            int g_c = g_col_start + c;
            if (g_r < M && g_c < N) C[g_r * N + g_c] = accum[r][c];
        }
    }
}

// ============================================================================
// 2. Optimized Tiled Flash Attention Kernel (The "Game Changer")
// ============================================================================

namespace tensor_ops {

#define FA_BLK_Q 32  // Query Block Size
#define FA_BLK_K 32  // KV Block Size
#define FA_DIM 128   // Max Head Dim

// Grid: (SeqLen/BLK_Q, Batch * Heads)
// Block: 128 threads (4 Warps)
// Shared Mem: 48KB
__global__ void fused_attention_tiled_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float scale,
    int seq_len,
    int head_dim,
    int stride_b // seq_len * head_dim
) {
    int tx = threadIdx.x;
    int bx = blockIdx.x; // Query block index
    int by = blockIdx.y; // Batch*Head index

    // Shared Memory pointers
    extern __shared__ float smem[];
    float* Q_s = smem;                              // [FA_BLK_Q][head_dim]
    float* K_s = smem + FA_BLK_Q * head_dim;        // [FA_BLK_K][head_dim]
    float* V_s = K_s + FA_BLK_K * head_dim;         // [FA_BLK_K][head_dim]

    // Global Pointers setup
    int q_start_idx = bx * FA_BLK_Q;
    int batch_offset = by * stride_b;
    Q += batch_offset; K += batch_offset; V += batch_offset; O += batch_offset;

    // Thread Identity
    // BlockDim = 128 (4 warps).
    // Mapping: Each warp handles 8 rows of Q (32 rows / 4 warps).
    // Each thread handles 4 elements of head_dim (128 / 32 threads).
    int warp_id = tx / 32;
    int lane_id = tx % 32;
    int d_start = lane_id * 4; // Start of dimension columns for this thread

    // Registers for Accumulation (8 rows per warp)
    float acc[8][4]; 
    float m[8];
    float l[8];

    // Initialize accumulators
    #pragma unroll
    for(int i=0; i<8; ++i) {
        m[i] = -FLT_MAX;
        l[i] = 0.0f;
        #pragma unroll
        for(int k=0; k<4; ++k) acc[i][k] = 0.0f;
    }

    // 1. Load Q Tile to Shared Memory
    // 128 threads load 32x128 floats = 4096 floats.
    // Each thread loads 32 floats (distrubuted).
    for (int i = 0; i < 32; ++i) { 
        int idx = tx + i * 128; // Linear index
        if (idx < FA_BLK_Q * head_dim) {
            int r = idx / head_dim;
            int c = idx % head_dim;
            if (q_start_idx + r < seq_len)
                Q_s[idx] = Q[(q_start_idx + r) * head_dim + c];
            else
                Q_s[idx] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Loop over KV Blocks
    for (int k_start_idx = 0; k_start_idx < seq_len; k_start_idx += FA_BLK_K) {
        // Load K/V Tiles
        for (int i = 0; i < 32; ++i) {
            int idx = tx + i * 128;
            if (idx < FA_BLK_K * head_dim) {
                int r = idx / head_dim;
                int c = idx % head_dim;
                if (k_start_idx + r < seq_len) {
                    K_s[idx] = K[(k_start_idx + r) * head_dim + c];
                    V_s[idx] = V[(k_start_idx + r) * head_dim + c];
                } else {
                    K_s[idx] = 0.0f;
                    V_s[idx] = 0.0f;
                }
            }
        }
        __syncthreads();

        // Process the 8 rows assigned to this warp
        // Rows local index: warp_id * 8 + i (i=0..7)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q_row_local = warp_id * 8 + i;
            int q_row_global = q_start_idx + q_row_local;
            
            if (q_row_global >= seq_len) continue;

            // Load Q vector for this row from SMEM to Regs for reuse
            float q_vec[4];
            #pragma unroll
            for(int v=0; v<4; ++v) q_vec[v] = Q_s[q_row_local * head_dim + (d_start + v)];

            // Iterate over K-tile rows (Compute Attention Scores)
            for (int k = 0; k < FA_BLK_K; ++k) {
                int k_row_global = k_start_idx + k;
                if (k_row_global > q_row_global) break; // Causal Mask

                // Dot Product Q[row] . K[k]
                float score = 0.0f;
                #pragma unroll
                for (int v=0; v<4; ++v) {
                    score += q_vec[v] * K_s[k * head_dim + (d_start + v)];
                }
                
                // Warp Reduce Sum (Sum across dimension columns)
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2)
                    score += __shfl_xor_sync(0xffffffff, score, offset);
                
                score *= scale;

                // Online Softmax Logic
                float m_prev = m[i];
                m[i] = fmaxf(m[i], score);
                float exp_score = expf(score - m[i]);
                float exp_prev = expf(m_prev - m[i]);
                
                l[i] = l[i] * exp_prev + exp_score;

                // Update Output Accumulator: O = O * exp_prev + P * V
                // Thread handles d_start..d_start+3
                #pragma unroll
                for (int v=0; v<4; ++v) {
                    acc[i][v] = acc[i][v] * exp_prev + exp_score * V_s[k * head_dim + (d_start + v)];
                }
            }
        }
        __syncthreads();
    }

    // 3. Write Result to Global Memory
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q_row_local = warp_id * 8 + i;
        int q_row_global = q_start_idx + q_row_local;
        if (q_row_global < seq_len) {
            float inv_l = 1.0f / (l[i] + 1e-6f);
            #pragma unroll
            for (int v=0; v<4; ++v) {
                if (d_start + v < head_dim)
                    O[q_row_global * head_dim + (d_start + v)] = acc[i][v] * inv_l;
            }
        }
    }
}

} // namespace tensor_ops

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

__global__ void sigmoid_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] = 1.0f / (1.0f + expf(-x[idx]));
}

// 4. Optimized RMS Norm
__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];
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
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float rms = rsqrtf(sdata[0] / hidden_size + eps);
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* y_vec = reinterpret_cast<float4*>(y + row * hidden_size);
    for (int i = tid; i < vec_loop; i += stride) {
        float4 vx = x_vec[i]; float4 vw = w_vec[i];
        float4 vy;
        vy.x = vx.x * rms * vw.x; vy.y = vx.y * rms * vw.y;
        vy.z = vx.z * rms * vw.z; vy.w = vx.w * rms * vw.w;
        y_vec[i] = vy;
    }
    for (int i = vec_loop * 4 + tid; i < hidden_size; i += stride) {
        y[row * hidden_size + i] = (x[row * hidden_size + i] * rms) * weight[i];
    }
}

// 5. Standard Softmax (Generic Fallback)
__global__ void softmax_kernel(const float* x, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];
    float local_max = -FLT_MAX;
    for (int i = tid; i < hidden_size; i += blockDim.x) local_max = fmaxf(local_max, x[row * hidden_size + i]);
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
        y[row * hidden_size + i] = val; local_sum += val;
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / sdata[0];
    for (int i = tid; i < hidden_size; i += blockDim.x) y[row * hidden_size + i] *= inv_sum;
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
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * num_kv_heads * n_rep * seq_len * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    size_t rem = idx / head_dim;
    int s = rem % seq_len; 
    int h = (rem / seq_len / n_rep) % num_kv_heads, b = rem / seq_len / n_rep / num_kv_heads;
    y[idx] = x[((b * num_kv_heads + h) * seq_len + s) * head_dim + d];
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

// Standard Matmul using Tiled Kernel (For generic small matrices)
__global__ void matmul_tiled_kernel(const float* __restrict__ A, 
                                    const float* __restrict__ B, 
                                    float* __restrict__ C, 
                                    int M, int K, int N) {
    int tx = threadIdx.x; int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;
    float acc = 0.0f;
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < num_tiles; ++t) {
        int tile_k = t * TILE_SIZE;
        if (row < M && (tile_k + tx) < K) As[ty][tx] = A[row * K + tile_k + tx];
        else As[ty][tx] = 0.0f;
        if ((tile_k + ty) < K && col < N) Bs[ty][tx] = B[(tile_k + ty) * N + col];
        else Bs[ty][tx] = 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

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

// [UPDATED] Fused Flash Attention Launcher with Tiling
void fused_attention(const Tensor& q, const Tensor& k, const Tensor& v, 
                     Tensor& output, float scale, cudaStream_t stream) 
{
    int batch = q.size(0);
    int heads = q.size(1);
    int seq_len = q.size(2);
    int head_dim = q.size(3);

    // Grid: (Q_Blocks, Batch*Heads)
    dim3 grid(CEIL_DIV(seq_len, FA_BLK_Q), batch * heads);
    dim3 block(128); // 4 Warps

    // Shared Mem Size: 3 arrays * 32 * 128 * 4 bytes = 48 KB
    size_t smem_size = 3 * FA_BLK_Q * FA_DIM * sizeof(float);

    fused_attention_tiled_kernel<<<grid, block, smem_size, stream>>>(
        q.data(), k.data(), v.data(), output.data(),
        scale, seq_len, head_dim, seq_len * head_dim
    );
    CHECK_CUDA(cudaGetLastError());
}

#define VEC_LAUNCH(kernel, n, ...) \
    kernel<<<CEIL_DIV(CEIL_DIV(n, 4), 256), 256, 0, stream>>>(__VA_ARGS__, n)

void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(add_kernel_vec, a.size(), a.data(), b.data(), c.data()); }
void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(add_scalar_kernel_vec, a.size(), a.data(), b, c.data()); }
void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(mul_kernel_vec, a.size(), a.data(), b.data(), c.data()); }
void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(mul_scalar_kernel_vec, a.size(), a.data(), b, c.data()); }
void silu(const Tensor& x, Tensor& y, cudaStream_t stream) { VEC_LAUNCH(silu_kernel_vec, x.size(), x.data(), y.data()); }

void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream) {
    sigmoid_kernel<<<CEIL_DIV(x.size(), 256), 256, 0, stream>>>(x.data(), y.data(), x.size());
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
    repeat_kv_kernel<<<CEIL_DIV(y.size(), 256), 256, 0, stream>>>(x.data(), y.data(),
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