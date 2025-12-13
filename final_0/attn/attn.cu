#include "attn.h"
#include "util.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

// -------------------------------------------------------------------------
// Error Handling Macro
// -------------------------------------------------------------------------
#define CHECK_CUDA(call) do { \
    cudaError_t status_ = call; \
    if (status_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// -------------------------------------------------------------------------
// Global Buffers (Persistent)
// -------------------------------------------------------------------------
static float *g_x = nullptr;
static float *g_cos = nullptr;
static float *g_sin = nullptr;
static float *g_q_proj = nullptr;
static float *g_k_proj = nullptr;
static float *g_v_proj = nullptr;
static float *g_o_proj = nullptr;
static float *g_q_norm = nullptr;
static float *g_k_norm = nullptr;

static float *g_q_out = nullptr;      
static float *g_k_out = nullptr;      
static float *g_v_out = nullptr;      
static float *g_q_normed = nullptr;   
static float *g_k_normed = nullptr;   
static float *g_q_rope = nullptr;     
static float *g_k_rope = nullptr;     
static float *g_v_trans = nullptr;    
static float *g_scores = nullptr;     
static float *g_attn_out = nullptr;   
static float *g_attn_out_T = nullptr; 
static float *g_final_out = nullptr;  

// -------------------------------------------------------------------------
// Helper Device Functions
// -------------------------------------------------------------------------
#define WARP_SIZE 32

__device__ inline float warpReduceSum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// -------------------------------------------------------------------------
// CUDA Kernels
// -------------------------------------------------------------------------

// [Kernel 1] Tiled MatMul (C = A * B^T)
#define TILE_DIM 32
__global__ void tiled_matmul_kernel(const float* __restrict__ A, 
                                    const float* __restrict__ B, 
                                    float* __restrict__ C, 
                                    int M, int N, int K) {
    __shared__ float sA[TILE_DIM][TILE_DIM + 1];
    __shared__ float sB[TILE_DIM][TILE_DIM + 1];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int row = blockIdx.y * TILE_DIM + ty; 
    int col = blockIdx.x * TILE_DIM + tx; 

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
        int k_idx = t * TILE_DIM + tx;
        int k_idy = t * TILE_DIM + ty;

        if (row < M && k_idx < K) sA[ty][tx] = A[row * K + k_idx];
        else sA[ty][tx] = 0.0f;

        // Load B^T: sB stores B[col, k]
        if (col < N && k_idy < K) sB[ty][tx] = B[col * K + k_idy]; 
        else sB[ty][tx] = 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_DIM; ++k) {
            // A[row, k] * B[col, k]
            // sA[ty][k] -> A[row, k]
            // sB[k][tx] -> B[col, k] (Correct indexing for B^T logic)
            sum += sA[ty][k] * sB[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// [Kernel 2] RMSNorm per Head
__global__ void rms_norm_kernel(const float* __restrict__ input, 
                                const float* __restrict__ weight, 
                                float* __restrict__ output, 
                                int head_dim, float epsilon) {
    int head_idx = blockIdx.x; 
    int tid = threadIdx.x;

    if (tid >= head_dim) return;

    int offset = head_idx * head_dim;
    float val = input[offset + tid];
    float sq = val * val;

    extern __shared__ float s_data[];
    s_data[tid] = sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_data[tid] += s_data[tid + s];
        __syncthreads();
    }
    
    float mean_sq = s_data[0] / head_dim;
    float inv_rms = rsqrtf(mean_sq + epsilon);

    output[offset + tid] = val * inv_rms * weight[tid];
}

// [Kernel 3] Fused RoPE + Transpose (FIXED for Random Inputs)
__global__ void rope_transpose_kernel(const float* __restrict__ src, 
                                      const float* __restrict__ cos, 
                                      const float* __restrict__ sin, 
                                      float* __restrict__ dst,
                                      int batch, int seq_len, int num_heads, int head_dim) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    if (s >= seq_len) return;

    int half_dim = head_dim / 2;
    int dim_stride = head_dim;

    int src_base = ((b * seq_len + s) * num_heads + h) * dim_stride;
    int dst_base = ((b * num_heads + h) * seq_len + s) * dim_stride;

    for (int d = 0; d < half_dim; ++d) {
        float x_r = src[src_base + d];
        float x_i = src[src_base + d + half_dim];
        
        // Load cos/sin for Real part index
        float c1 = cos[s * head_dim + d];
        float s1 = sin[s * head_dim + d];

        // Load cos/sin for Imaginary part index (Required for random inputs)
        float c2 = cos[s * head_dim + d + half_dim];
        float s2 = sin[s * head_dim + d + half_dim];
        
        // CPU Ref: 
        // q[d] = q1*c1 - q2*s1
        // q[d+half] = q2*c2 + q1*s2
        
        float out_r = x_r * c1 - x_i * s1;
        float out_i = x_i * c2 + x_r * s2;
        
        dst[dst_base + d] = out_r;
        dst[dst_base + d + half_dim] = out_i;
    }
}

// [Kernel 3-b] Just Transpose (For V)
__global__ void transpose_kernel(const float* __restrict__ src, float* __restrict__ dst, 
                                 int batch, int seq_len, int num_heads, int head_dim) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    if (s >= seq_len) return;

    int src_base = ((b * seq_len + s) * num_heads + h) * head_dim;
    int dst_base = ((b * num_heads + h) * seq_len + s) * head_dim;

    for (int d = 0; d < head_dim; ++d) {
        dst[dst_base + d] = src[src_base + d];
    }
}

// [Kernel 4] Attention Scores + Softmax
__global__ void attn_score_softmax_kernel(const float* __restrict__ Q, 
                                          const float* __restrict__ K, 
                                          float* __restrict__ scores, 
                                          int seq_len, int head_dim, 
                                          int num_heads, int num_kv_heads, float scale) {
    int q_idx = blockIdx.z; 
    int h = blockIdx.y;     
    int b = blockIdx.x;     

    int kv_ratio = num_heads / num_kv_heads;
    int h_kv = h / kv_ratio; 

    int q_offset = ((b * num_heads + h) * seq_len + q_idx) * head_dim;
    int k_base = (b * num_kv_heads + h_kv) * seq_len * head_dim;
    float* out_row = scores + ((b * num_heads + h) * seq_len + q_idx) * seq_len;

    int tid = threadIdx.x;
    
    float dot = 0.0f;
    if (tid < seq_len) {
        int k_offset = k_base + tid * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            dot += Q[q_offset + d] * K[k_offset + d];
        }
        dot *= scale;
        if (tid > q_idx) dot = -INFINITY;
    } else {
        dot = -INFINITY;
    }

    // Max Reduction
    float max_val = dot;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
    
    __shared__ float smem_red[32];
    int lane = tid % WARP_SIZE;
    int wid = tid / WARP_SIZE;
    if (lane == 0) smem_red[wid] = max_val;
    __syncthreads();
    
    __shared__ float s_max;
    if (tid == 0) {
        float g_max = -INFINITY;
        int n_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
        for(int i=0; i<n_warps; ++i) g_max = fmaxf(g_max, smem_red[i]);
        s_max = g_max;
    }
    __syncthreads();
    max_val = s_max;

    // Sum Reduction
    float exp_val = 0.0f;
    if (tid < seq_len) exp_val = expf(dot - max_val);
    
    float sum_exp = exp_val;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        sum_exp += __shfl_down_sync(0xffffffff, sum_exp, offset);
    
    if (lane == 0) smem_red[wid] = sum_exp;
    __syncthreads();
    
    __shared__ float s_sum;
    if (tid == 0) {
        float g_sum = 0.0f;
        int n_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
        for(int i=0; i<n_warps; ++i) g_sum += smem_red[i];
        s_sum = g_sum;
    }
    __syncthreads();

    if (tid < seq_len) {
        out_row[tid] = exp_val / (s_sum + 1e-6f);
    }
}

// [Kernel 5] Weighted Sum
__global__ void attn_weighted_sum_kernel(const float* __restrict__ scores, 
                                         const float* __restrict__ V, 
                                         float* __restrict__ output, 
                                         int seq_len, int head_dim, 
                                         int num_heads, int num_kv_heads) {
    int s = blockIdx.x; 
    int h = blockIdx.y; 
    int b = blockIdx.z; 
    int d = threadIdx.x; 

    if (d >= head_dim) return;

    int kv_ratio = num_heads / num_kv_heads;
    int h_kv = h / kv_ratio;

    const float* score_row = scores + ((b * num_heads + h) * seq_len + s) * seq_len;
    const float* v_base = V + (b * num_kv_heads + h_kv) * seq_len * head_dim;

    float sum = 0.0f;
    for (int k = 0; k < seq_len; ++k) {
        sum += score_row[k] * v_base[k * head_dim + d];
    }

    output[((b * num_heads + h) * seq_len + s) * head_dim + d] = sum;
}

// [Kernel 6] Transpose Back
__global__ void transpose_back_kernel(const float* __restrict__ src, float* __restrict__ dst, 
                                      int batch, int seq_len, int num_heads, int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    int linear_hb = blockIdx.z;

    if (d >= head_dim) return;
    
    int h = linear_hb % num_heads;
    int b = linear_hb / num_heads;

    int src_offset = ((b * num_heads + h) * seq_len + s) * head_dim + d;
    int dst_offset = ((b * seq_len + s) * num_heads + h) * head_dim + d;

    dst[dst_offset] = src[src_offset];
}

// -------------------------------------------------------------------------
// Host Functions
// -------------------------------------------------------------------------

void attn_initialize(int batch, int seq_len, int num_heads, int head_dim, int num_kv_heads,
                     float *cos, float *sin, float *q_proj, float *k_proj, 
                     float *v_proj, float *o_proj, float *q_norm, float *k_norm) {
    
    int hidden_size = num_heads * head_dim;
    int total_tokens = batch * seq_len;

    CHECK_CUDA(cudaMalloc(&g_x, total_tokens * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_cos, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_sin, seq_len * head_dim * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&g_q_proj, num_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_o_proj, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_q_norm, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_k_norm, head_dim * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&g_q_out, total_tokens * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_k_out, total_tokens * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_v_out, total_tokens * num_kv_heads * head_dim * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&g_q_normed, total_tokens * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_k_normed, total_tokens * num_kv_heads * head_dim * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&g_q_rope, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_k_rope, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_v_trans, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&g_scores, batch * num_heads * seq_len * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_attn_out, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_attn_out_T, total_tokens * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&g_final_out, total_tokens * hidden_size * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(g_cos, cos, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_sin, sin, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_q_proj, q_proj, num_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_k_proj, k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_v_proj, v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_o_proj, o_proj, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_q_norm, q_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g_k_norm, k_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
}

void attn(float *x, float *cos, float *sin, float *q_proj, float *k_proj, 
          float *v_proj, float *o_proj, float *q_norm, float *k_norm, 
          float *output, int batch, int seq_len, int num_heads, 
          int head_dim, int num_kv_heads) {
    
    int hidden_size = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int M = batch * seq_len;
    
    CHECK_CUDA(cudaMemcpy(g_x, x, M * hidden_size * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block_tile(TILE_DIM, TILE_DIM);
    dim3 grid_q((hidden_size + 31)/32, (M + 31)/32);
    dim3 grid_kv((kv_dim + 31)/32, (M + 31)/32);

    tiled_matmul_kernel<<<grid_q, block_tile>>>(g_x, g_q_proj, g_q_out, M, hidden_size, hidden_size);
    tiled_matmul_kernel<<<grid_kv, block_tile>>>(g_x, g_k_proj, g_k_out, M, kv_dim, hidden_size);
    tiled_matmul_kernel<<<grid_kv, block_tile>>>(g_x, g_v_proj, g_v_out, M, kv_dim, hidden_size);

    int total_q_heads = M * num_heads;
    int total_k_heads = M * num_kv_heads;
    rms_norm_kernel<<<total_q_heads, head_dim, head_dim*sizeof(float)>>>(g_q_out, g_q_norm, g_q_normed, head_dim, 1e-5f);
    rms_norm_kernel<<<total_k_heads, head_dim, head_dim*sizeof(float)>>>(g_k_out, g_k_norm, g_k_normed, head_dim, 1e-5f);

    dim3 block_rope(32); 
    dim3 grid_rope((seq_len+31)/32, num_heads, batch);
    dim3 grid_rope_kv((seq_len+31)/32, num_kv_heads, batch);
    
    rope_transpose_kernel<<<grid_rope, block_rope>>>(g_q_normed, g_cos, g_sin, g_q_rope, batch, seq_len, num_heads, head_dim);
    rope_transpose_kernel<<<grid_rope_kv, block_rope>>>(g_k_normed, g_cos, g_sin, g_k_rope, batch, seq_len, num_kv_heads, head_dim);
    transpose_kernel<<<grid_rope_kv, block_rope>>>(g_v_out, g_v_trans, batch, seq_len, num_kv_heads, head_dim);

    dim3 grid_attn(batch, num_heads, seq_len);
    int threads_attn = (seq_len + 31) / 32 * 32;
    float scale = 1.0f / sqrtf((float)head_dim);
    
    attn_score_softmax_kernel<<<grid_attn, threads_attn>>>(g_q_rope, g_k_rope, g_scores, seq_len, head_dim, num_heads, num_kv_heads, scale);

    dim3 grid_sum(seq_len, num_heads, batch);
    attn_weighted_sum_kernel<<<grid_sum, head_dim>>>(g_scores, g_v_trans, g_attn_out, seq_len, head_dim, num_heads, num_kv_heads);

    dim3 grid_trans((head_dim+31)/32, seq_len, batch * num_heads);
    transpose_back_kernel<<<grid_trans, 32>>>(g_attn_out, g_attn_out_T, batch, seq_len, num_heads, head_dim);

    tiled_matmul_kernel<<<grid_q, block_tile>>>(g_attn_out_T, g_o_proj, g_final_out, M, hidden_size, hidden_size);

    CHECK_CUDA(cudaMemcpy(output, g_final_out, M * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void attn_finalize() {
    if (g_x) CHECK_CUDA(cudaFree(g_x));
    if (g_cos) CHECK_CUDA(cudaFree(g_cos));
    if (g_sin) CHECK_CUDA(cudaFree(g_sin));
    if (g_q_proj) CHECK_CUDA(cudaFree(g_q_proj));
    if (g_k_proj) CHECK_CUDA(cudaFree(g_k_proj));
    if (g_v_proj) CHECK_CUDA(cudaFree(g_v_proj));
    if (g_o_proj) CHECK_CUDA(cudaFree(g_o_proj));
    if (g_q_norm) CHECK_CUDA(cudaFree(g_q_norm));
    if (g_k_norm) CHECK_CUDA(cudaFree(g_k_norm));
    if (g_q_out) CHECK_CUDA(cudaFree(g_q_out));
    if (g_k_out) CHECK_CUDA(cudaFree(g_k_out));
    if (g_v_out) CHECK_CUDA(cudaFree(g_v_out));
    if (g_q_normed) CHECK_CUDA(cudaFree(g_q_normed));
    if (g_k_normed) CHECK_CUDA(cudaFree(g_k_normed));
    if (g_q_rope) CHECK_CUDA(cudaFree(g_q_rope));
    if (g_k_rope) CHECK_CUDA(cudaFree(g_k_rope));
    if (g_v_trans) CHECK_CUDA(cudaFree(g_v_trans));
    if (g_scores) CHECK_CUDA(cudaFree(g_scores));
    if (g_attn_out) CHECK_CUDA(cudaFree(g_attn_out));
    if (g_attn_out_T) CHECK_CUDA(cudaFree(g_attn_out_T));
    if (g_final_out) CHECK_CUDA(cudaFree(g_final_out));
}