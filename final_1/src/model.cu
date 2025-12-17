#include "model.h"
#include "model_loader.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <cstdlib>
#include <climits>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <sched.h>

extern MPI_Comm g_pp_comm;

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// CUDA Kernels
// ============================================================================

// [Embedding] Gather token embeddings
__global__ void embedding_lookup_kernel(const float* __restrict__ embed,
                                       const int* __restrict__ ids,
                                       float* __restrict__ out,
                                       int total_tokens, int hidden) {
    int token = blockIdx.x;
    if (token >= total_tokens) return;

    const float* src = embed + (size_t)ids[token] * hidden;
    float* dst = out + (size_t)token * hidden;

    for (int i = threadIdx.x * 4; i < (hidden / 4) * 4; i += blockDim.x * 4)
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
    for (int i = (hidden / 4) * 4 + threadIdx.x; i < hidden; i += blockDim.x)
        dst[i] = src[i];
}

// [Last Token] Gather last hidden state
__global__ void gather_last_token_kernel(const float* __restrict__ normed,
                                        float* __restrict__ last,
                                        int batch, int seq_len, int hidden) {
    int b = blockIdx.x;
    if (b >= batch) return;

    const float* src = normed + ((size_t)b * seq_len + seq_len - 1) * hidden;
    float* dst = last + (size_t)b * hidden;

    for (int i = threadIdx.x * 4; i < (hidden / 4) * 4; i += blockDim.x * 4)
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
    for (int i = (hidden / 4) * 4 + threadIdx.x; i < hidden; i += blockDim.x)
        dst[i] = src[i];
}

// [MoE Routing]
__global__ void moe_topk_route_kernel(const float* __restrict__ router_logits,
                                      const float* __restrict__ expert_bias,
                                      int num_tokens,
                                      int* __restrict__ topk_indices,
                                      float* __restrict__ topk_weights) {
    int token = blockIdx.x;
    if (token >= num_tokens) return;

    int e = threadIdx.x;
    __shared__ float sh_score[NUM_EXPERTS], sh_weight[NUM_EXPERTS];

    if (e < NUM_EXPERTS) {
        float w = 1.0f / (1.0f + __expf(-router_logits[token * NUM_EXPERTS + e]));
        sh_score[e] = w + (expert_bias && USE_EXPERT_BIAS ? expert_bias[e] : 0.0f);
        sh_weight[e] = w;
    }
    __syncthreads();

    if (e != 0) return;

    int out_base = token * NUM_EXPERTS_PER_TOK;
    float selected_w[NUM_EXPERTS_PER_TOK];

    #pragma unroll
    for (int k = 0; k < NUM_EXPERTS_PER_TOK; k++) {
        int best_i = 0;
        float best = sh_score[0];
        for (int i = 1; i < NUM_EXPERTS; i++)
            if (sh_score[i] > best) { best = sh_score[i]; best_i = i; }
        topk_indices[out_base + k] = best_i;
        selected_w[k] = sh_weight[best_i];
        sh_score[best_i] = -1e20f;
    }

    if (NORM_TOPK_PROB) {
        float sum = 0.0f;
        for (int k = 0; k < NUM_EXPERTS_PER_TOK; k++) sum += selected_w[k];
        if (sum > 1e-6f)
            for (int k = 0; k < NUM_EXPERTS_PER_TOK; k++) selected_w[k] /= sum;
    }

    for (int k = 0; k < NUM_EXPERTS_PER_TOK; k++)
        topk_weights[out_base + k] = selected_w[k] * ROUTED_SCALING_FACTOR;
}

// [MoE Gather/Scatter Kernels]
__global__ void gather_moe_input_kernel(const float* x, float* sorted_x, const int* map_indices, 
                                        int num_assignments, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_assignments * hidden) return;
    sorted_x[idx] = x[map_indices[idx / hidden] * hidden + idx % hidden];
}

__global__ void scatter_moe_output_kernel(const float* sorted_output, float* y, 
                                          const int* map_indices, const float* weights,
                                          int num_assignments, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_assignments * hidden) return;
    int row = idx / hidden;
    atomicAdd(&y[map_indices[row] * hidden + idx % hidden], sorted_output[idx] * weights[row]);
}

__global__ void compute_expert_counts_kernel(const int* topk_indices, int* expert_counts, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) atomicAdd(&expert_counts[topk_indices[idx]], 1);
}

__global__ void scatter_moe_index_kernel(const int* topk_indices, const float* topk_weights,
                                         int* map_indices, float* sorted_weights,
                                         int* expert_write_pos, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int pos = atomicAdd(&expert_write_pos[topk_indices[idx]], 1);
    map_indices[pos] = idx / k;
    sorted_weights[pos] = topk_weights[idx];
}
// [Attention] Permute (B, S, H, D) -> (B, H, S, D)
__global__ void permute_0213_kernel(const float* src, float* dst, int B, int S, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * S * H * D) return;
    int d = idx % D, h = (idx / D) % H, s = (idx / D / H) % S, b = idx / D / H / S;
    dst[((b * H + h) * S + s) * D + d] = src[idx];
}

// [Attention] Causal Mask
__global__ void causal_mask_kernel(float* scores, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < seq_len * seq_len && (idx % seq_len) > (idx / seq_len))
        scores[idx] = -INFINITY;
}

// ============================================================================
// Batched Fused Attention Kernels (Parallelized across batch and heads)
// ============================================================================

// Simple batched Q @ K^T kernel - each thread computes one element
// Q, K: (batch * num_heads, seq_len, head_dim)
#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))
#define FETCH_FLOAT4(pointer) (reinterpret_cast<const float4*>(&(pointer))[0])
#define STORE_FLOAT4(pointer, value) (reinterpret_cast<float4*>(&(pointer))[0] = value)

// Optimized Batched QK Kernel (Q * K^T)
// Q: (B*H, S, D)
// K: (B*H, S, D)
// Scores: (B*H, S, S)
// M = S, N = S, K = D
// Block: 128x128 output tile. Thread: 8x8.
// BK = 16.
__global__ __launch_bounds__(256)
void batched_qk_kernel(const float* __restrict__ Q,
                       const float* __restrict__ K,
                       float* __restrict__ scores,
                       int batch_heads, int seq_len, int head_dim,
                       float scale) {
    // Constants
    const int BM = 128;
    const int BN = 128;
    const int BK = 16;
    const int TM = 8;
    const int TN = 8;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bz = blockIdx.z; // Batch index

    // Offset pointers for the current batch
    int q_offset = bz * seq_len * head_dim;
    int k_offset = bz * seq_len * head_dim;
    int s_offset = bz * seq_len * seq_len;

    const float* A = Q + q_offset;
    const float* B = K + k_offset;
    float* C = scores + s_offset;

    int M = seq_len;
    int N = seq_len;
    int K_dim = head_dim;

    // Shared memory
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    // Registers
    float accum[TM][TN] = {0.0f};

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int A_row_base = by * BM;
    int B_row_base = bx * BN;

    int write_idx = 0;
    int read_idx = 0;

    // Vectorized loading indices
    int t_row = tid / 2;       // 0..127
    int t_col = (tid % 2) * 8; // 0 or 8

    // Load first tile
    {
        // Load A (Q)
        int row = t_row;
        int col = t_col;
        int g_r = A_row_base + row;
        int g_c = col;

        if (g_r < M && g_c < K_dim) {
             if (g_c + 4 <= K_dim) {
                float4 v1 = FETCH_FLOAT4(A[g_r * K_dim + g_c]);
                float4 v2 = FETCH_FLOAT4(A[g_r * K_dim + g_c + 4]);
                As[0][col + 0][row] = v1.x; As[0][col + 1][row] = v1.y;
                As[0][col + 2][row] = v1.z; As[0][col + 3][row] = v1.w;
                As[0][col + 4][row] = v2.x; As[0][col + 5][row] = v2.y;
                As[0][col + 6][row] = v2.z; As[0][col + 7][row] = v2.w;
             } else {
                 for (int i = 0; i < 8; ++i) {
                     if (g_c + i < K_dim) As[0][col + i][row] = A[g_r * K_dim + g_c + i];
                     else As[0][col + i][row] = 0.0f;
                 }
             }
        } else {
            for (int i = 0; i < 8; ++i) As[0][col + i][row] = 0.0f;
        }

        // Load B (K)
        int g_n = B_row_base + row;
        int g_k = col;

        if (g_n < N && g_k < K_dim) {
            if (g_k + 4 <= K_dim) {
                float4 v1 = FETCH_FLOAT4(B[g_n * K_dim + g_k]);
                float4 v2 = FETCH_FLOAT4(B[g_n * K_dim + g_k + 4]);
                Bs[0][col + 0][row] = v1.x; Bs[0][col + 1][row] = v1.y;
                Bs[0][col + 2][row] = v1.z; Bs[0][col + 3][row] = v1.w;
                Bs[0][col + 4][row] = v2.x; Bs[0][col + 5][row] = v2.y;
                Bs[0][col + 6][row] = v2.z; Bs[0][col + 7][row] = v2.w;
            } else {
                for (int i = 0; i < 8; ++i) {
                    if (g_k + i < K_dim) Bs[0][col + i][row] = B[g_n * K_dim + g_k + i];
                    else Bs[0][col + i][row] = 0.0f;
                }
            }
        } else {
            for (int i = 0; i < 8; ++i) Bs[0][col + i][row] = 0.0f;
        }
    }

    __syncthreads();

    for (int k = BK; k < K_dim; k += BK) {
        write_idx = 1 - read_idx;

        // Compute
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

        // Load next tile
        {
            // Load A
            int row = t_row;
            int col = t_col;
            int g_r = A_row_base + row;
            int g_c = k + col;

            if (g_r < M && g_c < K_dim) {
                if (g_c + 4 <= K_dim) {
                    float4 v1 = FETCH_FLOAT4(A[g_r * K_dim + g_c]);
                    float4 v2 = FETCH_FLOAT4(A[g_r * K_dim + g_c + 4]);
                    As[write_idx][col + 0][row] = v1.x; As[write_idx][col + 1][row] = v1.y;
                    As[write_idx][col + 2][row] = v1.z; As[write_idx][col + 3][row] = v1.w;
                    As[write_idx][col + 4][row] = v2.x; As[write_idx][col + 5][row] = v2.y;
                    As[write_idx][col + 6][row] = v2.z; As[write_idx][col + 7][row] = v2.w;
                } else {
                    for (int i = 0; i < 8; ++i) {
                        if (g_c + i < K_dim) As[write_idx][col + i][row] = A[g_r * K_dim + g_c + i];
                        else As[write_idx][col + i][row] = 0.0f;
                    }
                }
            } else {
                for (int i = 0; i < 8; ++i) As[write_idx][col + i][row] = 0.0f;
            }

            // Load B
            int g_n = B_row_base + row;
            int g_k = k + col;

            if (g_n < N && g_k < K_dim) {
                if (g_k + 4 <= K_dim) {
                    float4 v1 = FETCH_FLOAT4(B[g_n * K_dim + g_k]);
                    float4 v2 = FETCH_FLOAT4(B[g_n * K_dim + g_k + 4]);
                    Bs[write_idx][col + 0][row] = v1.x; Bs[write_idx][col + 1][row] = v1.y;
                    Bs[write_idx][col + 2][row] = v1.z; Bs[write_idx][col + 3][row] = v1.w;
                    Bs[write_idx][col + 4][row] = v2.x; Bs[write_idx][col + 5][row] = v2.y;
                    Bs[write_idx][col + 6][row] = v2.z; Bs[write_idx][col + 7][row] = v2.w;
                } else {
                    for (int i = 0; i < 8; ++i) {
                        if (g_k + i < K_dim) Bs[write_idx][col + i][row] = B[g_n * K_dim + g_k + i];
                        else Bs[write_idx][col + i][row] = 0.0f;
                    }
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
                float val = accum[r][c] * scale;
                if (g_c > g_r) val = -INFINITY;
                C[g_r * N + g_c] = val;
            }
        }
    }
}

// Batched Softmax kernel: one block per (batch*head, row)
__global__ void batched_softmax_kernel(float* __restrict__ scores,
                                       int batch_heads, int seq_len) {
    extern __shared__ float sdata[];
    
    int bh = blockIdx.y;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    if (bh >= batch_heads || row >= seq_len) return;
    
    float* row_ptr = scores + (size_t)bh * seq_len * seq_len + (size_t)row * seq_len;
    
    // Find max
    float local_max = -FLT_MAX;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        local_max = fmaxf(local_max, row_ptr[i]);
    }
    sdata[tid] = local_max;
    __syncthreads();
    
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();
    
    // Compute exp and sum
    float local_sum = 0.0f;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        float val = expf(row_ptr[i] - max_val);
        row_ptr[i] = val;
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
    
    // Normalize
    for (int i = tid; i < seq_len; i += blockDim.x) {
        row_ptr[i] *= inv_sum;
    }
}

// Optimized Batched SV Kernel (Scores * V)
// Scores: (B*H, S, S)
// V: (B*H, S, D)
// Output: (B*H, S, D)
// M = S, K = S, N = D
__global__ void batched_sv_kernel(const float* __restrict__ scores,
                                  const float* __restrict__ V,
                                  float* __restrict__ output,
                                  int batch_heads, int seq_len, int head_dim) {
    const int TILE_SIZE = 32;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bz = blockIdx.z; // Batch

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    int M = seq_len;
    int K_dim = seq_len;
    int N = head_dim;

    // Offsets
    int s_offset = bz * M * K_dim;
    int v_offset = bz * K_dim * N;
    int o_offset = bz * M * N;

    const float* A = scores + s_offset;
    const float* B = V + v_offset;
    float* C = output + o_offset;

    float acc = 0.0f;

    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int num_tiles = (K_dim + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        int tile_k = t * TILE_SIZE;

        // Load A
        if (row < M && (tile_k + tx) < K_dim) {
            As[ty][tx] = A[row * K_dim + tile_k + tx];
        } else {
            As[ty][tx] = 0.0f;
        }

        // Load B
        if ((tile_k + ty) < K_dim && col < N) {
            Bs[ty][tx] = B[(tile_k + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        __syncthreads();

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

// Host function to launch batched attention
void launch_batched_attention(const Tensor& Q, const Tensor& K, const Tensor& V,
                              Tensor& output, float scale, int batch_heads, int seq_len, int head_dim, cudaStream_t stream = 0) {
    // Q @ K^T with causal masking
    Tensor scores({(size_t)batch_heads, (size_t)seq_len, (size_t)seq_len});
    
    // Optimized QK Kernel Launch
    // Block: 16x16 threads (256 threads)
    // Grid: (CEIL_DIV(N, 128), CEIL_DIV(M, 128), batch_heads)
    // M = seq_len, N = seq_len
    dim3 block_qk(16, 16);
    dim3 grid_qk(CEIL_DIV(seq_len, 128), CEIL_DIV(seq_len, 128), batch_heads);
    batched_qk_kernel<<<grid_qk, block_qk, 0, stream>>>(Q.data(), K.data(), scores.data(),
                                              batch_heads, seq_len, head_dim, scale);
    
    // Softmax
    int softmax_threads = 256;
    while (softmax_threads < seq_len && softmax_threads < 1024) softmax_threads *= 2;
    if (softmax_threads > 1024) softmax_threads = 1024;
    
    dim3 grid_softmax(seq_len, batch_heads);
    size_t smem_size = softmax_threads * sizeof(float);
    batched_softmax_kernel<<<grid_softmax, softmax_threads, smem_size, stream>>>(scores.data(),
                                                                          batch_heads, seq_len);
    
    // Optimized SV Kernel Launch
    // Block: 32x32 threads
    // Grid: (CEIL_DIV(N, 32), CEIL_DIV(M, 32), batch_heads)
    // M = seq_len, N = head_dim
    dim3 block_sv(32, 32);
    dim3 grid_sv(CEIL_DIV(head_dim, 32), CEIL_DIV(seq_len, 32), batch_heads);
    batched_sv_kernel<<<grid_sv, block_sv, 0, stream>>>(scores.data(), V.data(), output.data(),
                                              batch_heads, seq_len, head_dim);
}

// [ShortConv] Add Bias
__global__ void add_bias_flat_kernel(float* t, const float* bias, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int d = idx % dim;
    t[idx] += bias[d];
}

// [ShortConv] Transpose (0, 1, 2) -> (0, 2, 1)
__global__ void transpose_021_kernel(const float* src, float* dst, int B, int D1, int D2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D1 * D2) return;
    int d2 = idx % D2, d1 = (idx / D2) % D1, b = idx / D2 / D1;
    dst[(b * D2 + d2) * D1 + d1] = src[idx];
}

// [ShortConv] Split and Gate
__global__ void short_conv_split_gate_kernel(const float* BCx, float* B, float* C, float* gate, float* Bx, 
                                             int batch, int hidden, int seq) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * hidden * seq) return;
    
    int s = idx % seq, h = (idx / seq) % hidden, b = idx / seq / hidden;
    int base = b * 3 * hidden * seq;
    
    float vB = BCx[base + h * seq + s];
    float vC = BCx[base + (h + hidden) * seq + s];
    float vG = BCx[base + (h + 2*hidden) * seq + s];
    
    B[idx] = vB; C[idx] = vC; gate[idx] = vG; Bx[idx] = vB * vG;
}

// ============================================================================
// Kernel Launch Wrappers
// ============================================================================

#define LAUNCH_1D(kernel, n, ...) kernel<<<((n) + 255)/256, 256, 0, stream>>>(__VA_ARGS__)

void launch_permute_0213(const Tensor& src, Tensor& dst, cudaStream_t stream = 0) {
    int total = src.shape()[0] * src.shape()[1] * src.shape()[2] * src.shape()[3];
    LAUNCH_1D(permute_0213_kernel, total, src.data(), dst.data(),
              src.shape()[0], src.shape()[1], src.shape()[2], src.shape()[3]);
}

void launch_causal_mask(Tensor& scores, cudaStream_t stream = 0) {
    int n = scores.shape()[0] * scores.shape()[0];
    LAUNCH_1D(causal_mask_kernel, n, scores.data(), (int)scores.shape()[0]);
}

void launch_add_bias_flat(Tensor& t, const Tensor& bias, cudaStream_t stream = 0) {
    LAUNCH_1D(add_bias_flat_kernel, (int)t.size(), t.data(), bias.data(), (int)bias.size());
}

void launch_transpose_021(const Tensor& src, Tensor& dst, int d1, int d2, cudaStream_t stream = 0) {
    int batch = src.size() / (d1 * d2);
    LAUNCH_1D(transpose_021_kernel, (int)src.size(), src.data(), dst.data(), batch, d1, d2);
}

void launch_short_conv_split_gate(const Tensor& BCx, Tensor& B, Tensor& C, Tensor& x_gate, Tensor& Bx, cudaStream_t stream = 0) {
    int total = B.shape()[0] * B.shape()[1] * B.shape()[2];
    LAUNCH_1D(short_conv_split_gate_kernel, total, BCx.data(), B.data(), C.data(), x_gate.data(), Bx.data(),
              B.shape()[0], B.shape()[1], B.shape()[2]);
}

// ============================================================================
// Class Implementations
// ============================================================================

// MLP Implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file) {
    w1_ = Tensor::load_from_file(w1_file);
    w3_ = Tensor::load_from_file(w3_file);
    w2_ = Tensor::load_from_file(w2_file);
}

void MLP::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    size_t num_tokens;
    size_t hidden_size;
    
    if (x.ndim() == 3) {
        num_tokens = x.size(0) * x.size(1);
        hidden_size = x.size(2);
    } else {
        num_tokens = x.size(0);
        hidden_size = x.size(1);
    }
    
    size_t intermediate_size_local = w1_.size(0); 
    
    // Create 2D view for calculation
    Tensor x_flat = (x.ndim() == 3) ? x.view({num_tokens, hidden_size}) : x;

    // Per-stream temporary buffers: keeps exact math while allowing concurrent
    // execution on multiple CUDA streams (e.g., expert-parallel MoE) safely.
    struct MlpStreamWorkspace {
        Tensor gate_storage;
        Tensor up_storage;
        Tensor hidden_storage;
        Tensor y_storage;

        void ensure(size_t rows, size_t hidden_cols, size_t inter_cols) {
            auto ensure2d = [](Tensor& t, size_t r, size_t c) {
                if (t.size() == 0 || t.size(0) < r || t.size(1) != c) t = Tensor({r, c});
            };
            ensure2d(gate_storage, rows, inter_cols);
            ensure2d(up_storage, rows, inter_cols);
            ensure2d(hidden_storage, rows, inter_cols);
            ensure2d(y_storage, rows, hidden_cols);
        }
    };

    static thread_local std::unordered_map<uintptr_t, MlpStreamWorkspace> ws_by_stream;
    MlpStreamWorkspace& ws = ws_by_stream[reinterpret_cast<uintptr_t>(stream)];
    ws.ensure(num_tokens, hidden_size, intermediate_size_local);

    // 1. Column Parallel Part (W1, W3)
    Tensor gate({num_tokens, intermediate_size_local}, ws.gate_storage.data(), false);
    tensor_ops::matmul_transposed(x_flat, w1_, gate, stream);

    Tensor up({num_tokens, intermediate_size_local}, ws.up_storage.data(), false);
    tensor_ops::matmul_transposed(x_flat, w3_, up, stream);

    Tensor hidden({num_tokens, intermediate_size_local}, ws.hidden_storage.data(), false);
    tensor_ops::silu_mul(gate, up, hidden, stream);

    // 2. Row Parallel Part (W2)
    Tensor y_flat({num_tokens, hidden_size}, ws.y_storage.data(), false);
    tensor_ops::matmul_transposed(hidden, w2_, y_flat, stream);

    if (y.size() == 0) {
        y = Tensor(x.shape());
    }

    CHECK_CUDA(cudaMemcpyAsync(y.data(), y_flat.data(), y.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

// SparseMoeBlock Implementation

// [Thread Safety] Workspace structure for MoE to handle per-thread buffers
struct MoeThreadWorkspace {
    int* d_topk_indices = nullptr;
    float* d_topk_weights = nullptr;
    
    int* d_expert_counts = nullptr;
    int* d_expert_offsets = nullptr;
    int* d_expert_write_pos = nullptr;
    
    int* h_expert_counts = nullptr;
    int* h_expert_offsets = nullptr;
    
    int* d_map_indices = nullptr;
    float* d_weights = nullptr;

    // [수정 1] 정렬된 입력/출력을 위한 영속적 버퍼 추가
    float* d_sorted_input = nullptr;
    float* d_sorted_output = nullptr;
    size_t sorted_capacity = 0; // float 개수 기준 용량
    
    void* d_scan_temp = nullptr;
    size_t scan_temp_bytes = 0;
    
    size_t topk_capacity = 0;
    size_t map_capacity = 0;
    
    cudaStream_t meta_stream = nullptr;
    cudaEvent_t meta_ready_event = nullptr;
    
    // For single-rank expert parallelism
    std::vector<cudaStream_t> expert_streams;
    std::vector<cudaEvent_t> expert_done_events;
    cudaEvent_t gather_done_event = nullptr;
    bool streams_initialized = false;

    ~MoeThreadWorkspace() {
        if (d_topk_indices) cudaFree(d_topk_indices);
        if (d_topk_weights) cudaFree(d_topk_weights);
        if (d_expert_counts) cudaFree(d_expert_counts);
        if (d_expert_offsets) cudaFree(d_expert_offsets);
        if (d_expert_write_pos) cudaFree(d_expert_write_pos);
        if (h_expert_counts) cudaFreeHost(h_expert_counts);
        if (h_expert_offsets) cudaFreeHost(h_expert_offsets);
        if (d_map_indices) cudaFree(d_map_indices);
        if (d_weights) cudaFree(d_weights);
        
        // [수정 2] 버퍼 해제 추가
        if (d_sorted_input) cudaFree(d_sorted_input);
        if (d_sorted_output) cudaFree(d_sorted_output);

        if (d_scan_temp) cudaFree(d_scan_temp);
        
        if (meta_stream) cudaStreamDestroy(meta_stream);
        if (meta_ready_event) cudaEventDestroy(meta_ready_event);
        if (gather_done_event) cudaEventDestroy(gather_done_event);
        
        for (auto s : expert_streams) cudaStreamDestroy(s);
        for (auto e : expert_done_events) cudaEventDestroy(e);
    }

    void init_streams() {
        if (meta_stream) return;
        CHECK_CUDA(cudaStreamCreateWithFlags(&meta_stream, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&meta_ready_event, cudaEventDisableTiming));
    }
    
    void init_expert_streams(int count) {
        if (streams_initialized) return;
        expert_streams.resize(count);
        expert_done_events.resize(count);
        for(int i=0; i<count; ++i) {
             CHECK_CUDA(cudaStreamCreateWithFlags(&expert_streams[i], cudaStreamNonBlocking));
             CHECK_CUDA(cudaEventCreateWithFlags(&expert_done_events[i], cudaEventDisableTiming));
        }
        CHECK_CUDA(cudaEventCreateWithFlags(&gather_done_event, cudaEventDisableTiming));
        streams_initialized = true;
    }
};

// Helper to access thread-local workspace
static MoeThreadWorkspace& get_moe_workspace() {
    static thread_local MoeThreadWorkspace ws;
    return ws;
}

SparseMoeBlock::SparseMoeBlock(int layer_idx) {
    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str());
    
    experts_.reserve(NUM_EXPERTS);
    for (size_t i = 0; i < NUM_EXPERTS; i++) {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w3.weight";
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
    
    if (USE_EXPERT_BIAS) {
        std::stringstream ss_bias;
        ss_bias << "layers." << layer_idx << ".feed_forward.expert_bias";
        expert_bias_ = Tensor::load_from_file(ss_bias.str());
    }
    
    // Note: We skip member variable allocation here because we use thread-local workspaces
    // to support multi-threaded pipelining in main.cpp. 
}

SparseMoeBlock::~SparseMoeBlock() {
    // Destructor doesn't need to free thread-local workspaces (they are static).
}

void SparseMoeBlock::route_tokens(const Tensor& router_logits, cudaStream_t stream) {
    size_t num_tokens = router_logits.size(0);
    size_t out_elems = num_tokens * NUM_EXPERTS_PER_TOK;

    MoeThreadWorkspace& ws = get_moe_workspace();

    // Ensure device buffers
    if (ws.topk_capacity < num_tokens) {
        if (ws.d_topk_indices) CHECK_CUDA(cudaFree(ws.d_topk_indices));
        if (ws.d_topk_weights) CHECK_CUDA(cudaFree(ws.d_topk_weights));
        CHECK_CUDA(cudaMalloc(&ws.d_topk_indices, out_elems * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&ws.d_topk_weights, out_elems * sizeof(float)));
        ws.topk_capacity = num_tokens;
    }

    const float* bias_ptr = (USE_EXPERT_BIAS && expert_bias_.size() > 0) ? expert_bias_.data() : nullptr;
    moe_topk_route_kernel<<<(int)num_tokens, 32, 0, stream>>>(router_logits.data(), bias_ptr, (int)num_tokens,
                                                              ws.d_topk_indices, ws.d_topk_weights);
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t num_tokens = batch * seq_len;
    
    MoeThreadWorkspace& ws = get_moe_workspace();
    ws.init_streams(); 

    // Ensure common buffers exist
    if (!ws.d_expert_counts) {
        CHECK_CUDA(cudaMalloc(&ws.d_expert_counts, NUM_EXPERTS * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&ws.d_expert_offsets, NUM_EXPERTS * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&ws.d_expert_write_pos, NUM_EXPERTS * sizeof(int)));
        CHECK_CUDA(cudaMallocHost(&ws.h_expert_counts, NUM_EXPERTS * sizeof(int)));
        CHECK_CUDA(cudaMallocHost(&ws.h_expert_offsets, NUM_EXPERTS * sizeof(int)));
    }
    
    Tensor x_flat = x.view({num_tokens, hidden_size});
    router_logits = Tensor({num_tokens, NUM_EXPERTS});
    tensor_ops::matmul_transposed(x_flat, gate_, router_logits, stream);
    
    route_tokens(router_logits, stream);
    
    // [Performance Optimization] GPU-based Sort & Gather
    int total_assignments = num_tokens * NUM_EXPERTS_PER_TOK;

    // 1. Reset counts
    CHECK_CUDA(cudaMemsetAsync(ws.d_expert_counts, 0, NUM_EXPERTS * sizeof(int), stream));
    
    // 2. Count experts
    int threads = 256;
    int blocks = (total_assignments + threads - 1) / threads;
    compute_expert_counts_kernel<<<blocks, threads, 0, stream>>>(ws.d_topk_indices, ws.d_expert_counts, total_assignments);

    // 3. Offsets on GPU
    {
        void* temp = ws.d_scan_temp;
        size_t temp_bytes = ws.scan_temp_bytes;
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes,
                                                 ws.d_expert_counts, ws.d_expert_offsets,
                                                 (int)NUM_EXPERTS, stream));
        if (temp == nullptr || temp_bytes > ws.scan_temp_bytes) {
            if (ws.d_scan_temp) CHECK_CUDA(cudaFree(ws.d_scan_temp));
            CHECK_CUDA(cudaMalloc(&ws.d_scan_temp, temp_bytes));
            ws.scan_temp_bytes = temp_bytes;
        }
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(ws.d_scan_temp, ws.scan_temp_bytes,
                                                 ws.d_expert_counts, ws.d_expert_offsets,
                                                 (int)NUM_EXPERTS, stream));
    }

    // 4. Initialize write positions
    CHECK_CUDA(cudaMemcpyAsync(ws.d_expert_write_pos, ws.d_expert_offsets, NUM_EXPERTS * sizeof(int),
                               cudaMemcpyDeviceToDevice, stream));

    // 5. Kick off tiny metadata copy
    CHECK_CUDA(cudaEventRecord(ws.meta_ready_event, stream));
    CHECK_CUDA(cudaStreamWaitEvent(ws.meta_stream, ws.meta_ready_event, 0));
    CHECK_CUDA(cudaMemcpyAsync(ws.h_expert_counts, ws.d_expert_counts, NUM_EXPERTS * sizeof(int),
                               cudaMemcpyDeviceToHost, ws.meta_stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.h_expert_offsets, ws.d_expert_offsets, NUM_EXPERTS * sizeof(int),
                               cudaMemcpyDeviceToHost, ws.meta_stream));
    
    // 6. Scatter Indices
    if (ws.map_capacity < (size_t)total_assignments) {
        if (ws.d_map_indices) CHECK_CUDA(cudaFree(ws.d_map_indices));
        if (ws.d_weights) CHECK_CUDA(cudaFree(ws.d_weights));
        CHECK_CUDA(cudaMalloc(&ws.d_map_indices, total_assignments * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&ws.d_weights, total_assignments * sizeof(float)));
        ws.map_capacity = (size_t)total_assignments;
    }
    
    scatter_moe_index_kernel<<<blocks, threads, 0, stream>>>(ws.d_topk_indices, ws.d_topk_weights,
                                                             ws.d_map_indices, ws.d_weights,
                                                             ws.d_expert_write_pos, total_assignments, NUM_EXPERTS_PER_TOK);
    
    // [수정 3] Tensor 객체 대신 Workspace 버퍼 사용
    // 7. Gather
    size_t needed_elems = (size_t)total_assignments * hidden_size;
    if (ws.sorted_capacity < needed_elems) {
        if (ws.d_sorted_input) CHECK_CUDA(cudaFree(ws.d_sorted_input));
        if (ws.d_sorted_output) CHECK_CUDA(cudaFree(ws.d_sorted_output));
        CHECK_CUDA(cudaMalloc(&ws.d_sorted_input, needed_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&ws.d_sorted_output, needed_elems * sizeof(float)));
        ws.sorted_capacity = needed_elems;
    }

    blocks = (total_assignments * hidden_size + threads - 1) / threads;
    gather_moe_input_kernel<<<blocks, threads, 0, stream>>>(x_flat.data(), ws.d_sorted_input, ws.d_map_indices, 
                                                            total_assignments, hidden_size);

    // 8. Expert Execution
    // Sync metadata (small D2H); required to know expert counts/offsets.
    CHECK_CUDA(cudaStreamSynchronize(ws.meta_stream));

    std::vector<int> expert_offsets(NUM_EXPERTS);
    std::vector<int> expert_counts(NUM_EXPERTS);
    for (int i = 0; i < NUM_EXPERTS; i++) {
        expert_counts[i] = ws.h_expert_counts[i];
        expert_offsets[i] = ws.h_expert_offsets[i];
    }

    for (size_t e = 0; e < NUM_EXPERTS; e++) {
        int count = expert_counts[e];
        if (count == 0) continue;
        int offset = expert_offsets[e];

        // Raw pointers wrapped as Tensor views (copy=false).
        Tensor expert_in_view({(size_t)count, hidden_size}, ws.d_sorted_input + (size_t)offset * hidden_size, false);
        Tensor expert_out_view({(size_t)count, hidden_size}, ws.d_sorted_output + (size_t)offset * hidden_size, false);

        experts_[e].forward(expert_in_view, expert_out_view, stream);
    }
    
    // 9. Scatter
    y = Tensor({batch, seq_len, hidden_size});
    y.zero(); 
    
    // [수정 5] sorted_output 대신 Workspace 버퍼 사용
    scatter_moe_output_kernel<<<blocks, threads, 0, stream>>>(ws.d_sorted_output, y.data(), 
                                                              ws.d_map_indices, ws.d_weights,
                                                              total_assignments, hidden_size);

}

// Attention Implementation
Attention::Attention(int layer_idx) : layer_idx_(layer_idx) {
    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    q_proj_ = Tensor::load_from_file(ss_q.str());
    k_proj_ = Tensor::load_from_file(ss_k.str());
    v_proj_ = Tensor::load_from_file(ss_v.str());
    o_proj_ = Tensor::load_from_file(ss_o.str());
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str());
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str());
}

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);

    size_t local_num_q_heads = (size_t)q_proj_.size(0) / (size_t)HEAD_DIM;
    size_t local_num_kv_heads = (size_t)k_proj_.size(0) / (size_t)HEAD_DIM;
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    Tensor q_proj_out({batch * seq_len, local_num_q_heads * HEAD_DIM});
    Tensor k_proj_out({batch * seq_len, local_num_kv_heads * HEAD_DIM});
    Tensor v_proj_out({batch * seq_len, local_num_kv_heads * HEAD_DIM});
    
    tensor_ops::matmul_transposed(x_flat, q_proj_, q_proj_out, stream);
    tensor_ops::matmul_transposed(x_flat, k_proj_, k_proj_out, stream);
    tensor_ops::matmul_transposed(x_flat, v_proj_, v_proj_out, stream);
    
    Tensor q_reshaped({batch, seq_len, local_num_q_heads, HEAD_DIM});
    Tensor k_reshaped({batch, seq_len, local_num_kv_heads, HEAD_DIM});
    Tensor v_reshaped({batch, seq_len, local_num_kv_heads, HEAD_DIM});
    
    CHECK_CUDA(cudaMemcpyAsync(q_reshaped.data(), q_proj_out.data(), q_reshaped.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(k_reshaped.data(), k_proj_out.data(), k_reshaped.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(v_reshaped.data(), v_proj_out.data(), v_reshaped.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    
    Tensor q_normed({batch, seq_len, local_num_q_heads, HEAD_DIM});
    Tensor k_normed({batch, seq_len, local_num_kv_heads, HEAD_DIM});
    q_layernorm_->forward(q_reshaped, q_normed, stream);
    k_layernorm_->forward(k_reshaped, k_normed, stream);
    
    Tensor q({batch, local_num_q_heads, seq_len, HEAD_DIM});
    Tensor k({batch, local_num_kv_heads, seq_len, HEAD_DIM});
    Tensor v({batch, local_num_kv_heads, seq_len, HEAD_DIM});
    
    launch_permute_0213(q_normed, q, stream);
    launch_permute_0213(k_normed, k, stream);
    launch_permute_0213(v_reshaped, v, stream);
    
    tensor_ops::apply_rotary_pos_emb(q, k, cos, sin, stream);
    
    Tensor k_repeated({batch, local_num_q_heads, seq_len, HEAD_DIM});
    Tensor v_repeated({batch, local_num_q_heads, seq_len, HEAD_DIM});
    size_t n_rep_local = local_num_q_heads / local_num_kv_heads;
    if (n_rep_local < 1) n_rep_local = 1;
    tensor_ops::repeat_kv(k, n_rep_local, k_repeated, stream);
    tensor_ops::repeat_kv(v, n_rep_local, v_repeated, stream);
    
    float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    Tensor attn_output({batch, local_num_q_heads, seq_len, HEAD_DIM});
    
    int batch_heads = batch * local_num_q_heads;
    launch_batched_attention(q, k_repeated, v_repeated, attn_output, scale, 
                             batch_heads, seq_len, HEAD_DIM, stream);
    
    Tensor attn_permuted({batch, seq_len, local_num_q_heads, HEAD_DIM});
    launch_permute_0213(attn_output, attn_permuted, stream);
    
    Tensor attn_flat = attn_permuted.view({batch * seq_len, local_num_q_heads * HEAD_DIM});
    Tensor output_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat, stream);
    
    output_flat.reshape({batch, seq_len, hidden_size});
    if (output.size() == 0) output = Tensor({batch, seq_len, hidden_size});
    CHECK_CUDA(cudaMemcpyAsync(output.data(), output_flat.data(), output.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

// ShortConv Implementation
ShortConv::ShortConv(int layer_idx) : layer_idx_(layer_idx) {
    std::stringstream ss_conv, ss_in, ss_out;
    ss_conv << "layers." << layer_idx << ".conv.conv.weight";
    ss_in << "layers." << layer_idx << ".conv.in_proj.weight";
    ss_out << "layers." << layer_idx << ".conv.out_proj.weight";
    
    conv_weight_ = Tensor::load_from_file(ss_conv.str());
    in_proj_weight_ = Tensor::load_from_file(ss_in.str());
    out_proj_weight_ = Tensor::load_from_file(ss_out.str());
    
    if (USE_CONV_BIAS) {
        std::stringstream ss_b1, ss_b2, ss_b3;
        ss_b1 << "layers." << layer_idx << ".conv.conv.bias";
        ss_b2 << "layers." << layer_idx << ".conv.in_proj.bias";
        ss_b3 << "layers." << layer_idx << ".conv.out_proj.bias";
        if (g_model_loader->has_tensor(ss_b1.str())) conv_bias_ = Tensor::load_from_file(ss_b1.str());
        if (g_model_loader->has_tensor(ss_b2.str())) in_proj_bias_ = Tensor::load_from_file(ss_b2.str());
        if (g_model_loader->has_tensor(ss_b3.str())) out_proj_bias_ = Tensor::load_from_file(ss_b3.str());
    }
}

void ShortConv::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    Tensor in_proj_out({batch * seq_len, 3 * hidden_size});
    tensor_ops::matmul_transposed(x_flat, in_proj_weight_, in_proj_out, stream);
    
    if (USE_CONV_BIAS && in_proj_bias_.size() > 0) launch_add_bias_flat(in_proj_out, in_proj_bias_, stream);
    
    Tensor BCx({batch, 3 * hidden_size, seq_len});
    launch_transpose_021(in_proj_out, BCx, seq_len, 3*hidden_size, stream);
    
    Tensor B({batch, hidden_size, seq_len});
    Tensor C({batch, hidden_size, seq_len});
    Tensor x_gate({batch, hidden_size, seq_len});
    Tensor Bx({batch, hidden_size, seq_len});
    
    launch_short_conv_split_gate(BCx, B, C, x_gate, Bx, stream);
    
    Tensor conv_out({batch, hidden_size, seq_len});
    tensor_ops::causal_conv1d(Bx, conv_weight_, USE_CONV_BIAS ? &conv_bias_ : nullptr, conv_out, stream);
    
    Tensor y_pre({batch, hidden_size, seq_len});
    tensor_ops::mul(C, conv_out, y_pre, stream);
    
    Tensor y_pre_transposed({batch, seq_len, hidden_size});
    launch_transpose_021(y_pre, y_pre_transposed, hidden_size, seq_len, stream); 
    
    Tensor y_pre_flat = y_pre_transposed.view({batch * seq_len, hidden_size});
    Tensor y_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(y_pre_flat, out_proj_weight_, y_flat, stream);
    
    if (USE_CONV_BIAS && out_proj_bias_.size() > 0) launch_add_bias_flat(y_flat, out_proj_bias_, stream);
    
    y_flat.reshape({batch, seq_len, hidden_size});
    if (y.size() == 0) y = Tensor({batch, seq_len, hidden_size});
    CHECK_CUDA(cudaMemcpyAsync(y.data(), y_flat.data(), y.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

// ============================================================================
// DecoderLayer & LFM2Model Implementation
// ============================================================================

DecoderLayer::DecoderLayer(int layer_idx, bool is_attention_layer)
    : layer_idx_(layer_idx), is_attention_layer_(is_attention_layer) {
    
    std::stringstream ss_norm1, ss_norm2;
    ss_norm1 << "layers." << layer_idx << ".operator_norm.weight";
    ss_norm2 << "layers." << layer_idx << ".ffn_norm.weight";
    
    input_layernorm_ = std::make_unique<RMSNorm>(ss_norm1.str());
    post_attention_layernorm_ = std::make_unique<RMSNorm>(ss_norm2.str());
    
    if (is_attention_layer) {
        self_attn_ = std::make_unique<Attention>(layer_idx);
    } else {
        short_conv_ = std::make_unique<ShortConv>(layer_idx);
    }
    
    if (static_cast<size_t>(layer_idx) >= NUM_DENSE_LAYERS) {
        moe_block_ = std::make_unique<SparseMoeBlock>(layer_idx);
    } else {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.w3.weight";
        dense_mlp_ = std::make_unique<MLP>(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
}

void DecoderLayer::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                          const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    Tensor normed_input(x.shape());
    input_layernorm_->forward(x, normed_input, stream);
    
    Tensor attn_output(x.shape());
    if (is_attention_layer_) {
        self_attn_->forward(normed_input, cos, sin, attention_mask, attn_output, stream);
    } else {
        short_conv_->forward(normed_input, attn_output, stream);
    }
    
    Tensor hidden_states(x.shape());
    tensor_ops::add(x, attn_output, hidden_states, stream);
    
    Tensor normed_hidden(x.shape());
    post_attention_layernorm_->forward(hidden_states, normed_hidden, stream);
    
    Tensor ffn_output;
    if (moe_block_) {
        Tensor router_logits;
        moe_block_->forward(normed_hidden, ffn_output, router_logits, stream);
    } else {
        dense_mlp_->forward(normed_hidden, ffn_output, stream);
    }
    
    tensor_ops::add(hidden_states, ffn_output, output, stream);
}

// LFM2Model Implementation
LFM2Model::LFM2Model(const std::string& model_file) {
    MPI_Comm_rank(g_pp_comm, &pp_rank_);
    MPI_Comm_size(g_pp_comm, &pp_size_);

    // PP mode: contiguous block partition: [begin, end)
    layer_begin_ = (size_t)((uint64_t)NUM_HIDDEN_LAYERS * (uint64_t)pp_rank_ / (uint64_t)pp_size_);
    layer_end_   = (size_t)((uint64_t)NUM_HIDDEN_LAYERS * (uint64_t)(pp_rank_ + 1) / (uint64_t)pp_size_);

    if (pp_rank_ == 0) std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
    
    g_model_loader = std::make_unique<ModelLoader>(model_file);
    
    load_embeddings();
    load_layers();
    load_output_layers();
    
    rotary_emb_ = std::make_unique<RotaryEmbedding>();
    
    if (pp_rank_ == 0) std::cout << "Model loaded successfully!" << std::endl;
}

void LFM2Model::load_embeddings() {
    // Only stage 0 needs token embeddings.
    if (pp_size_ != 1 && pp_rank_ != 0) return;
    if (pp_rank_ == 0) std::cout << "Loading embeddings..." << std::endl;
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
    if (pp_rank_ == 0) std::cout << "  Embeddings shape: " << embed_tokens_.size(0) << " x " << embed_tokens_.size(1) << std::endl;
}

void LFM2Model::load_layers() {
    if (pp_rank_ == 0) {
        std::cout << "Loading decoder layers (pipeline partitioned)..." << std::endl;
        std::cout << "  pp_size=" << pp_size_ << ", NUM_HIDDEN_LAYERS=" << NUM_HIDDEN_LAYERS << std::endl;
    }

    const size_t local_count = layer_end_ - layer_begin_;
    layers_.reserve(local_count);
    for (size_t i = layer_begin_; i < layer_end_; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        if (pp_rank_ == 0) {
            std::cout << "  Stage " << pp_rank_ << " loads Layer " << i << ": "
                      << (is_attention ? "Attention" : "Conv") << std::endl;
        }
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention));
    }
}

void LFM2Model::load_output_layers() {
    // Only the last stage needs the final norm + lm_head.
    if (!(pp_size_ == 1 || pp_rank_ == pp_size_ - 1)) return;

    if (pp_rank_ == 0) std::cout << "Loading output layers..." << std::endl;

    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight");

    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight");
    } else {
        // Tied weights case: last stage may not have embeddings loaded.
        lm_head_ = Tensor::load_from_file("embed_tokens.weight");
        if (pp_rank_ == 0) std::cout << "  Using tied weights for LM head" << std::endl;
    }
}

void LFM2Model::forward(const std::vector<int>& input_ids, Tensor& logits) {
    const size_t batch = 1;
    const size_t seq_len = input_ids.size();

    int* d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ids, seq_len * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_ids, input_ids.data(), seq_len * sizeof(int), cudaMemcpyHostToDevice));
    forward_batch(d_ids, batch, seq_len, logits);
    CHECK_CUDA(cudaFree(d_ids));
}

void LFM2Model::forward_batch(const int* input_ids_device, size_t batch, size_t seq_len, Tensor& logits, cudaStream_t stream) {
    if (batch == 0 || seq_len == 0) {
        logits = Tensor();
        return;
    }

    constexpr int TAG_ACT = 100;
    constexpr int TAG_LOGITS = 200;
    const int act_count = (int)(batch * seq_len * HIDDEN_SIZE);

    // Pinned host staging buffers for MPI transfers (robust even without full CUDA-aware semantics)
    static thread_local float* h_stage_act = nullptr;
    static thread_local size_t h_stage_act_cap = 0;
    static thread_local float* h_stage_logits = nullptr;
    static thread_local size_t h_stage_logits_cap = 0;
    auto ensure_pinned = [](float*& buf, size_t& cap, size_t count) {
        if (cap >= count) return;
        if (buf) CHECK_CUDA(cudaFreeHost(buf));
        CHECK_CUDA(cudaMallocHost(&buf, count * sizeof(float)));
        cap = count;
    };

    Tensor hidden_states({batch, seq_len, HIDDEN_SIZE});

    if (pp_size_ == 1 || pp_rank_ == 0) {
        const int total_tokens = (int)(batch * seq_len);
        const int hidden = (int)HIDDEN_SIZE;
        embedding_lookup_kernel<<<total_tokens, 256, 0, stream>>>(embed_tokens_.data(), input_ids_device, hidden_states.data(), total_tokens, hidden);
        CHECK_CUDA(cudaGetLastError());
    } else {
        ensure_pinned(h_stage_act, h_stage_act_cap, (size_t)act_count);
        MPI_Recv(h_stage_act, act_count, MPI_FLOAT, pp_rank_ - 1, TAG_ACT, g_pp_comm, MPI_STATUS_IGNORE);
        CHECK_CUDA(cudaMemcpyAsync(hidden_states.data(), h_stage_act, (size_t)act_count * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    Tensor cos({seq_len, HEAD_DIM});
    Tensor sin({seq_len, HEAD_DIM});
    rotary_emb_->forward(seq_len, cos, sin, stream);

    Tensor* attention_mask = nullptr;
    for (size_t i = 0; i < layers_.size(); i++) {
        Tensor output({batch, seq_len, HIDDEN_SIZE});
        layers_[i]->forward(hidden_states, cos, sin, attention_mask, output, stream);
        hidden_states = std::move(output);
    }

    const bool is_last_stage = (pp_rank_ == pp_size_ - 1);
    if (!is_last_stage) {
        ensure_pinned(h_stage_act, h_stage_act_cap, (size_t)act_count);
        CHECK_CUDA(cudaMemcpyAsync(h_stage_act, hidden_states.data(), (size_t)act_count * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        MPI_Send(h_stage_act, act_count, MPI_FLOAT, pp_rank_ + 1, TAG_ACT, g_pp_comm);

        // Only stage 0 returns logits to the caller.
        if (pp_rank_ == 0) {
            if (logits.size() != batch * VOCAB_SIZE) logits = Tensor({batch, VOCAB_SIZE});
            else logits.reshape({batch, VOCAB_SIZE});
            const int logits_count = (int)(batch * VOCAB_SIZE);
            ensure_pinned(h_stage_logits, h_stage_logits_cap, (size_t)logits_count);
            MPI_Recv(h_stage_logits, logits_count, MPI_FLOAT, pp_size_ - 1, TAG_LOGITS, g_pp_comm, MPI_STATUS_IGNORE);
            CHECK_CUDA(cudaMemcpyAsync(logits.data(), h_stage_logits, (size_t)logits_count * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        } else {
            logits = Tensor();
        }
        return;
    }

    // Last stage computes final projection.
    Tensor normed_output({batch, seq_len, HIDDEN_SIZE});
    norm_->forward(hidden_states, normed_output, stream);

    Tensor last_hidden_flat({batch, HIDDEN_SIZE});
    gather_last_token_kernel<<<(int)batch, 256, 0, stream>>>(normed_output.data(), last_hidden_flat.data(), (int)batch, (int)seq_len, (int)HIDDEN_SIZE);
    CHECK_CUDA(cudaGetLastError());

    Tensor local_logits({batch, VOCAB_SIZE});
    tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, local_logits, stream);

    if (pp_size_ == 1 || pp_rank_ == 0) {
        logits = std::move(local_logits);
        return;
    }

    const int logits_count = (int)(batch * VOCAB_SIZE);
    ensure_pinned(h_stage_logits, h_stage_logits_cap, (size_t)logits_count);
    CHECK_CUDA(cudaMemcpyAsync(h_stage_logits, local_logits.data(), (size_t)logits_count * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    MPI_Send(h_stage_logits, logits_count, MPI_FLOAT, 0, TAG_LOGITS, g_pp_comm);
    logits = Tensor();
}

void LFM2Model::forward_batch_pipelined(const int* input_ids_device,
                                       size_t batch,
                                       size_t seq_len,
                                       size_t micro_batch,
                                       Tensor& logits,
                                       cudaStream_t stream) {
    if (batch == 0 || seq_len == 0) {
        logits = Tensor();
        return;
    }

    // Fallback to the existing implementation when pipeline-parallel is not enabled.
    if (pp_size_ == 1) {
        forward_batch(input_ids_device, batch, seq_len, logits, stream);
        return;
    }

    if (micro_batch == 0) micro_batch = batch;
    micro_batch = std::min(micro_batch, batch);

    constexpr int TAG_ACT = 100;
    constexpr int TAG_LOGITS = 200;

    const size_t num_micro = (batch + micro_batch - 1) / micro_batch;
    std::vector<int> mb_bsz(num_micro);
    std::vector<int> act_count(num_micro);
    std::vector<int> logits_count(num_micro);
    for (size_t mb = 0; mb < num_micro; ++mb) {
        const size_t b0 = mb * micro_batch;
        const int cur_b = (int)std::min(micro_batch, batch - b0);
        mb_bsz[mb] = cur_b;
        act_count[mb] = (int)((size_t)cur_b * seq_len * HIDDEN_SIZE);
        logits_count[mb] = (int)((size_t)cur_b * VOCAB_SIZE);
    }

    const bool is_first_stage = (pp_rank_ == 0);
    const bool is_last_stage = (pp_rank_ == pp_size_ - 1);

    // Precompute RoPE caches once per call.
    Tensor cos({seq_len, HEAD_DIM});
    Tensor sin({seq_len, HEAD_DIM});
    rotary_emb_->forward(seq_len, cos, sin, stream);
    Tensor* attention_mask = nullptr;

    // Bounded in-flight pipeline: keep only a small number of outstanding MPI ops.
    constexpr int DEPTH = 2;

    // Pinned host staging buffers (per-slot). We keep separate buffers for input activations,
    // output activations, and logits to avoid reuse hazards.
    auto alloc_pinned_slots = [](std::vector<float*>& bufs, size_t count_elems) {
        for (float*& p : bufs) {
            if (p) CHECK_CUDA(cudaFreeHost(p));
            CHECK_CUDA(cudaMallocHost(&p, count_elems * sizeof(float)));
        }
    };

    const size_t max_act = (size_t)micro_batch * seq_len * HIDDEN_SIZE;
    const size_t max_logits = (size_t)micro_batch * VOCAB_SIZE;

    std::vector<float*> h_act_in(DEPTH, nullptr);
    std::vector<float*> h_act_out(DEPTH, nullptr);
    std::vector<float*> h_logits_in(DEPTH, nullptr);
    std::vector<float*> h_logits_out(DEPTH, nullptr);

    if (!is_first_stage) alloc_pinned_slots(h_act_in, max_act);
    if (!is_last_stage) alloc_pinned_slots(h_act_out, max_act);
    if (is_first_stage) alloc_pinned_slots(h_logits_in, max_logits);
    if (is_last_stage) alloc_pinned_slots(h_logits_out, max_logits);

    std::vector<MPI_Request> req_recv_act(DEPTH, MPI_REQUEST_NULL);
    std::vector<MPI_Request> req_send_act(DEPTH, MPI_REQUEST_NULL);
    std::vector<MPI_Request> req_recv_logits(DEPTH, MPI_REQUEST_NULL);
    std::vector<MPI_Request> req_send_logits(DEPTH, MPI_REQUEST_NULL);

    // Per-slot CUDA events to decouple GPU copies from MPI progression.
    // This avoids CPU-blocking cudaStreamSynchronize() and enables real overlap.
    std::vector<cudaEvent_t> evt_act_h2d_done(DEPTH, nullptr);
    std::vector<cudaEvent_t> evt_logits_h2d_done(DEPTH, nullptr);
    std::vector<cudaEvent_t> evt_act_d2h_done(DEPTH, nullptr);
    std::vector<cudaEvent_t> evt_logits_d2h_done(DEPTH, nullptr);

    auto create_events = [](std::vector<cudaEvent_t>& evts) {
        for (size_t i = 0; i < evts.size(); ++i) {
            CHECK_CUDA(cudaEventCreateWithFlags(&evts[i], cudaEventDisableTiming));
        }
    };
    auto destroy_events = [](std::vector<cudaEvent_t>& evts) {
        for (cudaEvent_t& e : evts) {
            if (e) CHECK_CUDA(cudaEventDestroy(e));
            e = nullptr;
        }
    };

    // Deferred operations (single-threaded progress engine).
    std::vector<char> act_send_pending(DEPTH, 0);
    std::vector<int> act_send_count(DEPTH, 0);
    std::vector<char> logits_send_pending(DEPTH, 0);
    std::vector<int> logits_send_count(DEPTH, 0);

    std::vector<char> act_repost_pending(DEPTH, 0);
    std::vector<size_t> act_repost_mb(DEPTH, 0);
    std::vector<char> logits_repost_pending(DEPTH, 0);
    std::vector<size_t> logits_repost_mb(DEPTH, 0);

    auto wait_req = [](MPI_Request& r) {
        if (r != MPI_REQUEST_NULL) {
            MPI_Wait(&r, MPI_STATUS_IGNORE);
            r = MPI_REQUEST_NULL;
        }
    };

    create_events(evt_act_h2d_done);
    create_events(evt_logits_h2d_done);
    create_events(evt_act_d2h_done);
    create_events(evt_logits_d2h_done);

    auto progress_comm = [&]() {
        // Post pending activation sends once D2H completes.
        if (!is_last_stage) {
            for (int s = 0; s < DEPTH; ++s) {
                if (!act_send_pending[s]) continue;
                cudaError_t st = cudaEventQuery(evt_act_d2h_done[s]);
                if (st == cudaSuccess) {
                    MPI_Isend(h_act_out[s], act_send_count[s], MPI_FLOAT, pp_rank_ + 1, TAG_ACT, g_pp_comm, &req_send_act[s]);
                    act_send_pending[s] = 0;
                } else if (st != cudaErrorNotReady) {
                    CHECK_CUDA(st);
                }
            }
        }

        // Post pending logits sends once D2H completes.
        if (is_last_stage) {
            for (int s = 0; s < DEPTH; ++s) {
                if (!logits_send_pending[s]) continue;
                cudaError_t st = cudaEventQuery(evt_logits_d2h_done[s]);
                if (st == cudaSuccess) {
                    MPI_Isend(h_logits_out[s], logits_send_count[s], MPI_FLOAT, 0, TAG_LOGITS, g_pp_comm, &req_send_logits[s]);
                    logits_send_pending[s] = 0;
                } else if (st != cudaErrorNotReady) {
                    CHECK_CUDA(st);
                }
            }
        }

        // Re-post pending activation receives once the previous H2D has consumed the host buffer.
        if (!is_first_stage) {
            for (int s = 0; s < DEPTH; ++s) {
                if (!act_repost_pending[s]) continue;
                cudaError_t st = cudaEventQuery(evt_act_h2d_done[s]);
                if (st == cudaSuccess) {
                    const size_t mb_idx = act_repost_mb[s];
                    if (mb_idx < num_micro) {
                        MPI_Irecv(h_act_in[s], act_count[mb_idx], MPI_FLOAT, pp_rank_ - 1, TAG_ACT, g_pp_comm, &req_recv_act[s]);
                    }
                    act_repost_pending[s] = 0;
                } else if (st != cudaErrorNotReady) {
                    CHECK_CUDA(st);
                }
            }
        }

        // Re-post pending logits receives on stage 0 once the previous H2D has consumed the host buffer.
        if (is_first_stage) {
            for (int s = 0; s < DEPTH; ++s) {
                if (!logits_repost_pending[s]) continue;
                cudaError_t st = cudaEventQuery(evt_logits_h2d_done[s]);
                if (st == cudaSuccess) {
                    const size_t mb_idx = logits_repost_mb[s];
                    if (mb_idx < num_micro) {
                        MPI_Irecv(h_logits_in[s], logits_count[mb_idx], MPI_FLOAT, pp_size_ - 1, TAG_LOGITS, g_pp_comm, &req_recv_logits[s]);
                    }
                    logits_repost_pending[s] = 0;
                } else if (st != cudaErrorNotReady) {
                    CHECK_CUDA(st);
                }
            }
        }
    };

    // Wait for an MPI request while still progressing deferred CUDA-event gated MPI ops.
    // This prevents a deadlock where a stage blocks in MPI_Wait before it has a chance
    // to post pending Isend/Irecv operations for other in-flight microbatches.
    auto wait_req_progress = [&](MPI_Request& r) {
        if (r == MPI_REQUEST_NULL) return;
        int done = 0;
        while (!done) {
            progress_comm();
            MPI_Test(&r, &done, MPI_STATUS_IGNORE);
            if (!done) sched_yield();
        }
        r = MPI_REQUEST_NULL;
    };

    // Stage 0 allocates the full output logits tensor and receives logits microbatches into it.
    if (is_first_stage) {
        logits = Tensor({batch, VOCAB_SIZE});
        for (size_t mb = 0; mb < std::min(num_micro, (size_t)DEPTH); ++mb) {
            const int slot = (int)(mb % DEPTH);
            MPI_Irecv(h_logits_in[slot], logits_count[mb], MPI_FLOAT, pp_size_ - 1, TAG_LOGITS, g_pp_comm, &req_recv_logits[slot]);
        }
    } else {
        logits = Tensor();
    }

    // Non-first stages pre-post activation receives.
    if (!is_first_stage) {
        for (size_t mb = 0; mb < std::min(num_micro, (size_t)DEPTH); ++mb) {
            const int slot = (int)(mb % DEPTH);
            MPI_Irecv(h_act_in[slot], act_count[mb], MPI_FLOAT, pp_rank_ - 1, TAG_ACT, g_pp_comm, &req_recv_act[slot]);
        }
    }

    for (size_t mb = 0; mb < num_micro; ++mb) {
        const int slot = (int)(mb % DEPTH);
        const int cur_b = mb_bsz[mb];
        const size_t b0 = mb * micro_batch;

        // Opportunistically progress deferred MPI ops (no CPU blocking).
        progress_comm();

        // If we're about to reuse a slot for receives, make sure the previous recv is done and committed.
        if (is_first_stage && mb >= (size_t)DEPTH) {
            // Consume logits recv for the microbatch DEPTH steps behind (same slot).
            const size_t done_mb = mb - DEPTH;
            wait_req_progress(req_recv_logits[slot]);
            const size_t out_off = done_mb * micro_batch;
            CHECK_CUDA(cudaMemcpyAsync(logits.data() + out_off * VOCAB_SIZE,
                                       h_logits_in[slot],
                                       (size_t)logits_count[done_mb] * sizeof(float),
                                       cudaMemcpyHostToDevice,
                                       stream));

            // IMPORTANT: do not reuse h_logits_in[slot] for the next MPI_Irecv until the H2D copy
            // has consumed the host buffer. Record an event and defer the repost.
            CHECK_CUDA(cudaEventRecord(evt_logits_h2d_done[slot], stream));
            const size_t next_mb = mb;
            if (next_mb < num_micro) {
                logits_repost_pending[slot] = 1;
                logits_repost_mb[slot] = next_mb;
            }
        }

        // Input activations: either embeddings (stage0) or recv from prev stage.
        Tensor hidden_states({(size_t)cur_b, seq_len, HIDDEN_SIZE});
        if (is_first_stage) {
            const int total_tokens = (int)((size_t)cur_b * seq_len);
            const int hidden = (int)HIDDEN_SIZE;
            const size_t id_off = b0 * seq_len;
            embedding_lookup_kernel<<<total_tokens, 256, 0, stream>>>(
                embed_tokens_.data(), input_ids_device + id_off, hidden_states.data(), total_tokens, hidden);
            CHECK_CUDA(cudaGetLastError());
        } else {
            // Wait for the activation recv of this microbatch.
            if (req_recv_act[slot] == MPI_REQUEST_NULL && act_repost_pending[slot] && act_repost_mb[slot] == mb) {
                // We reached the reuse point before H2D consumption finished; force completion.
                CHECK_CUDA(cudaEventSynchronize(evt_act_h2d_done[slot]));
                MPI_Irecv(h_act_in[slot], act_count[mb], MPI_FLOAT, pp_rank_ - 1, TAG_ACT, g_pp_comm, &req_recv_act[slot]);
                act_repost_pending[slot] = 0;
            }
            wait_req_progress(req_recv_act[slot]);
            CHECK_CUDA(cudaMemcpyAsync(hidden_states.data(),
                                       h_act_in[slot],
                                       (size_t)act_count[mb] * sizeof(float),
                                       cudaMemcpyHostToDevice,
                                       stream));

            // Defer reposting the next activation recv until the H2D copy has consumed the host buffer.
            CHECK_CUDA(cudaEventRecord(evt_act_h2d_done[slot], stream));
            const size_t next_mb = mb + DEPTH;
            if (next_mb < num_micro) {
                act_repost_pending[slot] = 1;
                act_repost_mb[slot] = next_mb;
            }
        }

        // Run local layers for this stage.
        for (size_t i = 0; i < layers_.size(); i++) {
            Tensor out({(size_t)cur_b, seq_len, HIDDEN_SIZE});
            layers_[i]->forward(hidden_states, cos, sin, attention_mask, out, stream);
            hidden_states = std::move(out);
        }

        if (!is_last_stage) {
            // Ensure we don't overwrite an in-flight or pending send buffer.
            progress_comm();
            if (act_send_pending[slot]) {
                CHECK_CUDA(cudaEventSynchronize(evt_act_d2h_done[slot]));
                MPI_Isend(h_act_out[slot], act_send_count[slot], MPI_FLOAT, pp_rank_ + 1, TAG_ACT, g_pp_comm, &req_send_act[slot]);
                act_send_pending[slot] = 0;
            }
            wait_req_progress(req_send_act[slot]);
            CHECK_CUDA(cudaMemcpyAsync(h_act_out[slot],
                                       hidden_states.data(),
                                       (size_t)act_count[mb] * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream));

            // Defer MPI_Isend until the D2H copy completes.
            CHECK_CUDA(cudaEventRecord(evt_act_d2h_done[slot], stream));
            act_send_pending[slot] = 1;
            act_send_count[slot] = act_count[mb];
        } else {
            // Last stage produces logits for this microbatch and sends them to stage 0.
            Tensor normed_output({(size_t)cur_b, seq_len, HIDDEN_SIZE});
            norm_->forward(hidden_states, normed_output, stream);

            Tensor last_hidden_flat({(size_t)cur_b, HIDDEN_SIZE});
            gather_last_token_kernel<<<cur_b, 256, 0, stream>>>(
                normed_output.data(), last_hidden_flat.data(), cur_b, (int)seq_len, (int)HIDDEN_SIZE);
            CHECK_CUDA(cudaGetLastError());

            Tensor local_logits({(size_t)cur_b, VOCAB_SIZE});
            tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, local_logits, stream);

            wait_req_progress(req_send_logits[slot]);
            CHECK_CUDA(cudaMemcpyAsync(h_logits_out[slot],
                                       local_logits.data(),
                                       (size_t)logits_count[mb] * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream));

            // Defer MPI_Isend until the D2H copy completes.
            CHECK_CUDA(cudaEventRecord(evt_logits_d2h_done[slot], stream));
            logits_send_pending[slot] = 1;
            logits_send_count[slot] = logits_count[mb];
        }
    }

    // Make sure all deferred sends are posted before draining/waiting.
    progress_comm();
    for (int s = 0; s < DEPTH; ++s) {
        if (!is_last_stage && act_send_pending[s]) {
            CHECK_CUDA(cudaEventSynchronize(evt_act_d2h_done[s]));
            MPI_Isend(h_act_out[s], act_send_count[s], MPI_FLOAT, pp_rank_ + 1, TAG_ACT, g_pp_comm, &req_send_act[s]);
            act_send_pending[s] = 0;
        }
        if (is_last_stage && logits_send_pending[s]) {
            CHECK_CUDA(cudaEventSynchronize(evt_logits_d2h_done[s]));
            MPI_Isend(h_logits_out[s], logits_send_count[s], MPI_FLOAT, 0, TAG_LOGITS, g_pp_comm, &req_send_logits[s]);
            logits_send_pending[s] = 0;
        }
    }

    // Drain outstanding receives/sends.
    if (is_first_stage) {
        const size_t start_mb = (num_micro >= (size_t)DEPTH) ? (num_micro - DEPTH) : 0;
        for (size_t mb = start_mb; mb < num_micro; ++mb) {
            const int slot = (int)(mb % DEPTH);
            if (req_recv_logits[slot] == MPI_REQUEST_NULL && logits_repost_pending[slot] && logits_repost_mb[slot] == mb) {
                // Force repost if we reached the reuse point early.
                CHECK_CUDA(cudaEventSynchronize(evt_logits_h2d_done[slot]));
                MPI_Irecv(h_logits_in[slot], logits_count[mb], MPI_FLOAT, pp_size_ - 1, TAG_LOGITS, g_pp_comm, &req_recv_logits[slot]);
                logits_repost_pending[slot] = 0;
            }
            wait_req_progress(req_recv_logits[slot]);
            const size_t out_off = mb * micro_batch;
            CHECK_CUDA(cudaMemcpyAsync(logits.data() + out_off * VOCAB_SIZE,
                                       h_logits_in[slot],
                                       (size_t)logits_count[mb] * sizeof(float),
                                       cudaMemcpyHostToDevice,
                                       stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    for (int s = 0; s < DEPTH; ++s) {
        wait_req(req_send_act[s]);
        wait_req(req_send_logits[s]);
        wait_req(req_recv_act[s]);
        wait_req(req_recv_logits[s]);
    }

    // Cleanup pinned buffers.
    auto free_slots = [](std::vector<float*>& bufs) {
        for (float*& p : bufs) {
            if (p) CHECK_CUDA(cudaFreeHost(p));
            p = nullptr;
        }
    };
    free_slots(h_act_in);
    free_slots(h_act_out);
    free_slots(h_logits_in);
    free_slots(h_logits_out);

    destroy_events(evt_act_h2d_done);
    destroy_events(evt_logits_h2d_done);
    destroy_events(evt_act_d2h_done);
    destroy_events(evt_logits_d2h_done);
}