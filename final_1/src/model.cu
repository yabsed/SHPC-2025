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

extern MPI_Comm g_tp_comm;

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// CUDA Kernels
// ============================================================================

// [Embedding] Gather token embeddings: out is (total_tokens, hidden)
__global__ void embedding_lookup_kernel(const float* __restrict__ embed,
                                       const int* __restrict__ ids,
                                       float* __restrict__ out,
                                       int total_tokens,
                                       int hidden) {
    int token = (int)blockIdx.x;
    if (token >= total_tokens) return;

    int tid = (int)threadIdx.x;
    int token_id = ids[token];

    const float* src = embed + (size_t)token_id * (size_t)hidden;
    float* dst = out + (size_t)token * (size_t)hidden;

    int h4 = (hidden / 4) * 4;
    for (int i = tid * 4; i < h4; i += (int)blockDim.x * 4) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        *reinterpret_cast<float4*>(dst + i) = v;
    }
    for (int i = h4 + tid; i < hidden; i += (int)blockDim.x) {
        dst[i] = src[i];
    }
}

// [Last Token] Gather last hidden state for each batch element: last is (batch, hidden)
__global__ void gather_last_token_kernel(const float* __restrict__ normed,
                                        float* __restrict__ last,
                                        int batch,
                                        int seq_len,
                                        int hidden) {
    int b = (int)blockIdx.x;
    if (b >= batch) return;

    int tid = (int)threadIdx.x;
    const float* src = normed + ((size_t)b * (size_t)seq_len + (size_t)(seq_len - 1)) * (size_t)hidden;
    float* dst = last + (size_t)b * (size_t)hidden;

    int h4 = (hidden / 4) * 4;
    for (int i = tid * 4; i < h4; i += (int)blockDim.x * 4) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        *reinterpret_cast<float4*>(dst + i) = v;
    }
    for (int i = h4 + tid; i < hidden; i += (int)blockDim.x) {
        dst[i] = src[i];
    }
}

// [MoE Routing]: compute top-k expert indices/weights per token on GPU.
// This removes the major bottleneck of D2H router logits + CPU partial_sort.
__global__ void moe_topk_route_kernel(const float* __restrict__ router_logits,
                                      const float* __restrict__ expert_bias,
                                      int num_tokens,
                                      int* __restrict__ topk_indices,
                                      float* __restrict__ topk_weights) {
    int token = blockIdx.x;
    if (token >= num_tokens) return;

    int e = threadIdx.x;
    __shared__ float sh_score[NUM_EXPERTS];
    __shared__ float sh_weight[NUM_EXPERTS];

    if (e < (int)NUM_EXPERTS) {
        float logit = router_logits[token * (int)NUM_EXPERTS + e];
        // sigmoid(logit)
        float w = 1.0f / (1.0f + __expf(-logit));
        float score = w;
        if (expert_bias != nullptr && USE_EXPERT_BIAS) {
            score += expert_bias[e];
        }
        sh_score[e] = score;
        sh_weight[e] = w;
    }
    __syncthreads();

    if (e == 0) {
        int out_base = token * (int)NUM_EXPERTS_PER_TOK;
        float selected_w[NUM_EXPERTS_PER_TOK];

        // Select top-k by score (k is small, NUM_EXPERTS is small).
        #pragma unroll
        for (int k = 0; k < (int)NUM_EXPERTS_PER_TOK; k++) {
            float best = -1e20f;
            int best_i = 0;
            for (int i = 0; i < (int)NUM_EXPERTS; i++) {
                float s = sh_score[i];
                if (s > best) {
                    best = s;
                    best_i = i;
                }
            }
            topk_indices[out_base + k] = best_i;
            selected_w[k] = sh_weight[best_i];
            sh_score[best_i] = -1e20f; // remove
        }

        if (NORM_TOPK_PROB) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < (int)NUM_EXPERTS_PER_TOK; k++) sum += selected_w[k];
            if (sum > 1e-6f) {
                #pragma unroll
                for (int k = 0; k < (int)NUM_EXPERTS_PER_TOK; k++) selected_w[k] /= sum;
            }
        }

        #pragma unroll
        for (int k = 0; k < (int)NUM_EXPERTS_PER_TOK; k++) {
            topk_weights[out_base + k] = selected_w[k] * ROUTED_SCALING_FACTOR;
        }
    }
}

// [MoE Gather]: Collect tokens assigned to specific experts
__global__ void gather_moe_input_kernel(const float* x, float* sorted_x, const int* map_indices, 
                                        int num_total_assignments, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_total_assignments * hidden_size) return;

    int row = idx / hidden_size;     // Row in sorted_x
    int col = idx % hidden_size;     // Hidden dimension
    
    int src_row = map_indices[row];  // Row in original x
    
    sorted_x[idx] = x[src_row * hidden_size + col];
}

// [MoE Scatter]: Accumulate expert outputs back to original positions
__global__ void scatter_moe_output_kernel(const float* sorted_output, float* y, 
                                          const int* map_indices, const float* weights,
                                          int num_total_assignments, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_total_assignments * hidden_size) return;

    int row = idx / hidden_size;
    int col = idx % hidden_size;

    int dest_row = map_indices[row]; // Row in y
    float weight = weights[row];     // Routing weight
    
    float val = sorted_output[idx] * weight;

    // Use atomicAdd because multiple experts might contribute to the same token
    atomicAdd(&y[dest_row * hidden_size + col], val);
}

// [MoE Sort]: Count experts
__global__ void compute_expert_counts_kernel(const int* topk_indices, int* expert_counts, int num_assignments) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_assignments) return;
    
    int expert_idx = topk_indices[idx];
    atomicAdd(&expert_counts[expert_idx], 1);
}

// [MoE Sort]: Scatter indices to sorted position
__global__ void scatter_moe_index_kernel(const int* topk_indices, const float* topk_weights,
                                         int* map_indices, float* sorted_weights,
                                         int* expert_write_pos, int num_assignments, int num_experts_per_tok) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_assignments) return;
    
    int expert_idx = topk_indices[idx];
    int pos = atomicAdd(&expert_write_pos[expert_idx], 1);
    
    // map_indices stores the original token index
    map_indices[pos] = idx / num_experts_per_tok;
    sorted_weights[pos] = topk_weights[idx];
}

// [Attention] Permute (B, S, H, D) -> (B, H, S, D)
__global__ void permute_0213_kernel(const float* src, float* dst, int B, int S, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * S * H * D) return;
    
    int d = idx % D;
    int temp = idx / D;
    int h = temp % H;
    temp /= H;
    int s = temp % S;
    int b = temp / S;
    
    int dst_idx = ((b * H + h) * S + s) * D + d;
    dst[dst_idx] = src[idx];
}

// [Attention] Causal Mask
__global__ void causal_mask_kernel(float* scores, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * seq_len) return;
    
    int c = idx % seq_len;
    int r = idx / seq_len;
    
    if (c > r) scores[idx] = -INFINITY;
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
    
    int d2 = idx % D2;
    int temp = idx / D2;
    int d1 = temp % D1;
    int b = temp / D1;
    
    int dst_idx = (b * D2 * D1) + (d2 * D1) + d1;
    dst[dst_idx] = src[idx];
}

// [ShortConv] Split and Gate
__global__ void short_conv_split_gate_kernel(const float* BCx, float* B, float* C, float* gate, float* Bx, 
                                             int batch, int hidden, int seq) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden * seq;
    if (idx >= total) return;
    
    int s = idx % seq;
    int temp = idx / seq;
    int h = temp % hidden;
    // int b = temp / hidden; // Unused but part of index logic
    
    // BCx is (B, 3H, S). B, C, Gate, Bx are (B, H, S)
    // Strides match logic in CPU version, adapted for flat array
    // BCx layout: [Batch][3*Hidden][Seq]
    
    // Reverse engineer flat index to (b, h, s) for output
    // idx = b * H * S + h * S + s
    int b = idx / (hidden * seq);
    
    // Offsets in BCx
    int b_offset = b * 3 * hidden * seq;
    int idx_B = b_offset + h * seq + s;
    int idx_C = b_offset + (h + hidden) * seq + s;
    int idx_G = b_offset + (h + 2*hidden) * seq + s;
    
    float val_B = BCx[idx_B];
    float val_C = BCx[idx_C];
    float val_G = BCx[idx_G];
    
    B[idx] = val_B;
    C[idx] = val_C;
    gate[idx] = val_G;
    Bx[idx] = val_B * val_G; // Element-wise mul
}

// ============================================================================
// Kernel Launch Wrappers
// ============================================================================

void launch_permute_0213(const Tensor& src, Tensor& dst, cudaStream_t stream = 0) {
    int B = src.shape()[0];
    int S = src.shape()[1];
    int H = src.shape()[2];
    int D = src.shape()[3];
    int total = B * S * H * D;
    permute_0213_kernel<<<(total + 255)/256, 256, 0, stream>>>(src.data(), dst.data(), B, S, H, D);
}

void launch_causal_mask(Tensor& scores, cudaStream_t stream = 0) {
    int seq_len = scores.shape()[0];
    causal_mask_kernel<<<(seq_len * seq_len + 255)/256, 256, 0, stream>>>(scores.data(), seq_len);
}

void launch_add_bias_flat(Tensor& t, const Tensor& bias, cudaStream_t stream = 0) {
    size_t total = t.size();
    size_t dim = bias.size();
    add_bias_flat_kernel<<<(total + 255)/256, 256, 0, stream>>>(t.data(), bias.data(), dim);
}

void launch_transpose_021(const Tensor& src, Tensor& dst, int d1, int d2, cudaStream_t stream = 0) {
    size_t total = src.size();
    int batch = total / (d1 * d2);
    transpose_021_kernel<<<(total + 255)/256, 256, 0, stream>>>(src.data(), dst.data(), batch, d1, d2);
}

void launch_short_conv_split_gate(const Tensor& BCx, Tensor& B, Tensor& C, Tensor& x_gate, Tensor& Bx, cudaStream_t stream = 0) {
    int batch = B.shape()[0];
    int hidden = B.shape()[1];
    int seq = B.shape()[2];
    int total = batch * hidden * seq;
    short_conv_split_gate_kernel<<<(total+255)/256, 256, 0, stream>>>(BCx.data(), B.data(), C.data(), x_gate.data(), Bx.data(),
                                                           batch, hidden, seq);
}

// ============================================================================
// Helper Functions for Tensor Parallelism
// ============================================================================

enum class SliceType {
    NONE,
    ROW,    // Split along dimension 0
    COLUMN  // Split along dimension 1
};

Tensor load_and_slice_tensor(const std::string& name, SliceType slice_type, int rank, int world_size) {
    Tensor full_tensor = Tensor::load_from_file(name);
    
    if (slice_type == SliceType::NONE || world_size == 1) {
        return full_tensor;
    }
    
    std::vector<size_t> shape = full_tensor.shape();
    size_t dim_to_split = (slice_type == SliceType::ROW) ? 0 : 1;
    
    if (shape[dim_to_split] % world_size != 0) {
        std::cerr << "Error: Dimension " << dim_to_split << " size " << shape[dim_to_split] 
                  << " not divisible by world size " << world_size << " for tensor " << name << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    size_t split_size = shape[dim_to_split] / world_size;
    std::vector<size_t> new_shape = shape;
    new_shape[dim_to_split] = split_size;
    
    Tensor sliced_tensor(new_shape);
    
    if (dim_to_split == 0) {
        size_t row_size = shape[1]; 
        size_t offset = rank * split_size * row_size;
        size_t count = split_size * row_size;
        CHECK_CUDA(cudaMemcpy(sliced_tensor.data(), full_tensor.data() + offset, count * sizeof(float), cudaMemcpyDeviceToDevice));
    } else {
        size_t height = shape[0];
        size_t width_bytes = split_size * sizeof(float);
        size_t src_pitch = shape[1] * sizeof(float);
        size_t dst_pitch = split_size * sizeof(float);
        size_t src_offset_bytes = rank * split_size * sizeof(float);
        CHECK_CUDA(cudaMemcpy2D(sliced_tensor.data(), dst_pitch, (char*)full_tensor.data() + src_offset_bytes, src_pitch, width_bytes, height, cudaMemcpyDeviceToDevice));
    }
    return sliced_tensor;
}

void tensor_allreduce_sum(Tensor& t, int rank, int world_size, cudaStream_t stream = 0) {
    if (world_size == 1) return;
    
    // If we are using host staging (default), we handle synchronization inside the staging block.
    // If we are using CUDA-aware MPI, we might need to sync.
    // However, since we modified the host staging block to be stream-aware, 
    // we can remove the top-level sync if we are sure we fall through to host staging.
    // But to be safe for CUDA-aware paths (which are rare/disabled by default), keep it conditional.
    
    size_t count = t.size();

    const char* enable_cuda_aware = std::getenv("SHPC_CUDA_AWARE_MPI");
    const char* disable_cuda_aware = std::getenv("SHPC_DISABLE_CUDA_AWARE_MPI");
    bool use_cuda_aware = (enable_cuda_aware && std::strcmp(enable_cuda_aware, "0") != 0) &&
                          !(disable_cuda_aware && std::strcmp(disable_cuda_aware, "0") != 0);

    // NOTE: Some MPI+UCX builds are CUDA-aware only for smaller payloads; large device-buffer
    // collectives can fail with MPI_ERR_TRUNCATE. Make the choice purely from message size so
    // every rank follows the same path.
    // Default: disable CUDA-aware collectives (device pointer) because some UCX/OpenMPI
    // configurations intermittently fail with MPI_ERR_TRUNCATE at moderate message sizes.
    // Opt-in by setting SHPC_CUDA_AWARE_MAX_BYTES (>0).
    constexpr size_t kCudaAwareMaxBytesDefault = 0;
    size_t cuda_aware_max_bytes = kCudaAwareMaxBytesDefault;
    if (const char* env_max = std::getenv("SHPC_CUDA_AWARE_MAX_BYTES")) {
        long long v = std::atoll(env_max);
        if (v > 0) cuda_aware_max_bytes = (size_t)v;
    }
    const size_t bytes = count * sizeof(float);

    // Optional: chunked CUDA-aware Allreduce to avoid MPI_ERR_TRUNCATE on large payloads.
    // Enabled when SHPC_CUDA_AWARE_CHUNK_BYTES > 0.
    size_t cuda_aware_chunk_bytes = 0;
    if (const char* env_chunk = std::getenv("SHPC_CUDA_AWARE_CHUNK_BYTES")) {
        long long v = std::atoll(env_chunk);
        if (v > 0) cuda_aware_chunk_bytes = (size_t)v;
    }

    if (use_cuda_aware && cuda_aware_chunk_bytes > 0 && count > 0) {
        if (stream) CHECK_CUDA(cudaStreamSynchronize(stream)); // Sync required for CUDA-aware MPI
        size_t chunk_elems = cuda_aware_chunk_bytes / sizeof(float);
        if (chunk_elems == 0) chunk_elems = 1;
        if (chunk_elems > (size_t)INT_MAX) chunk_elems = (size_t)INT_MAX;

        bool ok = true;
        for (size_t off = 0; off < count; off += chunk_elems) {
            int c = (int)std::min(chunk_elems, count - off);
            int rc = MPI_Allreduce(MPI_IN_PLACE, t.data() + off, c, MPI_FLOAT, MPI_SUM, g_tp_comm);
            if (rc != MPI_SUCCESS) {
                ok = false;
                break;
            }
        }
        if (ok) return;
    }

    if (use_cuda_aware && cuda_aware_max_bytes > 0 && count <= (size_t)INT_MAX && bytes <= cuda_aware_max_bytes) {
        if (stream) CHECK_CUDA(cudaStreamSynchronize(stream)); // Sync required for CUDA-aware MPI
        int rc = MPI_Allreduce(MPI_IN_PLACE, t.data(), (int)count, MPI_FLOAT, MPI_SUM, g_tp_comm);
        if (rc == MPI_SUCCESS) return;
    }

    // Host-staging fallback (pinned buffer reused to reduce overhead)
    struct PinnedHostBuffer {
        float* ptr = nullptr;
        size_t capacity = 0;
        ~PinnedHostBuffer() {
            if (ptr != nullptr) cudaFreeHost(ptr);
        }
        float* get(size_t n) {
            if (n > capacity) {
                if (ptr != nullptr) CHECK_CUDA(cudaFreeHost(ptr));
                CHECK_CUDA(cudaMallocHost(&ptr, n * sizeof(float)));
                capacity = n;
            }
            return ptr;
        }
    };

    static thread_local PinnedHostBuffer host;
    float* host_buffer = host.get(count);

    // Use async copies with the provided stream
    CHECK_CUDA(cudaMemcpyAsync(host_buffer, t.data(), bytes, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream)); // Wait for D2H
    
    MPI_Allreduce(MPI_IN_PLACE, host_buffer, (int)count, MPI_FLOAT, MPI_SUM, g_tp_comm);
    
    CHECK_CUDA(cudaMemcpyAsync(t.data(), host_buffer, bytes, cudaMemcpyHostToDevice, stream));
    // No need to sync here; subsequent kernels in the stream will wait for this H2D
}

// ============================================================================
// Class Implementations
// ============================================================================

// MLP Implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file) {
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);
    
    w1_ = load_and_slice_tensor(w1_file, SliceType::ROW, mpi_rank_, mpi_world_size_);
    w3_ = load_and_slice_tensor(w3_file, SliceType::ROW, mpi_rank_, mpi_world_size_);
    w2_ = load_and_slice_tensor(w2_file, SliceType::COLUMN, mpi_rank_, mpi_world_size_);
}

void MLP::forward(const Tensor& x, Tensor& y) {
    forward(x, y, 0, true);
}

void MLP::forward(const Tensor& x, Tensor& y, cudaStream_t stream, bool do_allreduce) {
    size_t num_tokens;
    size_t hidden_size;
    
    if (x.ndim() == 3) {
        num_tokens = x.size(0) * x.size(1);
        hidden_size = x.size(2);
    } else {
        // 2D case (MoE)
        num_tokens = x.size(0);
        hidden_size = x.size(1);
    }
    
    size_t intermediate_size_local = w1_.size(0); 
    
    // Create 2D view for calculation
    Tensor x_flat = (x.ndim() == 3) ? x.view({num_tokens, hidden_size}) : x;
    
    // 1. Column Parallel Part (W1, W3)
    if (gate_storage_.size() == 0 || gate_storage_.ndim() != 2 || gate_storage_.size(1) != intermediate_size_local || gate_storage_.size(0) < num_tokens) {
        gate_storage_ = Tensor({num_tokens, intermediate_size_local});
    }
    if (gate_silu_storage_.size() == 0 || gate_silu_storage_.ndim() != 2 || gate_silu_storage_.size(1) != intermediate_size_local || gate_silu_storage_.size(0) < num_tokens) {
        gate_silu_storage_ = Tensor({num_tokens, intermediate_size_local});
    }
    if (up_storage_.size() == 0 || up_storage_.ndim() != 2 || up_storage_.size(1) != intermediate_size_local || up_storage_.size(0) < num_tokens) {
        up_storage_ = Tensor({num_tokens, intermediate_size_local});
    }
    if (hidden_storage_.size() == 0 || hidden_storage_.ndim() != 2 || hidden_storage_.size(1) != intermediate_size_local || hidden_storage_.size(0) < num_tokens) {
        hidden_storage_ = Tensor({num_tokens, intermediate_size_local});
    }
    if (y_storage_.size() == 0 || y_storage_.ndim() != 2 || y_storage_.size(1) != hidden_size || y_storage_.size(0) < num_tokens) {
        y_storage_ = Tensor({num_tokens, hidden_size});
    }

    Tensor gate({num_tokens, intermediate_size_local}, gate_storage_.data(), false);
    tensor_ops::matmul_transposed(x_flat, w1_, gate, stream);
    
    Tensor gate_silu({num_tokens, intermediate_size_local}, gate_silu_storage_.data(), false);
    tensor_ops::silu(gate, gate_silu, stream);
    
    Tensor up({num_tokens, intermediate_size_local}, up_storage_.data(), false);
    tensor_ops::matmul_transposed(x_flat, w3_, up, stream);
    
    Tensor hidden({num_tokens, intermediate_size_local}, hidden_storage_.data(), false);
    tensor_ops::mul(gate_silu, up, hidden, stream);
    
    // 2. Row Parallel Part (W2)
    Tensor y_flat({num_tokens, hidden_size}, y_storage_.data(), false);
    tensor_ops::matmul_transposed(hidden, w2_, y_flat, stream);
    
    // 3. All Reduce (optional)
    // For MoE experts, num_tokens can vary per expert; reducing per-expert can trigger
    // MPI_ERR_TRUNCATE if ranks diverge. In that case we reduce once at the MoE block output.
    if (do_allreduce) {
        tensor_allreduce_sum(y_flat, mpi_rank_, mpi_world_size_, stream);
    }
    
    // Reshape output to match input shape
    // But y might be provided with specific shape or empty.
    // If x was 3D, y should be 3D. If x was 2D, y should be 2D.
    
    if (y.size() == 0) {
        y = Tensor(x.shape()); // Allocate same shape as x
    }

    CHECK_CUDA(cudaMemcpyAsync(y.data(), y_flat.data(), y.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

// SparseMoeBlock Implementation
SparseMoeBlock::SparseMoeBlock(int layer_idx) {
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);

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

    // Allocate GPU sorting buffers
    CHECK_CUDA(cudaMalloc(&d_expert_counts_, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_expert_offsets_, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_expert_write_pos_, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&h_expert_counts_, NUM_EXPERTS * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&h_expert_offsets_, NUM_EXPERTS * sizeof(int)));

    // Metadata stream/event for overlapping small D2H copies
    CHECK_CUDA(cudaStreamCreateWithFlags(&meta_stream_, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&meta_ready_event_, cudaEventDisableTiming));

    // Expert-parallel GPU resources (only beneficial when mpi_world_size_ == 1)
    // Keep it conservative to avoid creating too many streams.
    num_expert_streams_ = (int)std::min<size_t>(8, NUM_EXPERTS);
    expert_streams_.resize(num_expert_streams_);
    expert_done_events_.resize(num_expert_streams_);
    for (int i = 0; i < num_expert_streams_; i++) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&expert_streams_[i], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&expert_done_events_[i], cudaEventDisableTiming));
    }
    CHECK_CUDA(cudaEventCreateWithFlags(&gather_done_event_, cudaEventDisableTiming));
    expert_parallel_initialized_ = true;
}

SparseMoeBlock::~SparseMoeBlock() {
    if (d_topk_indices_ != nullptr) CHECK_CUDA(cudaFree(d_topk_indices_));
    if (d_topk_weights_ != nullptr) CHECK_CUDA(cudaFree(d_topk_weights_));
    if (d_map_indices_ != nullptr) CHECK_CUDA(cudaFree(d_map_indices_));
    if (d_weights_ != nullptr) CHECK_CUDA(cudaFree(d_weights_));

    if (d_expert_counts_ != nullptr) CHECK_CUDA(cudaFree(d_expert_counts_));
    if (d_expert_offsets_ != nullptr) CHECK_CUDA(cudaFree(d_expert_offsets_));
    if (d_expert_write_pos_ != nullptr) CHECK_CUDA(cudaFree(d_expert_write_pos_));
    if (h_expert_counts_ != nullptr) CHECK_CUDA(cudaFreeHost(h_expert_counts_));
    if (h_expert_offsets_ != nullptr) CHECK_CUDA(cudaFreeHost(h_expert_offsets_));

    if (d_scan_temp_ != nullptr) CHECK_CUDA(cudaFree(d_scan_temp_));
    if (meta_ready_event_ != nullptr) CHECK_CUDA(cudaEventDestroy(meta_ready_event_));
    if (meta_stream_ != nullptr) CHECK_CUDA(cudaStreamDestroy(meta_stream_));

    if (gather_done_event_ != nullptr) CHECK_CUDA(cudaEventDestroy(gather_done_event_));
    for (auto ev : expert_done_events_) {
        if (ev != nullptr) CHECK_CUDA(cudaEventDestroy(ev));
    }
    for (auto st : expert_streams_) {
        if (st != nullptr) CHECK_CUDA(cudaStreamDestroy(st));
    }
}

void SparseMoeBlock::route_tokens(const Tensor& router_logits, cudaStream_t stream) {
    size_t num_tokens = router_logits.size(0);
    size_t out_elems = num_tokens * NUM_EXPERTS_PER_TOK;

    // Ensure device buffers
    if (topk_capacity_tokens_ < num_tokens) {
        if (d_topk_indices_ != nullptr) CHECK_CUDA(cudaFree(d_topk_indices_));
        if (d_topk_weights_ != nullptr) CHECK_CUDA(cudaFree(d_topk_weights_));
        CHECK_CUDA(cudaMalloc(&d_topk_indices_, out_elems * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_topk_weights_, out_elems * sizeof(float)));
        topk_capacity_tokens_ = num_tokens;
    }

    // Run GPU routing
    const float* bias_ptr = (USE_EXPERT_BIAS && expert_bias_.size() > 0) ? expert_bias_.data() : nullptr;
    moe_topk_route_kernel<<<(int)num_tokens, 32, 0, stream>>>(router_logits.data(), bias_ptr, (int)num_tokens,
                                                   d_topk_indices_, d_topk_weights_);
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t num_tokens = batch * seq_len;
    
    Tensor x_flat = x.view({num_tokens, hidden_size});
    router_logits = Tensor({num_tokens, NUM_EXPERTS});
    tensor_ops::matmul_transposed(x_flat, gate_, router_logits, stream);
    
    route_tokens(router_logits, stream);
    
    // [Performance Optimization] GPU-based Sort & Gather
    int total_assignments = num_tokens * NUM_EXPERTS_PER_TOK;

    // 1. Reset counts
    CHECK_CUDA(cudaMemsetAsync(d_expert_counts_, 0, NUM_EXPERTS * sizeof(int), stream));
    
    // 2. Count experts
    int threads = 256;
    int blocks = (total_assignments + threads - 1) / threads;
    compute_expert_counts_kernel<<<blocks, threads, 0, stream>>>(d_topk_indices_, d_expert_counts_, total_assignments);

    // 3. Offsets on GPU (exclusive prefix-sum)
    // d_expert_offsets_[i] = sum_{j<i} d_expert_counts_[j]
    {
        void* temp = d_scan_temp_;
        size_t temp_bytes = scan_temp_bytes_;
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes,
                                                 d_expert_counts_, d_expert_offsets_,
                                                 (int)NUM_EXPERTS, stream));
        if (temp == nullptr || temp_bytes > scan_temp_bytes_) {
            if (d_scan_temp_ != nullptr) CHECK_CUDA(cudaFree(d_scan_temp_));
            CHECK_CUDA(cudaMalloc(&d_scan_temp_, temp_bytes));
            scan_temp_bytes_ = temp_bytes;
        }
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(d_scan_temp_, scan_temp_bytes_,
                                                 d_expert_counts_, d_expert_offsets_,
                                                 (int)NUM_EXPERTS, stream));
    }

    // 4. Initialize write positions from offsets (GPU -> GPU)
    CHECK_CUDA(cudaMemcpyAsync(d_expert_write_pos_, d_expert_offsets_, NUM_EXPERTS * sizeof(int),
                               cudaMemcpyDeviceToDevice, stream));

    // 5. Kick off tiny metadata copy (counts + offsets) on a separate stream.
    // This removes the early global sync; we will only sync right before launching per-expert MLPs.
    CHECK_CUDA(cudaEventRecord(meta_ready_event_, stream));
    CHECK_CUDA(cudaStreamWaitEvent(meta_stream_, meta_ready_event_, 0));
    CHECK_CUDA(cudaMemcpyAsync(h_expert_counts_, d_expert_counts_, NUM_EXPERTS * sizeof(int),
                               cudaMemcpyDeviceToHost, meta_stream_));
    CHECK_CUDA(cudaMemcpyAsync(h_expert_offsets_, d_expert_offsets_, NUM_EXPERTS * sizeof(int),
                               cudaMemcpyDeviceToHost, meta_stream_));
    
    // 6. Scatter Indices (GPU)
    // Ensure buffers
    if (map_capacity_ < (size_t)total_assignments) {
        if (d_map_indices_ != nullptr) CHECK_CUDA(cudaFree(d_map_indices_));
        if (d_weights_ != nullptr) CHECK_CUDA(cudaFree(d_weights_));
        CHECK_CUDA(cudaMalloc(&d_map_indices_, total_assignments * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_weights_, total_assignments * sizeof(float)));
        map_capacity_ = (size_t)total_assignments;
    }
    
    scatter_moe_index_kernel<<<blocks, threads, 0, stream>>>(d_topk_indices_, d_topk_weights_,
                                                  d_map_indices_, d_weights_,
                                                  d_expert_write_pos_, total_assignments, NUM_EXPERTS_PER_TOK);
    
    // 7. Gather
    Tensor sorted_input({(size_t)total_assignments, hidden_size});
    blocks = (total_assignments * hidden_size + threads - 1) / threads;
    gather_moe_input_kernel<<<blocks, threads, 0, stream>>>(x_flat.data(), sorted_input.data(), d_map_indices_, 
                                                 total_assignments, hidden_size);

    // Mark gather completion for non-default streams
    if (expert_parallel_initialized_ && mpi_world_size_ == 1 && num_expert_streams_ > 0) {
        CHECK_CUDA(cudaEventRecord(gather_done_event_, stream));
        for (int s = 0; s < num_expert_streams_; s++) {
            CHECK_CUDA(cudaStreamWaitEvent(expert_streams_[s], gather_done_event_, 0));
        }
    }
    
    // 4. Batch Execution
    Tensor sorted_output({(size_t)total_assignments, hidden_size});

    // Ensure expert metadata is available before we build per-expert views.
    // (Tiny copy is overlapped with scatter/gather above.)
    CHECK_CUDA(cudaStreamSynchronize(meta_stream_));

    std::vector<int> expert_offsets(NUM_EXPERTS);
    std::vector<int> expert_counts(NUM_EXPERTS);
    for (int i = 0; i < NUM_EXPERTS; i++) {
        expert_counts[i] = h_expert_counts_[i];
        expert_offsets[i] = h_expert_offsets_[i];
    }

    if (expert_parallel_initialized_ && mpi_world_size_ == 1 && num_expert_streams_ > 0) {
        // Expert-parallel GPU execution via multiple streams (single-rank only)
        for (size_t e = 0; e < NUM_EXPERTS; e++) {
            int count = expert_counts[e];
            if (count == 0) continue;

            int offset = expert_offsets[e];
            cudaStream_t estream = expert_streams_[(int)(e % (size_t)num_expert_streams_)];

            Tensor expert_in_view({(size_t)count, hidden_size},
                                  sorted_input.data() + offset * hidden_size,
                                  false);

            Tensor expert_out_view({(size_t)count, hidden_size},
                                   sorted_output.data() + offset * hidden_size,
                                   false);

            experts_[e].forward(expert_in_view, expert_out_view, estream, true);
        }

        // Synchronize default stream before scatter
        for (int s = 0; s < num_expert_streams_; s++) {
            CHECK_CUDA(cudaEventRecord(expert_done_events_[s], expert_streams_[s]));
            CHECK_CUDA(cudaStreamWaitEvent(stream, expert_done_events_[s], 0));
        }
    } else {
        // Fallback: sequential execution (e.g., tensor-parallel MPI ranks)
        for (size_t e = 0; e < NUM_EXPERTS; e++) {
            int count = expert_counts[e];
            if (count == 0) continue;

            int offset = expert_offsets[e];

            Tensor expert_in_view({(size_t)count, hidden_size},
                                  sorted_input.data() + offset * hidden_size,
                                  false);

            Tensor expert_out_view({(size_t)count, hidden_size},
                                   sorted_output.data() + offset * hidden_size,
                                   false);

            // IMPORTANT: skip per-expert Allreduce in TP mode; we'll reduce once after scatter.
            experts_[e].forward(expert_in_view, expert_out_view, stream, false);
        }
    }
    
    // 5. Scatter (Accumulate)
    y = Tensor({batch, seq_len, hidden_size});
    y.zero(); 
    
    scatter_moe_output_kernel<<<blocks, threads, 0, stream>>>(sorted_output.data(), y.data(), 
                                                   d_map_indices_, d_weights_,
                                                   total_assignments, hidden_size);

    // Tensor-parallel reduction: do it once on the fixed-size output (batch*seq_len*hidden)
    // so all ranks call Allreduce with identical counts.
    Tensor y_flat = y.view({num_tokens, hidden_size});
    tensor_allreduce_sum(y_flat, mpi_rank_, mpi_world_size_, stream);
}

// Attention Implementation
Attention::Attention(int layer_idx) : layer_idx_(layer_idx) {
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);

    // KV heads are fewer than Q heads (GQA). When TP degree exceeds NUM_KEY_VALUE_HEADS,
    // we cannot shard K/V by tp_size without splitting within a head (HEAD_DIM).
    // For the 4-node setting (tp=16, kv_heads=8), we shard K/V by kv_heads (=8)
    // and replicate each K/V shard across 2 ranks.
    int kv_world_size = mpi_world_size_;
    int kv_rank = mpi_rank_;
    if (mpi_world_size_ > (int)NUM_KEY_VALUE_HEADS) {
        if (mpi_world_size_ % (int)NUM_KEY_VALUE_HEADS != 0) {
            if (mpi_rank_ == 0) {
                fprintf(stderr,
                        "Error: tp_size=%d must be divisible by NUM_KEY_VALUE_HEADS=%zu for KV replication.\n",
                        mpi_world_size_, NUM_KEY_VALUE_HEADS);
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        const int kv_rep = mpi_world_size_ / (int)NUM_KEY_VALUE_HEADS;
        kv_world_size = (int)NUM_KEY_VALUE_HEADS;
        kv_rank = mpi_rank_ / kv_rep; // maps ranks {0,1}->{0}, {2,3}->{1}, ...
    }

    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    q_proj_ = load_and_slice_tensor(ss_q.str(), SliceType::ROW, mpi_rank_, mpi_world_size_);
    k_proj_ = load_and_slice_tensor(ss_k.str(), SliceType::ROW, kv_rank, kv_world_size);
    v_proj_ = load_and_slice_tensor(ss_v.str(), SliceType::ROW, kv_rank, kv_world_size);
    o_proj_ = load_and_slice_tensor(ss_o.str(), SliceType::COLUMN, mpi_rank_, mpi_world_size_);
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str());
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str());
}

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);

    // Derive local head counts from actual sliced weight shapes.
    size_t local_num_q_heads = (size_t)q_proj_.size(0) / (size_t)HEAD_DIM;
    size_t local_num_kv_heads = (size_t)k_proj_.size(0) / (size_t)HEAD_DIM;
    if (local_num_q_heads == 0 || local_num_kv_heads == 0) {
        fprintf(stderr,
                "Error: invalid local heads (q=%zu, kv=%zu) on rank %d/%d\n",
                local_num_q_heads, local_num_kv_heads, mpi_rank_, mpi_world_size_);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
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
    
    // Batched attention: all batch*heads computed in parallel
    int batch_heads = batch * local_num_q_heads;
    launch_batched_attention(q, k_repeated, v_repeated, attn_output, scale, 
                             batch_heads, seq_len, HEAD_DIM, stream);
    
    Tensor attn_permuted({batch, seq_len, local_num_q_heads, HEAD_DIM});
    launch_permute_0213(attn_output, attn_permuted, stream);
    
    Tensor attn_flat = attn_permuted.view({batch * seq_len, local_num_q_heads * HEAD_DIM});
    Tensor output_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat, stream);
    
    // Wait for stream before allreduce (handled inside tensor_allreduce_sum)
    tensor_allreduce_sum(output_flat, mpi_rank_, mpi_world_size_, stream);
    
    output_flat.reshape({batch, seq_len, hidden_size});
    if (output.size() == 0) output = Tensor({batch, seq_len, hidden_size});
    CHECK_CUDA(cudaMemcpyAsync(output.data(), output_flat.data(), output.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

// ShortConv Implementation
ShortConv::ShortConv(int layer_idx) : layer_idx_(layer_idx) {
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);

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
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);

    if (mpi_rank_ == 0) std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
    
    g_model_loader = std::make_unique<ModelLoader>(model_file);
    
    load_embeddings();
    load_layers();
    load_output_layers();
    
    rotary_emb_ = std::make_unique<RotaryEmbedding>();
    
    if (mpi_rank_ == 0) std::cout << "Model loaded successfully!" << std::endl;
}

void LFM2Model::load_embeddings() {
    if (mpi_rank_ == 0) std::cout << "Loading embeddings..." << std::endl;
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
    if (mpi_rank_ == 0) std::cout << "  Embeddings shape: " << embed_tokens_.size(0) << " x " << embed_tokens_.size(1) << std::endl;
}

void LFM2Model::load_layers() {
    if (mpi_rank_ == 0) std::cout << "Loading " << NUM_HIDDEN_LAYERS << " decoder layers..." << std::endl;
    
    layers_.reserve(NUM_HIDDEN_LAYERS);
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        if (mpi_rank_ == 0) std::cout << "  Layer " << i << ": " << (is_attention ? "Attention" : "Conv") << std::endl;
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention));
    }
}

void LFM2Model::load_output_layers() {
    if (mpi_rank_ == 0) std::cout << "Loading output layers..." << std::endl;
    
    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight");
    
    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight");
    } else {
        lm_head_ = embed_tokens_;
        if (mpi_rank_ == 0) std::cout << "  Using tied weights for LM head" << std::endl;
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

    Tensor hidden_states({batch, seq_len, HIDDEN_SIZE});

    const int total_tokens = (int)(batch * seq_len);
    const int hidden = (int)HIDDEN_SIZE;
    embedding_lookup_kernel<<<total_tokens, 256, 0, stream>>>(embed_tokens_.data(), input_ids_device, hidden_states.data(), total_tokens, hidden);
    CHECK_CUDA(cudaGetLastError());

    Tensor cos({seq_len, HEAD_DIM});
    Tensor sin({seq_len, HEAD_DIM});
    rotary_emb_->forward(seq_len, cos, sin, stream);

    Tensor* attention_mask = nullptr;

    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        Tensor output({batch, seq_len, HIDDEN_SIZE});
        layers_[i]->forward(hidden_states, cos, sin, attention_mask, output, stream);
        hidden_states = std::move(output);
    }

    Tensor normed_output({batch, seq_len, HIDDEN_SIZE});
    norm_->forward(hidden_states, normed_output, stream);

    Tensor last_hidden_flat({batch, HIDDEN_SIZE});
    gather_last_token_kernel<<<(int)batch, 256, 0, stream>>>(normed_output.data(), last_hidden_flat.data(), (int)batch, (int)seq_len, (int)HIDDEN_SIZE);
    CHECK_CUDA(cudaGetLastError());

    if (logits.size() != batch * VOCAB_SIZE) {
        logits = Tensor({batch, VOCAB_SIZE});
    } else {
        logits.reshape({batch, VOCAB_SIZE});
    }
    tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, logits, stream);
}