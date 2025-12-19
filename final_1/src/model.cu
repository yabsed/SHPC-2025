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

#include <cfloat>

extern MPI_Comm g_tp_comm;

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// P2P Communication Helpers
// ============================================================================

// 최대 TP 사이즈 (GPU 개수)
#define MAX_TP_SIZE 8

struct P2PState {
    bool initialized = false;
    float* peer_ptrs[MAX_TP_SIZE]; 
    int world_size = 0;
    int rank = 0;
    
    void init(int r, int ws, MPI_Comm comm) {
        if (initialized) return;
        rank = r;
        world_size = ws;
        if (world_size > MAX_TP_SIZE) {
            fprintf(stderr, "TP size %d > MAX_TP_SIZE %d\n", world_size, MAX_TP_SIZE);
            exit(1);
        }

        for (int i = 0; i < world_size; i++) {
            if (i != rank) {
                cudaError_t err = cudaDeviceEnablePeerAccess(i, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    // error
                }
            }
        }
        initialized = true;
    }
};

static P2PState g_p2p_state;

__global__ void p2p_allreduce_kernel(float* dest, float** src_ptrs, int count, int rank, int world_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float sum = 0.0f;
    for (int i = 0; i < world_size; i++) {
        float val = src_ptrs[i][idx];
        sum += val;
    }
    dest[idx] = sum;
}

// ============================================================================
// CUDA Kernels
// ============================================================================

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

// ----------------------------------------------------------------------------
// [Fused Attention] Pure CUDA kernel (no global SxS scores)
//
// Computes O = softmax(Q K^T * scale + causal_mask) V
//
// Layout:
//   Q: (B, Hq, S, D)
//   K: (B, Hkv, S, D)
//   V: (B, Hkv, S, D)
//   O: (B, Hq, S, D)
//
// GQA: maps query head h -> kv_h = h / (Hq/Hkv)
// Causal: col > row masked.
// Online softmax: keeps (m_i, l_i) per query row.
// ----------------------------------------------------------------------------

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// Tile sizes. Tuned for HEAD_DIM=64 in this model.
constexpr int FA_BR = 4;   // warps/CTA (rows per block)
constexpr int FA_BC = 64;  // columns per tile

__global__ void fused_attention_gqa_causal_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    float scale) {

    constexpr int D = (int)HEAD_DIM;
    static_assert(HEAD_DIM > 0, "HEAD_DIM must be > 0");
    static_assert(HEAD_DIM <= 128, "This fused attention kernel supports HEAD_DIM <= 128");

    const int b = (int)blockIdx.z;
    const int h = (int)blockIdx.y;
    const int row_block = (int)blockIdx.x;

    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5); // 0..FA_BR-1

    const int row = row_block * FA_BR + warp;

    const int group_size = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int kv_h = (group_size > 0) ? (h / group_size) : 0;

    const size_t q_base = ((size_t)b * (size_t)num_q_heads + (size_t)h) * (size_t)seq_len * (size_t)D;
    const size_t kv_base = ((size_t)b * (size_t)num_kv_heads + (size_t)kv_h) * (size_t)seq_len * (size_t)D;
    const size_t o_base = ((size_t)b * (size_t)num_q_heads + (size_t)h) * (size_t)seq_len * (size_t)D;

    __shared__ float s_q[FA_BR][D];
    __shared__ float s_k[FA_BC][D];
    __shared__ float s_v[FA_BC][D];
    __shared__ float s_scores[FA_BR][FA_BC];
    __shared__ float s_probs[FA_BR][FA_BC];
    __shared__ float s_l[FA_BR];
    __shared__ float s_pexp[FA_BR];

    // Load Q tile (one row per warp)
    if (warp < FA_BR && row < seq_len) {
        for (int d = lane; d < D; d += 32) {
            s_q[warp][d] = Q[q_base + (size_t)row * (size_t)D + (size_t)d];
        }
    }
    __syncthreads();

    // Per-row online softmax state
    float m_i = -INFINITY;
    float l_i = 0.0f;

    constexpr int CHUNKS = (D + 31) / 32;
    float o_acc[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; c++) o_acc[c] = 0.0f;

    // Ensure all warps iterate same number of tiles (for __syncthreads).
    const int max_row_in_block = min(row_block * FA_BR + (FA_BR - 1), seq_len - 1);
    const int max_tile = max_row_in_block / FA_BC;

    for (int tile = 0; tile <= max_tile; tile++) {
        const int col_start = tile * FA_BC;

        // Load K/V tile into shared memory cooperatively.
        for (int idx = (int)threadIdx.x; idx < FA_BC * D; idx += (int)blockDim.x) {
            const int k = idx / D;
            const int d = idx - k * D;
            const int col = col_start + k;

            float kval = 0.0f;
            float vval = 0.0f;
            if (col < seq_len) {
                kval = K[kv_base + (size_t)col * (size_t)D + (size_t)d];
                vval = V[kv_base + (size_t)col * (size_t)D + (size_t)d];
            }
            s_k[k][d] = kval;
            s_v[k][d] = vval;
        }
        __syncthreads();

        // Compute scores for this tile (one warp -> one row)
        if (warp < FA_BR && row < seq_len) {
            for (int k = 0; k < FA_BC; k++) {
                const int col = col_start + k;
                float score = -INFINITY;
                if (col < seq_len && col <= row) {
                    float dot = 0.0f;
                    for (int d = lane; d < D; d += 32) {
                        dot += s_q[warp][d] * s_k[k][d];
                    }
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) score = dot * scale;
                }
                if (lane == 0) {
                    s_scores[warp][k] = score;
                }
            }
        }
        __syncthreads();

        // Online softmax update + accumulate O
        if (warp < FA_BR && row < seq_len) {
            // Compute m_next, tile probs, and l_next on lane0
            float p_exp = 1.0f;
            if (lane == 0) {
                float tile_max = -INFINITY;
                #pragma unroll
                for (int k = 0; k < FA_BC; k++) tile_max = fmaxf(tile_max, s_scores[warp][k]);

                const float m_next = fmaxf(m_i, tile_max);
                p_exp = __expf(m_i - m_next);

                float tile_sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < FA_BC; k++) {
                    float p = __expf(s_scores[warp][k] - m_next);
                    // exp(-inf) becomes 0, which is correct for masked/out-of-range.
                    s_probs[warp][k] = p;
                    tile_sum += p;
                }

                const float l_next = l_i * p_exp + tile_sum;
                s_l[warp] = l_next;
                s_pexp[warp] = p_exp;
                m_i = m_next;
                l_i = l_next;
            }

            // Broadcast p_exp and l_i from shared.
            __syncwarp();
            p_exp = s_pexp[warp];
            const float l_cur = s_l[warp];
            (void)l_cur;

            // Update partial output accumulator for this warp/row.
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                const int d = lane + c * 32;
                float v_sum = 0.0f;
                if (d < D) {
                    #pragma unroll
                    for (int k = 0; k < FA_BC; k++) {
                        v_sum += s_probs[warp][k] * s_v[k][d];
                    }
                }
                o_acc[c] = o_acc[c] * p_exp + v_sum;
            }

        }
        __syncthreads();
    }

    // Store O = o_acc / l_i
    if (warp < FA_BR && row < seq_len) {
        const float inv_l = 1.0f / (s_l[warp] + 1e-9f);
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            const int d = lane + c * 32;
            if (d < D) {
                O[o_base + (size_t)row * (size_t)D + (size_t)d] = o_acc[c] * inv_l;
            }
        }
    }
}

static void launch_fused_attention_gqa_causal(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    int batch,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    float scale,
    cudaStream_t stream) {

    dim3 grid((seq_len + FA_BR - 1) / FA_BR, num_q_heads, batch);
    dim3 block(FA_BR * 32);
    fused_attention_gqa_causal_kernel<<<grid, block, 0, stream>>>(
        Q.data(), K.data(), V.data(), O.data(),
        num_q_heads, num_kv_heads, seq_len, scale);
}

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
// Helper Functions for Tensor Parallelism
// ============================================================================

enum class SliceType {
    NONE,
    ROW,
    COLUMN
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

// ----------------------------------------------------------------------------
// [REPLACED] tensor_allreduce_sum with Direct P2P Access
// ----------------------------------------------------------------------------
void tensor_allreduce_sum(Tensor& t, int rank, int world_size, cudaStream_t stream = 0) {
    if (world_size == 1) return;

    // NOTE:
    // The previous implementation attempted to all-reduce by exchanging raw device pointers
    // between MPI ranks and doing direct loads from peer pointers in a CUDA kernel.
    // That only works for multi-GPU within a *single process*. Under MPI (multi-process),
    // raw device pointers from other ranks are invalid in this rank's address space unless
    // CUDA IPC memory handles are used. That leads to cudaErrorIllegalAddress.
    //
    // For correctness and portability, do a host-staged MPI_Allreduce.
    // (If your MPI is CUDA-aware, a direct device-pointer MPI_Allreduce would be faster.
    //  This version prioritizes correctness.)
    (void)rank;

    const size_t count = t.size();
    if (count == 0) return;

    static thread_local float* h_buf = nullptr;
    static thread_local size_t h_cap = 0;

    if (h_cap < count) {
        if (h_buf) {
            CHECK_CUDA(cudaFreeHost(h_buf));
        }
        CHECK_CUDA(cudaMallocHost(&h_buf, count * sizeof(float)));
        h_cap = count;
    }

    // D2H
    CHECK_CUDA(cudaMemcpyAsync(h_buf, t.data(), count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // MPI allreduce on host buffer (chunked to avoid int overflow)
    size_t offset = 0;
    while (offset < count) {
        const size_t remaining = count - offset;
        const int chunk = (int)std::min(remaining, (size_t)INT_MAX);
        MPI_Allreduce(MPI_IN_PLACE, h_buf + offset, chunk, MPI_FLOAT, MPI_SUM, g_tp_comm);
        offset += (size_t)chunk;
    }

    // H2D
    CHECK_CUDA(cudaMemcpyAsync(t.data(), h_buf, count * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

// ============================================================================
// Class Implementations
// ============================================================================

// MLP Implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file)
    : MLP(w1_file, w2_file, w3_file, true) {}

MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file, bool tensor_parallel) {
    if (tensor_parallel) {
        MPI_Comm_rank(g_tp_comm, &mpi_rank_);
        MPI_Comm_size(g_tp_comm, &mpi_world_size_);
        w1_ = load_and_slice_tensor(w1_file, SliceType::ROW, mpi_rank_, mpi_world_size_);
        w3_ = load_and_slice_tensor(w3_file, SliceType::ROW, mpi_rank_, mpi_world_size_);
        w2_ = load_and_slice_tensor(w2_file, SliceType::COLUMN, mpi_rank_, mpi_world_size_);
    } else {
        mpi_rank_ = 0;
        mpi_world_size_ = 1;
        w1_ = load_and_slice_tensor(w1_file, SliceType::NONE, 0, 1);
        w3_ = load_and_slice_tensor(w3_file, SliceType::NONE, 0, 1);
        w2_ = load_and_slice_tensor(w2_file, SliceType::NONE, 0, 1);
    }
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
        num_tokens = x.size(0);
        hidden_size = x.size(1);
    }
    
    size_t intermediate_size_local = w1_.size(0); 
    
    // Create 2D view for calculation
    Tensor x_flat = (x.ndim() == 3) ? x.view({num_tokens, hidden_size}) : x;
    
    // [Thread Safety Fix]
    // Use static thread_local buffers instead of class members to prevent race conditions 
    // when multiple OpenMP threads call forward() on the same MLP object.
    static thread_local Tensor tls_gate_storage;
    static thread_local Tensor tls_gate_silu_storage;
    static thread_local Tensor tls_up_storage;
    static thread_local Tensor tls_hidden_storage;
    static thread_local Tensor tls_y_storage;

    // Resize buffers if needed (simple capacity check)
    auto ensure_size = [](Tensor& t, size_t rows, size_t cols) {
        if (t.size() == 0 || t.size(0) < rows || t.size(1) != cols) {
            t = Tensor({rows, cols});
        }
    };

    ensure_size(tls_gate_storage, num_tokens, intermediate_size_local);
    ensure_size(tls_gate_silu_storage, num_tokens, intermediate_size_local);
    ensure_size(tls_up_storage, num_tokens, intermediate_size_local);
    ensure_size(tls_hidden_storage, num_tokens, intermediate_size_local);
    ensure_size(tls_y_storage, num_tokens, hidden_size);

    // 1. Column Parallel Part (W1, W3)
    Tensor gate({num_tokens, intermediate_size_local}, tls_gate_storage.data(), false);
    tensor_ops::matmul_transposed(x_flat, w1_, gate, stream);
    
    Tensor gate_silu({num_tokens, intermediate_size_local}, tls_gate_silu_storage.data(), false);
    tensor_ops::silu(gate, gate_silu, stream);
    
    Tensor up({num_tokens, intermediate_size_local}, tls_up_storage.data(), false);
    tensor_ops::matmul_transposed(x_flat, w3_, up, stream);
    
    Tensor hidden({num_tokens, intermediate_size_local}, tls_hidden_storage.data(), false);
    tensor_ops::mul(gate_silu, up, hidden, stream);
    
    // 2. Row Parallel Part (W2)
    Tensor y_flat({num_tokens, hidden_size}, tls_y_storage.data(), false);
    tensor_ops::matmul_transposed(hidden, w2_, y_flat, stream);
    
    // 3. All Reduce
    if (do_allreduce) {
        tensor_allreduce_sum(y_flat, mpi_rank_, mpi_world_size_, stream);
    }
    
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

// ============================================================================
// Expert Parallelism (EP) workspace + kernels
//
// EP is implemented within g_tp_comm (intra-node communicator in main.cpp).
// This preserves the existing data-parallel-across-nodes execution model.
// ============================================================================

struct MoeEPWorkspace {
    std::vector<int> send_counts, send_displs;
    std::vector<int> recv_counts, recv_displs;

    // Device-side rank metadata
    int* d_send_counts = nullptr;    // [world]
    int* d_send_displs = nullptr;    // [world]
    int* d_send_write_pos = nullptr; // [world]

    // Device-side packed send order metadata
    int* d_send_token = nullptr;     // [cap_assign]
    int* d_send_expert = nullptr;    // [cap_assign] (local expert id on destination)
    float* d_send_weight = nullptr;  // [cap_assign]

    // Device-side comm buffers
    float* d_send_x = nullptr;       // [cap_assign * hidden]
    float* d_recv_x = nullptr;       // [cap_assign * hidden]
    float* d_recv_out = nullptr;     // [cap_assign * hidden]
    float* d_combine_x = nullptr;    // [cap_assign * hidden]
    int* d_recv_expert = nullptr;    // [cap_assign]

    // Host pinned staging buffers (portable MPI)
    float* h_send_f = nullptr;
    float* h_recv_f = nullptr;
    int* h_send_i = nullptr;
    int* h_recv_i = nullptr;

    size_t cap_assign = 0;
    size_t cap_floats = 0;
    size_t h_cap_assign = 0;
    size_t h_cap_floats = 0;

    ~MoeEPWorkspace() {
        if (d_send_counts) cudaFree(d_send_counts);
        if (d_send_displs) cudaFree(d_send_displs);
        if (d_send_write_pos) cudaFree(d_send_write_pos);
        if (d_send_token) cudaFree(d_send_token);
        if (d_send_expert) cudaFree(d_send_expert);
        if (d_send_weight) cudaFree(d_send_weight);
        if (d_send_x) cudaFree(d_send_x);
        if (d_recv_x) cudaFree(d_recv_x);
        if (d_recv_out) cudaFree(d_recv_out);
        if (d_combine_x) cudaFree(d_combine_x);
        if (d_recv_expert) cudaFree(d_recv_expert);
        if (h_send_f) cudaFreeHost(h_send_f);
        if (h_recv_f) cudaFreeHost(h_recv_f);
        if (h_send_i) cudaFreeHost(h_send_i);
        if (h_recv_i) cudaFreeHost(h_recv_i);
    }

    void ensure_capacity(size_t needed_assign, size_t hidden, int world_size) {
        const size_t needed_floats = needed_assign * hidden;

        if (cap_assign < needed_assign) {
            if (d_send_token) cudaFree(d_send_token);
            if (d_send_expert) cudaFree(d_send_expert);
            if (d_send_weight) cudaFree(d_send_weight);
            if (d_recv_expert) cudaFree(d_recv_expert);

            CHECK_CUDA(cudaMalloc(&d_send_token, needed_assign * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_send_expert, needed_assign * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_send_weight, needed_assign * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_recv_expert, needed_assign * sizeof(int)));
            cap_assign = needed_assign;
        }

        if (cap_floats < needed_floats) {
            if (d_send_x) cudaFree(d_send_x);
            if (d_recv_x) cudaFree(d_recv_x);
            if (d_recv_out) cudaFree(d_recv_out);
            if (d_combine_x) cudaFree(d_combine_x);

            CHECK_CUDA(cudaMalloc(&d_send_x, needed_floats * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_recv_x, needed_floats * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_recv_out, needed_floats * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_combine_x, needed_floats * sizeof(float)));
            cap_floats = needed_floats;
        }

        if (!d_send_counts) {
            CHECK_CUDA(cudaMalloc(&d_send_counts, (size_t)world_size * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_send_displs, (size_t)world_size * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_send_write_pos, (size_t)world_size * sizeof(int)));
        }

        if (h_cap_floats < cap_floats) {
            if (h_send_f) cudaFreeHost(h_send_f);
            if (h_recv_f) cudaFreeHost(h_recv_f);
            CHECK_CUDA(cudaMallocHost(&h_send_f, cap_floats * sizeof(float)));
            CHECK_CUDA(cudaMallocHost(&h_recv_f, cap_floats * sizeof(float)));
            h_cap_floats = cap_floats;
        }
        if (h_cap_assign < cap_assign) {
            if (h_send_i) cudaFreeHost(h_send_i);
            if (h_recv_i) cudaFreeHost(h_recv_i);
            CHECK_CUDA(cudaMallocHost(&h_send_i, cap_assign * sizeof(int)));
            CHECK_CUDA(cudaMallocHost(&h_recv_i, cap_assign * sizeof(int)));
            h_cap_assign = cap_assign;
        }

        send_counts.assign(world_size, 0);
        send_displs.assign(world_size, 0);
        recv_counts.assign(world_size, 0);
        recv_displs.assign(world_size, 0);
    }
};

static MoeEPWorkspace& get_ep_workspace() {
    static thread_local MoeEPWorkspace ws;
    return ws;
}

__global__ void compute_send_counts_kernel(const int* topk_indices, int* send_counts,
                                          int n, int experts_per_rank) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int expert = topk_indices[idx];
    int dest = expert / experts_per_rank;
    atomicAdd(&send_counts[dest], 1);
}

__global__ void pack_dispatch_kernel(const float* __restrict__ x, int hidden,
                                     const int* __restrict__ topk_indices,
                                     const float* __restrict__ topk_weights,
                                     int total_assignments, int k,
                                     int experts_per_rank,
                                     const int* __restrict__ send_displs,
                                     int* __restrict__ send_write_pos,
                                     float* __restrict__ send_x,
                                     int* __restrict__ send_expert,
                                     int* __restrict__ send_token,
                                     float* __restrict__ send_weight) {
    int a = (int)blockIdx.x;
    if (a >= total_assignments) return;

    __shared__ int sh_pos;
    __shared__ int sh_token;

    if (threadIdx.x == 0) {
        int token = a / k;
        int expert = topk_indices[a];
        int dest = expert / experts_per_rank;
        int local_expert = expert - dest * experts_per_rank;
        (void)send_displs; // displs baked into initial write_pos

        int pos = atomicAdd(&send_write_pos[dest], 1);
        sh_pos = pos;
        sh_token = token;
        send_token[pos] = token;
        send_expert[pos] = local_expert;
        send_weight[pos] = topk_weights[a];
    }
    __syncthreads();

    int pos = sh_pos;
    int token = sh_token;

    const float* src = x + (size_t)token * (size_t)hidden;
    float* dst = send_x + (size_t)pos * (size_t)hidden;

    for (int i = threadIdx.x * 4; i < (hidden / 4) * 4; i += blockDim.x * 4) {
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
    }
    for (int i = (hidden / 4) * 4 + threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void scatter_ep_index_kernel(const int* __restrict__ expert_ids,
                                        int* __restrict__ map_indices,
                                        int* __restrict__ expert_write_pos,
                                        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int e = expert_ids[idx];
    int pos = atomicAdd(&expert_write_pos[e], 1);
    map_indices[pos] = idx;
}

__global__ void unsort_ep_output_kernel(const float* __restrict__ sorted_output,
                                       float* __restrict__ out,
                                       const int* __restrict__ map_indices,
                                       int num_assignments, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_assignments * hidden;
    if (idx >= total) return;
    int row = idx / hidden;
    int col = idx - row * hidden;
    int orig = map_indices[row];
    out[(size_t)orig * (size_t)hidden + (size_t)col] =
        sorted_output[(size_t)row * (size_t)hidden + (size_t)col];
}

__global__ void scatter_ep_combine_kernel(const float* __restrict__ combine_x,
                                         float* __restrict__ y,
                                         const int* __restrict__ send_token,
                                         const float* __restrict__ send_weight,
                                         int num_assignments, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_assignments * hidden;
    if (idx >= total) return;
    int row = idx / hidden;
    int col = idx - row * hidden;
    int token = send_token[row];
    float w = send_weight[row];
    atomicAdd(&y[(size_t)token * (size_t)hidden + (size_t)col],
              combine_x[(size_t)row * (size_t)hidden + (size_t)col] * w);
}

SparseMoeBlock::SparseMoeBlock(int layer_idx) {
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);

    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str());
    
    if (NUM_EXPERTS % (size_t)mpi_world_size_ != 0) {
        if (mpi_rank_ == 0) {
            fprintf(stderr, "Error: NUM_EXPERTS=%zu must be divisible by tp_size=%d for EP partitioning\n",
                    NUM_EXPERTS, mpi_world_size_);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int experts_per_rank = (int)NUM_EXPERTS / mpi_world_size_;
    const int start_expert = mpi_rank_ * experts_per_rank;

    experts_.reserve((size_t)experts_per_rank);
    for (int i = 0; i < experts_per_rank; i++) {
        const int global_idx = start_expert + i;
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << global_idx << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << global_idx << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << global_idx << ".w3.weight";
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str(), false);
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

    // ---------------------------------------------------------------------
    // Single-rank fast path (existing implementation)
    // ---------------------------------------------------------------------
    if (mpi_world_size_ == 1) {
        int total_assignments = (int)(num_tokens * NUM_EXPERTS_PER_TOK);

        CHECK_CUDA(cudaMemsetAsync(ws.d_expert_counts, 0, NUM_EXPERTS * sizeof(int), stream));

        int threads = 256;
        int blocks = (total_assignments + threads - 1) / threads;
        compute_expert_counts_kernel<<<blocks, threads, 0, stream>>>(ws.d_topk_indices, ws.d_expert_counts, total_assignments);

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

        CHECK_CUDA(cudaMemcpyAsync(ws.d_expert_write_pos, ws.d_expert_offsets, NUM_EXPERTS * sizeof(int),
                                   cudaMemcpyDeviceToDevice, stream));

        CHECK_CUDA(cudaEventRecord(ws.meta_ready_event, stream));
        CHECK_CUDA(cudaStreamWaitEvent(ws.meta_stream, ws.meta_ready_event, 0));
        CHECK_CUDA(cudaMemcpyAsync(ws.h_expert_counts, ws.d_expert_counts, NUM_EXPERTS * sizeof(int),
                                   cudaMemcpyDeviceToHost, ws.meta_stream));
        CHECK_CUDA(cudaMemcpyAsync(ws.h_expert_offsets, ws.d_expert_offsets, NUM_EXPERTS * sizeof(int),
                                   cudaMemcpyDeviceToHost, ws.meta_stream));

        if (ws.map_capacity < (size_t)total_assignments) {
            if (ws.d_map_indices) CHECK_CUDA(cudaFree(ws.d_map_indices));
            if (ws.d_weights) CHECK_CUDA(cudaFree(ws.d_weights));
            CHECK_CUDA(cudaMalloc(&ws.d_map_indices, total_assignments * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&ws.d_weights, total_assignments * sizeof(float)));
            ws.map_capacity = (size_t)total_assignments;
        }

        scatter_moe_index_kernel<<<blocks, threads, 0, stream>>>(ws.d_topk_indices, ws.d_topk_weights,
                                                                 ws.d_map_indices, ws.d_weights,
                                                                 ws.d_expert_write_pos, total_assignments, (int)NUM_EXPERTS_PER_TOK);

        size_t needed_elems = (size_t)total_assignments * hidden_size;
        if (ws.sorted_capacity < needed_elems) {
            if (ws.d_sorted_input) CHECK_CUDA(cudaFree(ws.d_sorted_input));
            if (ws.d_sorted_output) CHECK_CUDA(cudaFree(ws.d_sorted_output));
            CHECK_CUDA(cudaMalloc(&ws.d_sorted_input, needed_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&ws.d_sorted_output, needed_elems * sizeof(float)));
            ws.sorted_capacity = needed_elems;
        }

        blocks = (int)((total_assignments * hidden_size + threads - 1) / threads);
        gather_moe_input_kernel<<<blocks, threads, 0, stream>>>(x_flat.data(), ws.d_sorted_input, ws.d_map_indices,
                                                                total_assignments, (int)hidden_size);

        ws.init_expert_streams((int)std::min<size_t>(8, experts_.size()));
        CHECK_CUDA(cudaEventRecord(ws.gather_done_event, stream));
        for (size_t s = 0; s < ws.expert_streams.size(); s++) {
            CHECK_CUDA(cudaStreamWaitEvent(ws.expert_streams[s], ws.gather_done_event, 0));
        }

        CHECK_CUDA(cudaStreamSynchronize(ws.meta_stream));

        std::vector<int> expert_offsets(NUM_EXPERTS);
        std::vector<int> expert_counts(NUM_EXPERTS);
        for (int i = 0; i < (int)NUM_EXPERTS; i++) {
            expert_counts[i] = ws.h_expert_counts[i];
            expert_offsets[i] = ws.h_expert_offsets[i];
        }

        for (size_t e = 0; e < experts_.size(); e++) {
            int count = expert_counts[(int)e];
            if (count == 0) continue;
            int offset = expert_offsets[(int)e];
            cudaStream_t estream = ws.expert_streams[(int)(e % ws.expert_streams.size())];

            Tensor expert_in_view({(size_t)count, hidden_size},
                                  ws.d_sorted_input + (size_t)offset * hidden_size, false);
            Tensor expert_out_view({(size_t)count, hidden_size},
                                   ws.d_sorted_output + (size_t)offset * hidden_size, false);
            experts_[e].forward(expert_in_view, expert_out_view, estream, true);
        }

        for (size_t s = 0; s < ws.expert_streams.size(); s++) {
            CHECK_CUDA(cudaEventRecord(ws.expert_done_events[s], ws.expert_streams[s]));
            CHECK_CUDA(cudaStreamWaitEvent(stream, ws.expert_done_events[s], 0));
        }

        y = Tensor({batch, seq_len, hidden_size});
        y.zero();
        scatter_moe_output_kernel<<<blocks, threads, 0, stream>>>(ws.d_sorted_output, y.data(),
                                                                  ws.d_map_indices, ws.d_weights,
                                                                  total_assignments, (int)hidden_size);

        Tensor y_flat = y.view({num_tokens, hidden_size});
        tensor_allreduce_sum(y_flat, mpi_rank_, mpi_world_size_, stream);
        return;
    }

    // ---------------------------------------------------------------------
    // Multi-rank EP path: MPI_Alltoallv dispatch/return
    // ---------------------------------------------------------------------

    const int total_assignments = (int)(num_tokens * NUM_EXPERTS_PER_TOK);
    const int experts_per_rank = (int)NUM_EXPERTS / mpi_world_size_;

    MoeEPWorkspace& ep = get_ep_workspace();
    // IMPORTANT: total_recv can exceed local total_assignments under routing skew.
    // We size buffers after we learn total_send/total_recv.
    ep.ensure_capacity(1, hidden_size, mpi_world_size_);

    CHECK_CUDA(cudaMemsetAsync(ep.d_send_counts, 0, (size_t)mpi_world_size_ * sizeof(int), stream));
    {
        int threads = 256;
        int blocks = (total_assignments + threads - 1) / threads;
        compute_send_counts_kernel<<<blocks, threads, 0, stream>>>(ws.d_topk_indices, ep.d_send_counts,
                                                                   total_assignments, experts_per_rank);
    }

    CHECK_CUDA(cudaMemcpyAsync(ep.send_counts.data(), ep.d_send_counts,
                               (size_t)mpi_world_size_ * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    MPI_Alltoall(ep.send_counts.data(), 1, MPI_INT,
                 ep.recv_counts.data(), 1, MPI_INT, g_tp_comm);

    int total_send = 0;
    int total_recv = 0;
    for (int r = 0; r < mpi_world_size_; r++) {
        ep.send_displs[r] = total_send;
        ep.recv_displs[r] = total_recv;
        total_send += ep.send_counts[r];
        total_recv += ep.recv_counts[r];
    }

    {
        const size_t needed_assign = (size_t)std::max(total_send, total_recv);
        if (ep.cap_assign < needed_assign || ep.cap_floats < needed_assign * hidden_size) {
            const std::vector<int> saved_send_counts = ep.send_counts;
            const std::vector<int> saved_send_displs = ep.send_displs;
            const std::vector<int> saved_recv_counts = ep.recv_counts;
            const std::vector<int> saved_recv_displs = ep.recv_displs;

            ep.ensure_capacity(needed_assign, hidden_size, mpi_world_size_);

            ep.send_counts = saved_send_counts;
            ep.send_displs = saved_send_displs;
            ep.recv_counts = saved_recv_counts;
            ep.recv_displs = saved_recv_displs;
        }
    }

    CHECK_CUDA(cudaMemcpyAsync(ep.d_send_displs, ep.send_displs.data(),
                               (size_t)mpi_world_size_ * sizeof(int), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(ep.d_send_write_pos, ep.send_displs.data(),
                               (size_t)mpi_world_size_ * sizeof(int), cudaMemcpyHostToDevice, stream));

    {
        const int pack_threads = 256;
        pack_dispatch_kernel<<<total_assignments, pack_threads, 0, stream>>>(
            x_flat.data(), (int)hidden_size,
            ws.d_topk_indices, ws.d_topk_weights,
            total_assignments, (int)NUM_EXPERTS_PER_TOK,
            experts_per_rank,
            ep.d_send_displs, ep.d_send_write_pos,
            ep.d_send_x,
            ep.d_send_expert,
            ep.d_send_token,
            ep.d_send_weight);
    }

    if (total_send > 0) {
        CHECK_CUDA(cudaMemcpyAsync(ep.h_send_f, ep.d_send_x,
                                   (size_t)total_send * hidden_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(ep.h_send_i, ep.d_send_expert,
                                   (size_t)total_send * sizeof(int), cudaMemcpyDeviceToHost, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<int> send_counts_f(mpi_world_size_), send_displs_f(mpi_world_size_);
    std::vector<int> recv_counts_f(mpi_world_size_), recv_displs_f(mpi_world_size_);
    for (int r = 0; r < mpi_world_size_; r++) {
        send_counts_f[r] = ep.send_counts[r] * (int)hidden_size;
        send_displs_f[r] = ep.send_displs[r] * (int)hidden_size;
        recv_counts_f[r] = ep.recv_counts[r] * (int)hidden_size;
        recv_displs_f[r] = ep.recv_displs[r] * (int)hidden_size;
    }

    MPI_Alltoallv(ep.h_send_f, send_counts_f.data(), send_displs_f.data(), MPI_FLOAT,
                  ep.h_recv_f, recv_counts_f.data(), recv_displs_f.data(), MPI_FLOAT,
                  g_tp_comm);
    MPI_Alltoallv(ep.h_send_i, ep.send_counts.data(), ep.send_displs.data(), MPI_INT,
                  ep.h_recv_i, ep.recv_counts.data(), ep.recv_displs.data(), MPI_INT,
                  g_tp_comm);

    if (total_recv > 0) {
        CHECK_CUDA(cudaMemcpyAsync(ep.d_recv_x, ep.h_recv_f,
                                   (size_t)total_recv * hidden_size * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(ep.d_recv_expert, ep.h_recv_i,
                                   (size_t)total_recv * sizeof(int), cudaMemcpyHostToDevice, stream));
    }

    // Local expert compute on received assignments
    if (total_recv > 0) {
        CHECK_CUDA(cudaMemsetAsync(ws.d_expert_counts, 0, NUM_EXPERTS * sizeof(int), stream));

        int threads = 256;
        int blocks = (total_recv + threads - 1) / threads;
        compute_expert_counts_kernel<<<blocks, threads, 0, stream>>>(ep.d_recv_expert, ws.d_expert_counts, total_recv);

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

        CHECK_CUDA(cudaMemcpyAsync(ws.d_expert_write_pos, ws.d_expert_offsets, NUM_EXPERTS * sizeof(int),
                                   cudaMemcpyDeviceToDevice, stream));

        CHECK_CUDA(cudaEventRecord(ws.meta_ready_event, stream));
        CHECK_CUDA(cudaStreamWaitEvent(ws.meta_stream, ws.meta_ready_event, 0));
        CHECK_CUDA(cudaMemcpyAsync(ws.h_expert_counts, ws.d_expert_counts, NUM_EXPERTS * sizeof(int),
                                   cudaMemcpyDeviceToHost, ws.meta_stream));
        CHECK_CUDA(cudaMemcpyAsync(ws.h_expert_offsets, ws.d_expert_offsets, NUM_EXPERTS * sizeof(int),
                                   cudaMemcpyDeviceToHost, ws.meta_stream));

        if (ws.map_capacity < (size_t)total_recv) {
            if (ws.d_map_indices) CHECK_CUDA(cudaFree(ws.d_map_indices));
            CHECK_CUDA(cudaMalloc(&ws.d_map_indices, (size_t)total_recv * sizeof(int)));
            ws.map_capacity = (size_t)total_recv;
        }
        scatter_ep_index_kernel<<<blocks, threads, 0, stream>>>(ep.d_recv_expert, ws.d_map_indices,
                                                                ws.d_expert_write_pos, total_recv);

        size_t needed_elems = (size_t)total_recv * hidden_size;
        if (ws.sorted_capacity < needed_elems) {
            if (ws.d_sorted_input) CHECK_CUDA(cudaFree(ws.d_sorted_input));
            if (ws.d_sorted_output) CHECK_CUDA(cudaFree(ws.d_sorted_output));
            CHECK_CUDA(cudaMalloc(&ws.d_sorted_input, needed_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&ws.d_sorted_output, needed_elems * sizeof(float)));
            ws.sorted_capacity = needed_elems;
        }

        blocks = (int)(((size_t)total_recv * hidden_size + threads - 1) / threads);
        gather_moe_input_kernel<<<blocks, threads, 0, stream>>>(ep.d_recv_x, ws.d_sorted_input, ws.d_map_indices,
                                                                total_recv, (int)hidden_size);

        CHECK_CUDA(cudaStreamSynchronize(ws.meta_stream));

        for (int e = 0; e < experts_per_rank; e++) {
            int count = ws.h_expert_counts[e];
            if (count == 0) continue;
            int offset = ws.h_expert_offsets[e];

            Tensor expert_in_view({(size_t)count, hidden_size},
                                  ws.d_sorted_input + (size_t)offset * hidden_size, false);
            Tensor expert_out_view({(size_t)count, hidden_size},
                                   ws.d_sorted_output + (size_t)offset * hidden_size, false);
            experts_[(size_t)e].forward(expert_in_view, expert_out_view, stream, false);
        }

        blocks = (int)(((size_t)total_recv * hidden_size + threads - 1) / threads);
        unsort_ep_output_kernel<<<blocks, threads, 0, stream>>>(ws.d_sorted_output, ep.d_recv_out,
                                                                ws.d_map_indices, total_recv, (int)hidden_size);
    }

    // Return results
    if (total_recv > 0) {
        CHECK_CUDA(cudaMemcpyAsync(ep.h_send_f, ep.d_recv_out,
                                   (size_t)total_recv * hidden_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    MPI_Alltoallv(ep.h_send_f, recv_counts_f.data(), recv_displs_f.data(), MPI_FLOAT,
                  ep.h_recv_f, send_counts_f.data(), send_displs_f.data(), MPI_FLOAT,
                  g_tp_comm);

    if (total_send > 0) {
        CHECK_CUDA(cudaMemcpyAsync(ep.d_combine_x, ep.h_recv_f,
                                   (size_t)total_send * hidden_size * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    y = Tensor({batch, seq_len, hidden_size});
    y.zero();
    if (total_send > 0) {
        Tensor y_flat = y.view({num_tokens, hidden_size});
        int threads = 256;
        int blocks = (int)(((size_t)total_send * hidden_size + threads - 1) / threads);
        scatter_ep_combine_kernel<<<blocks, threads, 0, stream>>>(ep.d_combine_x, y_flat.data(),
                                                                  ep.d_send_token, ep.d_send_weight,
                                                                  total_send, (int)hidden_size);
    }
}

// Attention Implementation
Attention::Attention(int layer_idx) : layer_idx_(layer_idx) {
    MPI_Comm_rank(g_tp_comm, &mpi_rank_);
    MPI_Comm_size(g_tp_comm, &mpi_world_size_);

    int kv_world_size = mpi_world_size_;
    int kv_rank = mpi_rank_;
    if (mpi_world_size_ > (int)NUM_KEY_VALUE_HEADS) {
        if (mpi_world_size_ % (int)NUM_KEY_VALUE_HEADS != 0) {
            if (mpi_rank_ == 0) {
                fprintf(stderr, "Error: tp_size=%d must be divisible by NUM_KEY_VALUE_HEADS=%zu\n",
                        mpi_world_size_, NUM_KEY_VALUE_HEADS);
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        const int kv_rep = mpi_world_size_ / (int)NUM_KEY_VALUE_HEADS;
        kv_world_size = (int)NUM_KEY_VALUE_HEADS;
        kv_rank = mpi_rank_ / kv_rep;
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
    
    float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    Tensor attn_output({batch, local_num_q_heads, seq_len, HEAD_DIM});

    // Fused attention: avoids materializing (SxS) scores in VRAM.
    // GQA: maps Q head -> KV head inside the kernel (no repeat_kv).
    (void)attention_mask; // attention_mask not used (causal masking is enforced in-kernel)
    launch_fused_attention_gqa_causal(
        q, k, v, attn_output,
        (int)batch, (int)local_num_q_heads, (int)local_num_kv_heads, (int)seq_len,
        scale, stream);
    
    Tensor attn_permuted({batch, seq_len, local_num_q_heads, HEAD_DIM});
    launch_permute_0213(attn_output, attn_permuted, stream);
    
    Tensor attn_flat = attn_permuted.view({batch * seq_len, local_num_q_heads * HEAD_DIM});
    Tensor output_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat, stream);
    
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