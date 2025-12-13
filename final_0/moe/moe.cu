#include "moe.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>
#include <cmath>

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

// Global buffers
static float *x_gpu, *gate_gpu, *expert_bias_gpu, *output_gpu;
static float **expert_w1_gpu, **expert_w2_gpu, **expert_w3_gpu;
static float **expert_w1_gpu_ptrs, **expert_w2_gpu_ptrs, **expert_w3_gpu_ptrs;
static int g_num_experts = 0;

// Scratch buffers
static float *router_probs_gpu;     // Stores Sigmoid(Gate) [batch*seq, num_experts]
static float *topk_indices_gpu;     // [batch*seq, k]
static float *topk_weights_gpu;     // [batch*seq, k]
static float *expert_intermediate_gpu; // [batch*seq, expert_hidden]

// Config
static const float ROUTED_SCALING_FACTOR = 1.0f;
static const bool NORM_TOPK_PROB = true;
static const bool USE_EXPERT_BIAS = true;

// -------------------------------------------------------------------------
// Device Functions
// -------------------------------------------------------------------------

__device__ inline float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ inline float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

// -------------------------------------------------------------------------
// Kernels
// -------------------------------------------------------------------------

// 1. Compute Router Probabilities (Sigmoid Only)
// Note: Bias is NOT added here. It is used only for sorting in the next kernel.
__global__ void compute_router_probs_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    float* __restrict__ probs,
    int hidden_size,
    int num_experts
) {
    int token_idx = blockIdx.x;
    int expert_idx = threadIdx.x;

    if (expert_idx < num_experts) {
        float sum = 0.0f;
        int x_offset = token_idx * hidden_size;
        int gate_offset = expert_idx * hidden_size;

        for (int i = 0; i < hidden_size; ++i) {
            sum += x[x_offset + i] * gate[gate_offset + i];
        }

        probs[token_idx * num_experts + expert_idx] = sigmoid_dev(sum);
    }
}

// 2. Select Top-K Experts (With Bias) and Normalize
// Logic: Score = Prob + Bias. Sort by Score. Return Prob as Weight.
__global__ void topk_select_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ expert_bias,
    float* __restrict__ indices,
    float* __restrict__ weights,
    int num_experts,
    int top_k,
    bool norm_prob,
    bool use_bias,
    float scaling_factor
) {
    int token_idx = blockIdx.x;
    int probs_offset = token_idx * num_experts;
    int out_offset = token_idx * top_k;

    // Local buffers (Assuming num_experts <= 64 for this model)
    float local_probs[64];
    float local_scores[64];
    
    int valid_experts = (num_experts < 64) ? num_experts : 64;
    
    // Load probs and compute scores
    for(int i=0; i<valid_experts; ++i) {
        float p = probs[probs_offset + i];
        float b = use_bias ? expert_bias[i] : 0.0f;
        local_probs[i] = p;
        local_scores[i] = p + b; // Selection is based on this
    }

    float sum_weights = 0.0f;

    // Selection Sort (finding Top K)
    for (int k = 0; k < top_k; ++k) {
        float max_score = -1e20f;
        int max_idx = -1;

        for (int i = 0; i < valid_experts; ++i) {
            if (local_scores[i] > max_score) {
                max_score = local_scores[i];
                max_idx = i;
            }
        }

        // Save result
        indices[out_offset + k] = (float)max_idx;
        
        // IMPORTANT: The weight used for calculation is the PROB, not the SCORE.
        float weight = (max_idx != -1) ? local_probs[max_idx] : 0.0f;
        weights[out_offset + k] = weight;
        sum_weights += weight;

        // Mask out
        if (max_idx != -1) {
            local_scores[max_idx] = -1e20f;
        }
    }

    // Normalize and Scale
    if (norm_prob && sum_weights > 1e-6f) {
        float inv_sum = 1.0f / sum_weights;
        for (int k = 0; k < top_k; ++k) {
            weights[out_offset + k] *= inv_sum * scaling_factor;
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
             weights[out_offset + k] *= scaling_factor;
        }
    }
}

// 3. Expert MLP Kernel
__global__ void moe_expert_mlp_kernel(
    const float* __restrict__ x,
    const float* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    float** __restrict__ w1_ptrs,
    float** __restrict__ w2_ptrs,
    float** __restrict__ w3_ptrs,
    float* __restrict__ output,
    float* __restrict__ intermediate_buffer,
    int hidden_size,
    int expert_hidden_size,
    int top_k
) {
    int token_idx = blockIdx.x;
    int tid = threadIdx.x;
    
    const float* my_x = x + token_idx * hidden_size;
    float* my_output = output + token_idx * hidden_size;
    float* my_intermediate = intermediate_buffer + token_idx * expert_hidden_size;
    
    int indices_offset = token_idx * top_k;
    
    for (int k = 0; k < top_k; ++k) {
        int expert_idx = (int)topk_indices[indices_offset + k];
        float weight = topk_weights[indices_offset + k];
        
        const float* w1 = w1_ptrs[expert_idx];
        const float* w3 = w3_ptrs[expert_idx];
        const float* w2 = w2_ptrs[expert_idx];

        // Up-Projection: Gate * Up
        for (int i = tid; i < expert_hidden_size; i += blockDim.x) {
            float h1_val = 0.0f;
            float h3_val = 0.0f;
            
            int row_offset = i * hidden_size;
            // Optimized unroll hint could be added here
            for (int j = 0; j < hidden_size; ++j) {
                float val = my_x[j];
                h1_val += val * w1[row_offset + j];
                h3_val += val * w3[row_offset + j];
            }
            my_intermediate[i] = silu_dev(h1_val) * h3_val;
        }
        
        __syncthreads(); 

        // Down-Projection & Accumulate
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float sum = 0.0f;
            int row_offset = i * expert_hidden_size;
            
            for (int j = 0; j < expert_hidden_size; ++j) {
                sum += my_intermediate[j] * w2[row_offset + j];
            }
            my_output[i] += sum * weight;
        }
        __syncthreads(); 
    }
}

// -------------------------------------------------------------------------
// Host Functions
// -------------------------------------------------------------------------

void moe_initialize(int batch, int seq_len, int hidden_size, int num_experts, 
                   int num_experts_per_tok, int expert_hidden_size,
                   float *gate, float **expert_w1, float **expert_w2, float **expert_w3, float *expert_bias) {
    g_num_experts = num_experts;
    int num_tokens = batch * seq_len;

    CHECK_CUDA(cudaMalloc(&x_gpu, num_tokens * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_gpu, num_experts * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&expert_bias_gpu, num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, num_tokens * hidden_size * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&router_probs_gpu, num_tokens * num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&topk_indices_gpu, num_tokens * num_experts_per_tok * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&topk_weights_gpu, num_tokens * num_experts_per_tok * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&expert_intermediate_gpu, num_tokens * expert_hidden_size * sizeof(float)));

    expert_w1_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w2_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w3_gpu = (float**)malloc(num_experts * sizeof(float*));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMalloc(&expert_w1_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w2_gpu[i], hidden_size * expert_hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w3_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
    }
    
    CHECK_CUDA(cudaMalloc(&expert_w1_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w2_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w3_gpu_ptrs, num_experts * sizeof(float*)));
    
    CHECK_CUDA(cudaMemcpy(gate_gpu, gate, num_experts * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_bias_gpu, expert_bias, num_experts * sizeof(float), cudaMemcpyHostToDevice));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMemcpy(expert_w1_gpu[i], expert_w1[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w2_gpu[i], expert_w2[i], hidden_size * expert_hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w3_gpu[i], expert_w3[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    CHECK_CUDA(cudaMemcpy(expert_w1_gpu_ptrs, expert_w1_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w2_gpu_ptrs, expert_w2_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w3_gpu_ptrs, expert_w3_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
}

void moe(float *x, float *gate, float **expert_w1, float **expert_w2, float **expert_w3,
         float *expert_bias, float *output, int batch, int seq_len, int hidden_size, 
         int num_experts, int num_experts_per_tok, int expert_hidden_size) {
    
    int num_tokens = batch * seq_len;
    
    CHECK_CUDA(cudaMemcpy(x_gpu, x, num_tokens * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(output_gpu, 0, num_tokens * hidden_size * sizeof(float)));
    
    int block_size_gate = (num_experts > 1024) ? 1024 : num_experts; 
    compute_router_probs_kernel<<<num_tokens, block_size_gate>>>(
        x_gpu, gate_gpu, router_probs_gpu, 
        hidden_size, num_experts
    );

    topk_select_kernel<<<num_tokens, 1>>>(
        router_probs_gpu, expert_bias_gpu, topk_indices_gpu, topk_weights_gpu, 
        num_experts, num_experts_per_tok, NORM_TOPK_PROB, USE_EXPERT_BIAS, ROUTED_SCALING_FACTOR
    );

    int block_size_expert = (expert_hidden_size > 1024) ? 1024 : expert_hidden_size;
    moe_expert_mlp_kernel<<<num_tokens, block_size_expert>>>(
        x_gpu, topk_indices_gpu, topk_weights_gpu,
        expert_w1_gpu_ptrs, expert_w2_gpu_ptrs, expert_w3_gpu_ptrs,
        output_gpu, expert_intermediate_gpu,
        hidden_size, expert_hidden_size, num_experts_per_tok
    );
    
    CHECK_CUDA(cudaMemcpy(output, output_gpu, num_tokens * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void moe_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(gate_gpu));
    CHECK_CUDA(cudaFree(expert_bias_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    
    CHECK_CUDA(cudaFree(router_probs_gpu));
    CHECK_CUDA(cudaFree(topk_indices_gpu));
    CHECK_CUDA(cudaFree(topk_weights_gpu));
    CHECK_CUDA(cudaFree(expert_intermediate_gpu));

    for (int i = 0; i < g_num_experts; i++) {
        CHECK_CUDA(cudaFree(expert_w1_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w2_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w3_gpu[i]));
    }
    
    CHECK_CUDA(cudaFree(expert_w1_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w2_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w3_gpu_ptrs));
    
    free(expert_w1_gpu);
    free(expert_w2_gpu);
    free(expert_w3_gpu);
}