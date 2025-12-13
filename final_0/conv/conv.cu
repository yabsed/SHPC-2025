#include "conv.h"
#include "util.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_CUDA(call) do { \
    cudaError_t status_ = call; \
    if (status_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static float *x_gpu, *conv_weight_gpu, *in_proj_weight_gpu, *out_proj_weight_gpu, *output_gpu;
static float *proj_in_gpu;     
static float *conv_out_gpu;    

// -------------------------------------------------------------------------
// Warp Reduction Helper
// -------------------------------------------------------------------------
__device__ inline float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// -------------------------------------------------------------------------
// Final Weapon MatMul: 1 Warp computes 8 Output Elements
// -------------------------------------------------------------------------
// A: Input Vector [1, K] (Broadcasted across M tokens in grid y)
// B: Weight Matrix [N, K]
// C: Output [1, N]
//
// Optimization:
// 1. Load float4 from A ONCE.
// 2. Compute dot product against 8 different rows of B.
// 3. Drastically reduces Global Memory traffic for A.
//
// Grid X: N / (8 outputs * 4 warps) = N / 32
// Block: (32 threads, 4 warps)
__global__ void matmul_1x8_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    int m = blockIdx.y; // Token index
    
    // blockIdx.x handles chunks of 32 outputs (4 warps * 8 items)
    // threadIdx.y is warp ID (0..3)
    // Each warp handles 8 items.
    int n_base = (blockIdx.x * 4 + threadIdx.y) * 8; 
    
    int lane = threadIdx.x; // 0..31

    if (m < M && n_base < N) {
        // Registers for 8 accumulators
        float sum0 = 0.0f; float sum1 = 0.0f; float sum2 = 0.0f; float sum3 = 0.0f;
        float sum4 = 0.0f; float sum5 = 0.0f; float sum6 = 0.0f; float sum7 = 0.0f;
        
        // Pointers
        const float4* A_ptr = (const float4*)(A + m * K);
        
        // Pre-calculate B pointers to avoid multiply in loop
        const float4* B_ptr0 = (const float4*)(B + (n_base + 0) * K);
        const float4* B_ptr1 = (const float4*)(B + (n_base + 1) * K);
        const float4* B_ptr2 = (const float4*)(B + (n_base + 2) * K);
        const float4* B_ptr3 = (const float4*)(B + (n_base + 3) * K);
        const float4* B_ptr4 = (const float4*)(B + (n_base + 4) * K);
        const float4* B_ptr5 = (const float4*)(B + (n_base + 5) * K);
        const float4* B_ptr6 = (const float4*)(B + (n_base + 6) * K);
        const float4* B_ptr7 = (const float4*)(B + (n_base + 7) * K);
        
        int limit = K / 4;
        
        // Aggressive Unrolling
        #pragma unroll 4
        for (int k = lane; k < limit; k += 32) {
            // Load A once (Cached in Register)
            float4 a = A_ptr[k];
            
            // Compute 8 independent FMAs
            // Pipeline: Load B -> FMA -> Load B -> FMA ...
            // Compiler schedulers love this independence
            
            float4 b;
            
            b = B_ptr0[k]; sum0 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr1[k]; sum1 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr2[k]; sum2 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr3[k]; sum3 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr4[k]; sum4 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr5[k]; sum5 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr6[k]; sum6 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            b = B_ptr7[k]; sum7 += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        
        // Reduction
        sum0 = warpReduceSum(sum0);
        sum1 = warpReduceSum(sum1);
        sum2 = warpReduceSum(sum2);
        sum3 = warpReduceSum(sum3);
        sum4 = warpReduceSum(sum4);
        sum5 = warpReduceSum(sum5);
        sum6 = warpReduceSum(sum6);
        sum7 = warpReduceSum(sum7);
        
        // Leader writes 8 results
        if (lane == 0) {
            int out_idx = m * N + n_base;
            // Assuming N is multiple of 8 (6144 and 2048 are), so no boundary check needed for inner Ns
            C[out_idx + 0] = sum0;
            C[out_idx + 1] = sum1;
            C[out_idx + 2] = sum2;
            C[out_idx + 3] = sum3;
            C[out_idx + 4] = sum4;
            C[out_idx + 5] = sum5;
            C[out_idx + 6] = sum6;
            C[out_idx + 7] = sum7;
        }
    }
}

// -------------------------------------------------------------------------
// Fused Conv + Gate Kernel (Minor Cleanup)
// -------------------------------------------------------------------------
__global__ void fused_conv_gate_kernel(const float* __restrict__ proj_in, 
                                       const float* __restrict__ conv_weight, 
                                       float* __restrict__ gated_out, 
                                       int batch, int seq_len, int hidden, int kernel_size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch * seq_len * hidden;

    if (idx < total_elements) {
        int h = idx % hidden;
        int s = (idx / hidden) % seq_len;
        int b = idx / (hidden * seq_len);
        
        int token_base = (b * seq_len + s) * 3 * hidden;
        
        float conv_sum = 0.0f;
        
        // Manual unroll for K=3, optimizing index calculations
        // Center (k=2)
        {
            float b_val = proj_in[token_base + h];
            float g_val = proj_in[token_base + 2 * hidden + h];
            conv_sum += (b_val * g_val) * conv_weight[h * 3 + 2];
        }

        // Left 1 (k=1)
        if (s >= 1) {
            int neighbor_base = token_base - (3 * hidden); // Previous token
            float b_val = proj_in[neighbor_base + h];
            float g_val = proj_in[neighbor_base + 2 * hidden + h];
            conv_sum += (b_val * g_val) * conv_weight[h * 3 + 1];
        }
        
        // Left 2 (k=0)
        if (s >= 2) {
            int neighbor_base = token_base - (6 * hidden); // 2 tokens back
            float b_val = proj_in[neighbor_base + h];
            float g_val = proj_in[neighbor_base + 2 * hidden + h];
            conv_sum += (b_val * g_val) * conv_weight[h * 3 + 0];
        }
        
        float c_val = proj_in[token_base + hidden + h];
        gated_out[idx] = conv_sum * c_val;
    }
}

void conv_initialize(int batch, int seq_len, int hidden_size, int kernel_size,
                     float *conv_weight, float *in_proj_weight, float *out_proj_weight) {
    int total_tokens = batch * seq_len;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, total_tokens * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_weight_gpu, hidden_size * kernel_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&in_proj_weight_gpu, 3 * hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_proj_weight_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, total_tokens * hidden_size * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&proj_in_gpu, total_tokens * 3 * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_out_gpu, total_tokens * hidden_size * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(conv_weight_gpu, conv_weight, hidden_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(in_proj_weight_gpu, in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(out_proj_weight_gpu, out_proj_weight, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
}

void conv(float *x, float *conv_weight, float *in_proj_weight, float *out_proj_weight,
          float *output, int batch, int seq_len, int hidden_size, int kernel_size) {
    
    int total_tokens = batch * seq_len;
    CHECK_CUDA(cudaMemcpy(x_gpu, x, total_tokens * hidden_size * sizeof(float), cudaMemcpyHostToDevice));

    // Register Blocked Configuration
    // Block: (32, 4) -> 4 Warps.
    // Each Warp computes 8 outputs.
    // One Block computes 4 * 8 = 32 outputs.
    // Grid X: (N + 31) / 32
    
    dim3 warp_block(32, 4); 

    // 1. In Projection
    // N = 3 * hidden_size (6144)
    dim3 grid_proj_in((3 * hidden_size + 31) / 32, total_tokens);
    matmul_1x8_kernel<<<grid_proj_in, warp_block>>>(x_gpu, in_proj_weight_gpu, proj_in_gpu, 
                                                    total_tokens, 3 * hidden_size, hidden_size);

    // 2. Fused Conv
    int threads = 256;
    int blocks = (total_tokens * hidden_size + threads - 1) / threads;
    fused_conv_gate_kernel<<<blocks, threads>>>(proj_in_gpu, conv_weight_gpu, conv_out_gpu, 
                                                batch, seq_len, hidden_size, kernel_size);

    // 3. Out Projection
    // N = hidden_size (2048)
    dim3 grid_proj_out((hidden_size + 31) / 32, total_tokens);
    matmul_1x8_kernel<<<grid_proj_out, warp_block>>>(conv_out_gpu, out_proj_weight_gpu, output_gpu, 
                                                     total_tokens, hidden_size, hidden_size);

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output, output_gpu, total_tokens * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void conv_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(conv_weight_gpu));
    CHECK_CUDA(cudaFree(in_proj_weight_gpu));
    CHECK_CUDA(cudaFree(out_proj_weight_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    CHECK_CUDA(cudaFree(proj_in_gpu));
    CHECK_CUDA(cudaFree(conv_out_gpu));
}