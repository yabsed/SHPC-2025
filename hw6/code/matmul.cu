#include "matmul.h"
#include "util.h"
#include <cuda_runtime.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Tuned Parameters for Titan RTX (Turing Architecture)
// ---------------------------------------------------------------------------
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

#define CUDA_CALL(f) { \
  cudaError_t err = (f); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error at [%s:%d] %d %s\n", __FILE__, __LINE__, \
            err, cudaGetErrorString(err)); \
    exit(1); \
  } \
}

// ---------------------------------------------------------------------------
// Optimized Vectorized Kernel (float4)
// ---------------------------------------------------------------------------
__global__ void mysgemm_vec(int M, int N, int K, 
                            const float * __restrict__ A, 
                            const float * __restrict__ B, 
                            float * __restrict__ C) {
    // Compute Block/Thread Indices
    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx; // 0..255

    // 1. Allocate Shared Memory
    __shared__ float As[BK][BM]; // Transposed for conflict-free access
    __shared__ float Bs[BK][BN];

    // 2. Registers for Compute
    float accum[TM][TN] = {0.0f};
    float a_reg[TM];
    float b_reg[TN];

    // 3. Pointers & Offsets
    // We use float4 to load 4 floats at once (16 bytes)
    // This is the KEY to hitting 16,000 GFLOPS
    const float *A_ptr = A + (size_t)by * BM * K;
    const float *B_ptr = B + (size_t)bx * BN;
    float *C_ptr = C + ((size_t)by * BM + ty * TM) * N + (bx * BN + tx * TN);

    // 4. Main Loop
    for (int k = 0; k < K; k += BK) {
        // --- Load A (Vectorized) ---
        // We need to load BM x BK tile. 128*8 = 1024 floats.
        // 256 threads. Each thread loads 4 floats. Perfect.
        int load_a_row = tid / (BK/4);     // 0..127
        int load_a_col = (tid % (BK/4)) * 4; // 0, 4
        
        // Using float4 pointer cast for 1-instruction load
        float4 vecA = *reinterpret_cast<const float4*>(&A_ptr[load_a_row * K + k + load_a_col]);
        As[load_a_col + 0][load_a_row] = vecA.x;
        As[load_a_col + 1][load_a_row] = vecA.y;
        As[load_a_col + 2][load_a_row] = vecA.z;
        As[load_a_col + 3][load_a_row] = vecA.w;

        // --- Load B (Vectorized) ---
        int load_b_row = tid / (BN/4);     // 0..7
        int load_b_col = (tid % (BN/4)) * 4; // 0..127
        
        float4 vecB = *reinterpret_cast<const float4*>(&B_ptr[(k + load_b_row) * N + load_b_col]);
        Bs[load_b_row][load_b_col + 0] = vecB.x;
        Bs[load_b_row][load_b_col + 1] = vecB.y;
        Bs[load_b_row][load_b_col + 2] = vecB.z;
        Bs[load_b_row][load_b_col + 3] = vecB.w;

        __syncthreads();

        // --- Compute (Outer Product) ---
        #pragma unroll
        for (int i = 0; i < BK; ++i) {
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                a_reg[r] = As[i][ty * TM + r];
            }
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                b_reg[c] = Bs[i][tx * TN + c];
            }
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    accum[r][c] += a_reg[r] * b_reg[c];
                }
            }
        }
        __syncthreads();
    }

    // 5. Store Result
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
            if ((by * BM + ty * TM + r < M) && (bx * BN + tx * TN + c < N)) {
                C_ptr[r * N + c] = accum[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host Logic (Optimized for Multi-GPU)
// ---------------------------------------------------------------------------

#define MAX_NUM_GPU 4
static float *a_d[MAX_NUM_GPU];
static float *b_d[MAX_NUM_GPU];
static float *c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];
static cudaStream_t streams[MAX_NUM_GPU];
static int num_devices = 0;

void matmul_initialize(int M, int N, int K) {
  CUDA_CALL(cudaGetDeviceCount(&num_devices));
  if (num_devices > MAX_NUM_GPU) num_devices = MAX_NUM_GPU;

  // Calculate split
  int rows_per_gpu = M / num_devices;
  
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    Mbegin[i] = rows_per_gpu * i;
    Mend[i] = (i == num_devices - 1) ? M : rows_per_gpu * (i + 1);
    
    int M_local = Mend[i] - Mbegin[i];

    // Allocate
    CUDA_CALL(cudaMalloc(&a_d[i], (size_t)M_local * K * sizeof(float)));
    CUDA_CALL(cudaMalloc(&b_d[i], (size_t)K * N * sizeof(float)));
    CUDA_CALL(cudaMalloc(&c_d[i], (size_t)M_local * N * sizeof(float)));
    
    CUDA_CALL(cudaStreamCreate(&streams[i]));
  }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
  // Launch Async Operations on all GPUs
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    int M_local = Mend[i] - Mbegin[i];

    // 1. Copy A Partition (Async)
    CUDA_CALL(cudaMemcpyAsync(a_d[i], A + (size_t)Mbegin[i] * K, 
                              (size_t)M_local * K * sizeof(float), 
                              cudaMemcpyHostToDevice, streams[i]));
    
    // 2. Copy B Full (Async)
    // Note: Since B is large, this is the main PCIe bottleneck. 
    CUDA_CALL(cudaMemcpyAsync(b_d[i], B, 
                              (size_t)K * N * sizeof(float), 
                              cudaMemcpyHostToDevice, streams[i]));

    // 3. Compute
    dim3 dimBlock(16, 16); // 256 Threads
    dim3 dimGrid((N + 127) / 128, (M_local + 127) / 128);
    
    mysgemm_vec<<<dimGrid, dimBlock, 0, streams[i]>>>(M_local, N, K, a_d[i], b_d[i], c_d[i]);

    // 4. Copy C Back (Async)
    CUDA_CALL(cudaMemcpyAsync(C + (size_t)Mbegin[i] * N, c_d[i], 
                              (size_t)M_local * N * sizeof(float), 
                              cudaMemcpyDeviceToHost, streams[i]));
  }

  // Synchronize All
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
  }
}

void matmul_finalize() {
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    cudaFree(a_d[i]); cudaFree(b_d[i]); cudaFree(c_d[i]);
    cudaStreamDestroy(streams[i]);
  }
}