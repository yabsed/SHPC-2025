#include "matmul.h"
#include "util.h"
#include <cuda_runtime.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Hyper-Parameters for Titan RTX (Turing)
// ---------------------------------------------------------------------------
#define BM 128
#define BN 128
#define BK 16   // Arithmetic Intensity 2x (Critical for 20TF)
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
// Optimized Kernel: BK=16, Prefetching, Safe Vectorized Load
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void mysgemm_final(int M, int N, int K, 
                   const float * __restrict__ A, 
                   const float * __restrict__ B, 
                   float * __restrict__ C) {
    
    // Double Buffer in Shared Memory to hide SMEM latency (optional, using 1 buffer here with reg prefetch)
    // Padding to avoid bank conflicts
    __shared__ float As[BK][BM]; 
    __shared__ float Bs[BK][BN];

    // Registers for Accumulation
    float accum[TM][TN] = {0.0f};
    
    // Registers for Compute
    float a_reg[TM];
    float b_reg[TN];

    // Registers for Global->Shared Prefetching
    // We need to load 128x16 elements per tile using 256 threads.
    // Each thread loads 8 floats (two float4s).
    float4 load_a_val[2];
    float4 load_b_val[2];

    // Pre-computed indices for A loading (Coalesced)
    // Tile A is 128 rows x 16 cols.
    // We view it as 128 x 4 (float4s). Total 512 float4s.
    // Thread k loads float4 index: k and k+256.
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    
    // Mapping for A (Row-Major)
    int load_a_idx0 = tid;
    int load_a_row0 = load_a_idx0 >> 2;        // div 4
    int load_a_col0 = (load_a_idx0 & 3) << 2;  // mod 4 * 4

    int load_a_idx1 = tid + 256;
    int load_a_row1 = load_a_idx1 >> 2;
    int load_a_col1 = (load_a_idx1 & 3) << 2;

    // Mapping for B (Row-Major)
    // Tile B is 16 rows x 128 cols.
    // View as 16 x 32 (float4s). Total 512 float4s.
    int load_b_idx0 = tid;
    int load_b_row0 = load_b_idx0 >> 5;        // div 32
    int load_b_col0 = (load_b_idx0 & 31) << 2; // mod 32 * 4

    int load_b_idx1 = tid + 256;
    int load_b_row1 = load_b_idx1 >> 5;
    int load_b_col1 = (load_b_idx1 & 31) << 2;

    // Pointers
    const float *A_ptr = A + blockIdx.y * BM * K;
    const float *B_ptr = B + blockIdx.x * BN;
    float *C_ptr = C + (blockIdx.y * BM + threadIdx.y * TM) * N + (blockIdx.x * BN + threadIdx.x * TN);

    // --- Prologue: Load First Tile ---
    
    // Load A (2x float4)
    load_a_val[0] = *reinterpret_cast<const float4*>(&A_ptr[load_a_row0 * K + 0 + load_a_col0]);
    load_a_val[1] = *reinterpret_cast<const float4*>(&A_ptr[load_a_row1 * K + 0 + load_a_col1]);

    // Load B (2x float4)
    load_b_val[0] = *reinterpret_cast<const float4*>(&B_ptr[(0 + load_b_row0) * N + load_b_col0]);
    load_b_val[1] = *reinterpret_cast<const float4*>(&B_ptr[(0 + load_b_row1) * N + load_b_col1]);

    // Store to Shared Memory (Transposed for A to avoid conflicts during read)
    // As[col][row]
    As[load_a_col0 + 0][load_a_row0] = load_a_val[0].x;
    As[load_a_col0 + 1][load_a_row0] = load_a_val[0].y;
    As[load_a_col0 + 2][load_a_row0] = load_a_val[0].z;
    As[load_a_col0 + 3][load_a_row0] = load_a_val[0].w;

    As[load_a_col1 + 0][load_a_row1] = load_a_val[1].x;
    As[load_a_col1 + 1][load_a_row1] = load_a_val[1].y;
    As[load_a_col1 + 2][load_a_row1] = load_a_val[1].z;
    As[load_a_col1 + 3][load_a_row1] = load_a_val[1].w;

    // Store B
    Bs[load_b_row0][load_b_col0 + 0] = load_b_val[0].x;
    Bs[load_b_row0][load_b_col0 + 1] = load_b_val[0].y;
    Bs[load_b_row0][load_b_col0 + 2] = load_b_val[0].z;
    Bs[load_b_row0][load_b_col0 + 3] = load_b_val[0].w;

    Bs[load_b_row1][load_b_col1 + 0] = load_b_val[1].x;
    Bs[load_b_row1][load_b_col1 + 1] = load_b_val[1].y;
    Bs[load_b_row1][load_b_col1 + 2] = load_b_val[1].z;
    Bs[load_b_row1][load_b_col1 + 3] = load_b_val[1].w;

    __syncthreads();

    // --- Main Loop ---
    for (int k = BK; k < K; k += BK) {
        
        // 1. Trigger Global Load for NEXT tile (Prefetching)
        // Dereference happens here, loads into registers
        load_a_val[0] = *reinterpret_cast<const float4*>(&A_ptr[load_a_row0 * K + k + load_a_col0]);
        load_a_val[1] = *reinterpret_cast<const float4*>(&A_ptr[load_a_row1 * K + k + load_a_col1]);

        load_b_val[0] = *reinterpret_cast<const float4*>(&B_ptr[(k + load_b_row0) * N + load_b_col0]);
        load_b_val[1] = *reinterpret_cast<const float4*>(&B_ptr[(k + load_b_row1) * N + load_b_col1]);

        // 2. Compute CURRENT tile (Resident in Shared Memory)
        #pragma unroll
        for (int i = 0; i < BK; ++i) {
            // Load A-fragment from Shared
            #pragma unroll
            for (int r = 0; r < TM; ++r) a_reg[r] = As[i][threadIdx.y * TM + r];
            
            // Load B-fragment from Shared
            #pragma unroll
            for (int c = 0; c < TN; ++c) b_reg[c] = Bs[i][threadIdx.x * TN + c];
            
            // Outer Product
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    accum[r][c] += a_reg[r] * b_reg[c];
                }
            }
        }

        // 3. Wait for Compute to consume SMEM
        __syncthreads();

        // 4. Store PREFETCHED data to SMEM
        As[load_a_col0 + 0][load_a_row0] = load_a_val[0].x;
        As[load_a_col0 + 1][load_a_row0] = load_a_val[0].y;
        As[load_a_col0 + 2][load_a_row0] = load_a_val[0].z;
        As[load_a_col0 + 3][load_a_row0] = load_a_val[0].w;

        As[load_a_col1 + 0][load_a_row1] = load_a_val[1].x;
        As[load_a_col1 + 1][load_a_row1] = load_a_val[1].y;
        As[load_a_col1 + 2][load_a_row1] = load_a_val[1].z;
        As[load_a_col1 + 3][load_a_row1] = load_a_val[1].w;

        Bs[load_b_row0][load_b_col0 + 0] = load_b_val[0].x;
        Bs[load_b_row0][load_b_col0 + 1] = load_b_val[0].y;
        Bs[load_b_row0][load_b_col0 + 2] = load_b_val[0].z;
        Bs[load_b_row0][load_b_col0 + 3] = load_b_val[0].w;

        Bs[load_b_row1][load_b_col1 + 0] = load_b_val[1].x;
        Bs[load_b_row1][load_b_col1 + 1] = load_b_val[1].y;
        Bs[load_b_row1][load_b_col1 + 2] = load_b_val[1].z;
        Bs[load_b_row1][load_b_col1 + 3] = load_b_val[1].w;

        __syncthreads();
    }

    // --- Epilogue: Compute Last Tile ---
    #pragma unroll
    for (int i = 0; i < BK; ++i) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) a_reg[r] = As[i][threadIdx.y * TM + r];
        #pragma unroll
        for (int c = 0; c < TN; ++c) b_reg[c] = Bs[i][threadIdx.x * TN + c];
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                accum[r][c] += a_reg[r] * b_reg[c];
            }
        }
    }

    // Store Result
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
            int global_row = blockIdx.y * BM + threadIdx.y * TM + r;
            int global_col = blockIdx.x * BN + threadIdx.x * TN + c;
            if (global_row < M && global_col < N) {
                C_ptr[r * N + c] = accum[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host Logic (Pinned Memory is CRITICAL)
// ---------------------------------------------------------------------------

#define MAX_NUM_GPU 4
static float *a_d[MAX_NUM_GPU];
static float *b_d[MAX_NUM_GPU];
static float *c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];
static cudaStream_t streams[MAX_NUM_GPU];
static int num_devices = 0;

static const float *h_A_pinned = NULL;
static const float *h_B_pinned = NULL;
static float *h_C_pinned = NULL;

void matmul_initialize(int M, int N, int K) {
  CUDA_CALL(cudaGetDeviceCount(&num_devices));
  if (num_devices > MAX_NUM_GPU) num_devices = MAX_NUM_GPU;

  int rows_per_gpu = M / num_devices;
  
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    Mbegin[i] = rows_per_gpu * i;
    Mend[i] = (i == num_devices - 1) ? M : rows_per_gpu * (i + 1);
    int M_local = Mend[i] - Mbegin[i];

    CUDA_CALL(cudaMalloc(&a_d[i], (size_t)M_local * K * sizeof(float)));
    CUDA_CALL(cudaMalloc(&b_d[i], (size_t)K * N * sizeof(float)));
    CUDA_CALL(cudaMalloc(&c_d[i], (size_t)M_local * N * sizeof(float)));
    CUDA_CALL(cudaStreamCreate(&streams[i]));
  }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
  // 1. Pin Host Memory (Crucial for 12GB/s -> 24GB/s+ Transfer)
  if (h_A_pinned != A) { cudaHostRegister((void*)A, (size_t)M * K * sizeof(float), cudaHostRegisterDefault); h_A_pinned = A; }
  if (h_B_pinned != B) { cudaHostRegister((void*)B, (size_t)K * N * sizeof(float), cudaHostRegisterDefault); h_B_pinned = B; }
  if (h_C_pinned != C) { cudaHostRegister((void*)C, (size_t)M * N * sizeof(float), cudaHostRegisterDefault); h_C_pinned = C; }

  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    int M_local = Mend[i] - Mbegin[i];

    // 2. Async Copy
    CUDA_CALL(cudaMemcpyAsync(a_d[i], A + (size_t)Mbegin[i] * K, 
                              (size_t)M_local * K * sizeof(float), 
                              cudaMemcpyHostToDevice, streams[i]));
    CUDA_CALL(cudaMemcpyAsync(b_d[i], B, 
                              (size_t)K * N * sizeof(float), 
                              cudaMemcpyHostToDevice, streams[i]));

    // 3. Compute
    dim3 dimBlock(16, 16); // 256 Threads
    dim3 dimGrid((N + 127) / 128, (M_local + 127) / 128);
    
    mysgemm_final<<<dimGrid, dimBlock, 0, streams[i]>>>(M_local, N, K, a_d[i], b_d[i], c_d[i]);

    // 4. Copy Back
    CUDA_CALL(cudaMemcpyAsync(C + (size_t)Mbegin[i] * N, c_d[i], 
                              (size_t)M_local * N * sizeof(float), 
                              cudaMemcpyDeviceToHost, streams[i]));
  }

  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
  }
}

void matmul_finalize() {
  if (h_A_pinned) cudaHostUnregister((void*)h_A_pinned);
  if (h_B_pinned) cudaHostUnregister((void*)h_B_pinned);
  if (h_C_pinned) cudaHostUnregister((void*)h_C_pinned);

  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    cudaFree(a_d[i]); cudaFree(b_d[i]); cudaFree(c_d[i]);
    cudaStreamDestroy(streams[i]);
  }
}