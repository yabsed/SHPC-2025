#include "matmul.h"
#include "util.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Optimized CUDA Kernel: 2D Register Tiling + Vectorized Load
// ---------------------------------------------------------------------------
// Tiling Constants
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

// Kernel definition
__global__ void mysgemm(int M, int N, int K, const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C) {
    // Block index
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Thread index
    int tx = threadIdx.x;
    int ty = threadIdx.y; // 0..15

    // Thread ID within the block (0..255)
    int tid = ty * blockDim.x + tx;

    // Shared memory for tiling
    // A tile: 128x8, B tile: 8x128
    // Stored as [BK][BM] and [BK][BN] to reduce bank conflicts during read
    __shared__ float As[BK][BM]; 
    __shared__ float Bs[BK][BN];

    // Register accumulators (8x8 per thread)
    // 이름 충돌 방지를 위해 c -> accum 으로 변경
    float accum[TM][TN] = {0.0f};

    // Register for operands
    float a_reg[TM];
    float b_reg[TN];

    // Adjust pointers to the starting block
    // A moves row-wise (stride K), B moves col-wise (stride N)
    const float *A_ptr = A + by * BM * K;
    const float *B_ptr = B + bx * BN;
    
    // Result pointer
    float *C_ptr = C + (by * BM + ty * TM) * N + (bx * BN + tx * TN);

    // Main Loop over K
    for (int k = 0; k < K; k += BK) {
        
        // 1. Load A tile into Shared Memory
        // Block A is 128x8 (BM x BK). Threads=256. 
        // Each thread loads 4 floats.
        // Load transposed into As[col][row] to facilitate coalesced read later?
        // Let's load As[k_sub][row_sub]
        
        // Vectorized load (float4) is ideal, but manual indexing is safer for alignment
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Which element (row, col) inside the 128x8 block does this thread load?
            int idx = tid * 4 + i;      // Range 0..1023
            int row = idx / BK;         // 0..127
            int col = idx % BK;         // 0..7
            
            // Load from Global A [row][col] -> Shared As[col][row] 
            // Transposing here helps reading linear memory later in calculation
            As[col][row] = A_ptr[row * K + col + k];
        }

        // 2. Load B tile into Shared Memory
        // Block B is 8x128 (BK x BN). Threads=256.
        // Each thread loads 4 floats.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid * 4 + i;
            int row = idx / BN;         // 0..7
            int col = idx % BN;         // 0..127
            
            // Load from Global B [row][col] -> Shared Bs[row][col]
            Bs[row][col] = B_ptr[(row + k) * N + col];
        }

        __syncthreads();

        // 3. Compute (Outer Product)
        #pragma unroll
        for (int i = 0; i < BK; ++i) {
            // Load A row fragment from shared mem into registers
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                // We need A[row][i]. In shared mem we stored as As[i][row]
                // Current thread computes C sub-block at row (ty*8 + r)
                a_reg[r] = As[i][ty * TM + r]; 
            }
            
            // Load B col fragment from shared mem into registers
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                // We need B[i][col]. In shared mem Bs[i][col]
                // Current thread computes C sub-block at col (tx*8 + c)
                b_reg[c] = Bs[i][tx * TN + c];
            }

            // Compute outer product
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

    // 4. Store result to Global Memory
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
             C_ptr[r * N + c] = accum[r][c];
        }
    }
}

// ---------------------------------------------------------------------------
// Host Code
// ---------------------------------------------------------------------------

static float *d_A = nullptr;
static float *d_B = nullptr;
static float *d_C = nullptr;

#define CUDA_CHECK(func)                                                       \
  {                                                                            \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
      printf("CUDA Error: %s at line %d\n", cudaGetErrorString(status),        \
             __LINE__);                                                        \
      exit(1);                                                                 \
    }                                                                          \
  }

void matmul_initialize(int M, int N, int K) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int local_device_id = rank % 4;
  CUDA_CHECK(cudaSetDevice(local_device_id));

  int world_size;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  int rows_per_rank = M / world_size;

  if (rows_per_rank > 0) {
      CUDA_CHECK(cudaMalloc(&d_A, rows_per_rank * K * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_C, rows_per_rank * N * sizeof(float)));
  }
  CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
  int rank, world_size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);

  int local_device_id = rank % 4;
  CUDA_CHECK(cudaSetDevice(local_device_id));

  int rows_per_rank = M / world_size;
  size_t size_A_part = (size_t)rows_per_rank * K;
  size_t size_B_full = (size_t)K * N;
  size_t size_C_part = (size_t)rows_per_rank * N;

  // 1. Broadcast B
  MPI_Bcast(const_cast<float *>(B), size_B_full, MPI_FLOAT, 0, MPI_COMM_WORLD);
  CUDA_CHECK(cudaMemcpyAsync(d_B, B, size_B_full * sizeof(float), cudaMemcpyHostToDevice, 0));

  // 2. Scatter A
  MPI_Scatter(A, size_A_part, MPI_FLOAT, const_cast<float *>(A), size_A_part, MPI_FLOAT, 0, MPI_COMM_WORLD);
  
  if (rows_per_rank > 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_A, A, size_A_part * sizeof(float), cudaMemcpyHostToDevice, 0));

      // Kernel Launch Config
      // Block: 128x128 output elements
      // ThreadBlock: 16x16 threads (each thread computes 8x8 elements)
      dim3 dimBlock(16, 16);
      dim3 dimGrid((N + 127) / 128, (rows_per_rank + 127) / 128);
      
      mysgemm<<<dimGrid, dimBlock>>>(rows_per_rank, N, K, d_A, d_B, d_C);
      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaMemcpyAsync(C, d_C, size_C_part * sizeof(float), cudaMemcpyDeviceToHost, 0));
  }

  CUDA_CHECK(cudaStreamSynchronize(0));

  // 3. Gather C
  MPI_Gather(C, size_C_part, MPI_FLOAT, C, size_C_part, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

void matmul_finalize() {
  if (d_A) cudaFree(d_A);
  if (d_B) cudaFree(d_B);
  if (d_C) cudaFree(d_C);
}