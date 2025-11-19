#include "matmul.h"
#include "util.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Optimized CUDA Kernel
// ---------------------------------------------------------------------------
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

__global__ void mysgemm(int M, int N, int K, const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C) {
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;

    __shared__ float As[BK][BM]; 
    __shared__ float Bs[BK][BN];

    float accum[TM][TN] = {0.0f};
    float a_reg[TM];
    float b_reg[TN];

    // Use 64-bit offsets for pointers to prevent overflow on large matrices
    // A is accessed as local rows (M rows_per_rank x K)
    const float *A_ptr = A + (size_t)by * BM * K; 
    const float *B_ptr = B + (size_t)bx * BN;
    
    // Calculate global row/col base for this block for boundary checks
    int global_row_base = by * BM;
    int global_col_base = bx * BN;

    float *C_ptr = C + ((size_t)global_row_base + ty * TM) * N + (global_col_base + tx * TN);

    for (int k = 0; k < K; k += BK) {
        // Load A
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid * 4 + i;
            int row = idx / BK;         // 0..127 (Row within tile)
            int col = idx % BK;         // 0..7   (Col within tile)
            
            // BOUNDARY CHECK FOR A
            // global_row = global_row_base + row
            // global_col = k + col
            if (global_row_base + row < M && k + col < K) {
                As[col][row] = A_ptr[(size_t)row * K + col + k];
            } else {
                As[col][row] = 0.0f;
            }
        }

        // Load B
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid * 4 + i;
            int row = idx / BN;         // 0..7   (Row within tile)
            int col = idx % BN;         // 0..127 (Col within tile)
            
            // BOUNDARY CHECK FOR B
            // global_row = k + row
            // global_col = global_col_base + col
            if (k + row < K && global_col_base + col < N) {
                Bs[row][col] = B_ptr[(size_t)(row + k) * N + col];
            } else {
                Bs[row][col] = 0.0f;
            }
        }

        __syncthreads();

        // Compute (This part remains the same)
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

    // Store (Your existing check was correct, just ensuring type safety)
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
             if ((global_row_base + ty * TM + r) < M && (global_col_base + tx * TN + c) < N)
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

// Intermediate Pinned Memory Buffers
static float *h_A_part = nullptr;
static float *h_C_part = nullptr;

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

  // Allocate Device Memory
  if (rows_per_rank > 0) {
      CUDA_CHECK(cudaMalloc(&d_A, rows_per_rank * K * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_C, rows_per_rank * N * sizeof(float)));
      
      // Allocate Pinned Host Memory for safe MPI transfer and fast PCIe copy
      CUDA_CHECK(cudaMallocHost(&h_A_part, rows_per_rank * K * sizeof(float)));
      CUDA_CHECK(cudaMallocHost(&h_C_part, rows_per_rank * N * sizeof(float)));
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

  // -------------------------------------------------------------
  // 1. Broadcast B
  // -------------------------------------------------------------
  // Note: We can reuse B directly because it's a broadcast source/dest.
  // If strict safety is needed, we would copy to a pinned buffer, but Bcast usually works.
  MPI_Bcast(const_cast<float *>(B), size_B_full, MPI_FLOAT, 0, MPI_COMM_WORLD);
  
  // Async Copy B to GPU
  CUDA_CHECK(cudaMemcpyAsync(d_B, B, size_B_full * sizeof(float), cudaMemcpyHostToDevice, 0));

  // -------------------------------------------------------------
  // 2. Scatter A
  // -------------------------------------------------------------
  // We use h_A_part (pinned memory) as the receive buffer.
  // Rank 0 sends from 'A', everyone receives into 'h_A_part'.
  MPI_Scatter(A, size_A_part, MPI_FLOAT, 
              h_A_part, size_A_part, MPI_FLOAT, 
              0, MPI_COMM_WORLD);
  
  if (rows_per_rank > 0) {
      // Copy part of A to GPU (Pinned -> Device is fast and truly async)
      CUDA_CHECK(cudaMemcpyAsync(d_A, h_A_part, size_A_part * sizeof(float), cudaMemcpyHostToDevice, 0));

      // Kernel Launch
      dim3 dimBlock(16, 16);
      dim3 dimGrid((N + 127) / 128, (rows_per_rank + 127) / 128);
      
      mysgemm<<<dimGrid, dimBlock>>>(rows_per_rank, N, K, d_A, d_B, d_C);
      CUDA_CHECK(cudaGetLastError());

      // Copy result C back to Host Pinned Memory
      CUDA_CHECK(cudaMemcpyAsync(h_C_part, d_C, size_C_part * sizeof(float), cudaMemcpyDeviceToHost, 0));
  }

  // Ensure everything is finished before gathering
  CUDA_CHECK(cudaStreamSynchronize(0));

  // -------------------------------------------------------------
  // 3. Gather C
  // -------------------------------------------------------------
  // We send from h_C_part. Root receives into C.
  MPI_Gather(h_C_part, size_C_part, MPI_FLOAT, 
             C, size_C_part, MPI_FLOAT, 
             0, MPI_COMM_WORLD);
}

void matmul_finalize() {
  if (d_A) cudaFree(d_A);
  if (d_B) cudaFree(d_B);
  if (d_C) cudaFree(d_C);
  
  if (h_A_part) cudaFreeHost(h_A_part);
  if (h_C_part) cudaFreeHost(h_C_part);
}