#include "matmul.h"
#include "util.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// 1. CUDA Kernel: Tiled Matrix Multiplication (No cuBLAS)
// ---------------------------------------------------------------------------
#define TILE_SIZE 32

__global__ void mysgemm_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
    int by = blockIdx.y;
    int bx = blockIdx.x;
    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    float acc = 0.0f;

    for (int t = 0; t < K / TILE_SIZE; ++t) {
        As[ty][tx] = A[row * K + (t * TILE_SIZE + tx)];
        Bs[ty][tx] = B[(t * TILE_SIZE + ty) * N + col];
        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// 2. Host Code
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
  int rank, world_size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);

  // 각 랭크에 맞는 GPU 선택 (초기화 시)
  int local_device_id = rank % 4;
  CUDA_CHECK(cudaSetDevice(local_device_id));

  int rows_per_rank = M / world_size;

  CUDA_CHECK(cudaMalloc(&d_A, rows_per_rank * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, rows_per_rank * N * sizeof(float)));
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
  int rank, world_size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);

  // [중요 수정] main.cpp가 cudaSetDevice(0)으로 강제 변경한 것을 다시 복구해야 함
  int local_device_id = rank % 4;
  CUDA_CHECK(cudaSetDevice(local_device_id));

  int rows_per_rank = M / world_size;
  size_t size_A_part = (size_t)rows_per_rank * K;
  size_t size_B_full = (size_t)K * N;
  size_t size_C_part = (size_t)rows_per_rank * N;

  // 1. Broadcast B
  MPI_Bcast(const_cast<float *>(B), size_B_full, MPI_FLOAT, 0, MPI_COMM_WORLD);
  CUDA_CHECK(cudaMemcpyAsync(d_B, B, size_B_full * sizeof(float),
                             cudaMemcpyHostToDevice, 0));

  // 2. Scatter A
  MPI_Scatter(A, size_A_part, MPI_FLOAT, 
              const_cast<float *>(A), size_A_part, MPI_FLOAT, 
              0, MPI_COMM_WORLD);
  CUDA_CHECK(cudaMemcpyAsync(d_A, A, size_A_part * sizeof(float),
                             cudaMemcpyHostToDevice, 0));

  // 3. Launch Kernel
  dim3 dimBlock(TILE_SIZE, TILE_SIZE);
  dim3 dimGrid(N / TILE_SIZE, rows_per_rank / TILE_SIZE);

  mysgemm_kernel<<<dimGrid, dimBlock, 0, 0>>>(rows_per_rank, N, K, d_A, d_B, d_C);
  CUDA_CHECK(cudaGetLastError());

  // 4. Gather C
  CUDA_CHECK(cudaMemcpyAsync(C, d_C, size_C_part * sizeof(float),
                             cudaMemcpyDeviceToHost, 0));
  CUDA_CHECK(cudaStreamSynchronize(0));

  MPI_Gather(C, size_C_part, MPI_FLOAT, 
             C, size_C_part, MPI_FLOAT, 
             0, MPI_COMM_WORLD);
}

void matmul_finalize() {
  if (d_A) cudaFree(d_A);
  if (d_B) cudaFree(d_B);
  if (d_C) cudaFree(d_C);
}