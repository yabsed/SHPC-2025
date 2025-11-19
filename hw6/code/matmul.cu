#include "matmul.h"
#include "util.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// 1. CUDA Kernel: Robust Tiled Matrix Multiplication
//    (작은 사이즈 및 경계 처리 추가)
// ---------------------------------------------------------------------------
#define TILE_SIZE 32

__global__ void mysgemm_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
    int by = blockIdx.y;
    int bx = blockIdx.x;
    int ty = threadIdx.y;
    int tx = threadIdx.x;

    // 현재 스레드가 처리할 C 행렬의 행/열 위치
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    float acc = 0.0f;

    // 타일 단위로 이동하며 계산
    // K가 32 배수가 아닐 수 있으므로 올림 처리하여 반복
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        // 1. Load A tile (with boundary check)
        int A_col = t * TILE_SIZE + tx;
        if (row < M && A_col < K) {
            As[ty][tx] = A[row * K + A_col];
        } else {
            As[ty][tx] = 0.0f; // 범위 밖은 0으로 채움
        }

        // 2. Load B tile (with boundary check)
        int B_row = t * TILE_SIZE + ty;
        if (B_row < K && col < N) {
            Bs[ty][tx] = B[B_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f; // 범위 밖은 0으로 채움
        }

        __syncthreads();

        // 3. Compute
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    // 4. Store C (with boundary check)
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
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

  // 초기화 시에도 디바이스 설정 필수
  int local_device_id = rank % 4;
  CUDA_CHECK(cudaSetDevice(local_device_id));

  int rows_per_rank = M / world_size;

  // M=8, world_size=16인 경우 rows_per_rank가 0이 될 수 있음. 
  // cudaMalloc(0)은 유효하지만 실제 사용시 주의 필요.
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

  // [핵심] main.cpp에서 변경된 디바이스를 다시 복구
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
  // rows_per_rank가 0이어도 MPI_Scatter는 count=0으로 안전하게 동작
  MPI_Scatter(A, size_A_part, MPI_FLOAT, 
              const_cast<float *>(A), size_A_part, MPI_FLOAT, 
              0, MPI_COMM_WORLD);
  
  if (rows_per_rank > 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_A, A, size_A_part * sizeof(float),
                                 cudaMemcpyHostToDevice, 0));

      // 3. Launch Kernel (with Ceil Grid Calculation)
      dim3 dimBlock(TILE_SIZE, TILE_SIZE);
      // (N + TILE_SIZE - 1) / TILE_SIZE 방식을 사용하여 N=8이어도 Grid=1이 되도록 함
      dim3 dimGrid((N + TILE_SIZE - 1) / TILE_SIZE, 
                   (rows_per_rank + TILE_SIZE - 1) / TILE_SIZE);

      mysgemm_kernel<<<dimGrid, dimBlock, 0, 0>>>(rows_per_rank, N, K, d_A, d_B, d_C);
      CUDA_CHECK(cudaGetLastError());

      // 4. Copy Result Back
      CUDA_CHECK(cudaMemcpyAsync(C, d_C, size_C_part * sizeof(float),
                                 cudaMemcpyDeviceToHost, 0));
  }

  // GPU 작업 완료 대기
  CUDA_CHECK(cudaStreamSynchronize(0));

  // 5. Gather C
  MPI_Gather(C, size_C_part, MPI_FLOAT, 
             C, size_C_part, MPI_FLOAT, 
             0, MPI_COMM_WORLD);
}

void matmul_finalize() {
  if (d_A) cudaFree(d_A);
  if (d_B) cudaFree(d_B);
  if (d_C) cudaFree(d_C);
}