#include "matmul_single.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

// TILE_DIM은 블록 차원이자 타일의 차원입니다.
// 32x32 = 1024 스레드/블록. 
// 현대 GPU 아키텍처에서 효율적인 크기입니다.
#define TILE_DIM 32

#define CUDA_CALL(f)                                                           \
  {                                                                            \
    cudaError_t err = (f);                                                     \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at [%s:%d] %d %s\n", __FILE__, __LINE__,     \
              err, cudaGetErrorString(err));                                   \
      exit(1);                                                                 \
    }                                                                          \
  }

__global__ void matmul_kernel(float *A, float *B, float *C, int M, int N,
                              int K) {
  
  // A와 B의 타일을 저장할 공유 메모리 선언
  __shared__ float sA[TILE_DIM][TILE_DIM];
  __shared__ float sB[TILE_DIM][TILE_DIM];

  // 블록 내 스레드 인덱스 (0 ~ TILE_DIM-1)
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  // 이 스레드가 계산할 C 행렬의 전역 행(row) 및 열(col) 인덱스
  // blockDim.y * blockIdx.y == blockIdx.y * TILE_DIM
  int row = blockDim.y * blockIdx.y + ty;
  int col = blockDim.x * blockIdx.x + tx;

  // C 요소의 부분 합계를 저장할 스레드 로컬 레지스터
  float sum = 0.0f;

  // K 차원을 TILE_DIM 크기로 나누어 타일 단위로 반복
  // (K + TILE_DIM - 1) / TILE_DIM 은 K / TILE_DIM 을 올림(ceil)한 값
  for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
    
    // 1. 글로벌 메모리 -> 공유 메모리로 타일 로드
    
    // sA 타일 로드 (A에서 한 조각)
    // 현재 스레드가 로드할 A 요소의 인덱스
    int a_row = row;
    int a_col = t * TILE_DIM + tx;
    if (a_row < M && a_col < K) {
      sA[ty][tx] = A[a_row * K + a_col];
    } else {
      sA[ty][tx] = 0.0f; // 범위 밖(padding)이면 0
    }

    // sB 타일 로드 (B에서 한 조각)
    // 현재 스레드가 로드할 B 요소의 인덱스
    int b_row = t * TILE_DIM + ty;
    int b_col = col;
    if (b_row < K && b_col < N) {
      sB[ty][tx] = B[b_row * N + b_col];
    } else {
      sB[ty][tx] = 0.0f; // 범위 밖(padding)이면 0
    }

    // 블록 내 모든 스레드가 공유 메모리 로드를 완료할 때까지 대기
    __syncthreads();

    // 2. 공유 메모리 -> 레지스터로 연산
    // 공유 메모리를 사용하여 부분 행렬 곱셈 수행
    for (int k = 0; k < TILE_DIM; ++k) {
      sum += sA[ty][k] * sB[k][tx];
    }

    // 다음 타일 로드를 위해 다시 동기화
    __syncthreads();
  }

  // 3. 최종 결과(sum)를 C의 글로벌 메모리에 저장
  if (row < M && col < N) {
    C[row * N + col] = sum;
  }
}


// Array of device (GPU) pointers
static float *a_d;
static float *b_d;
static float *c_d;

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {

  // Upload A and B matrix to every GPU
  CUDA_CALL(cudaMemcpy(a_d, A, M * K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(b_d, B, K * N * sizeof(float), cudaMemcpyHostToDevice));

  // Launch kernel on every GPU
  
  // 뼈대 코드와 달라진 부분:
  // 1. 블록 차원: (1, 1, 1) -> (TILE_DIM, TILE_DIM, 1)
  //    (e.g., 32x32 = 1024 스레드)
  dim3 blockDim(TILE_DIM, TILE_DIM, 1);
  
  // 2. 그리드 차원: (M, N, 1) -> (C 행렬을 TILE_DIM으로 나눈 값)
  //    C의 col (N) 방향으로 필요한 블록 수: (N + TILE_DIM - 1) / TILE_DIM
  //    C의 row (M) 방향으로 필요한 블록 수: (M + TILE_DIM - 1) / TILE_DIM
  dim3 gridDim((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM, 1);

  matmul_kernel<<<gridDim, blockDim>>>(a_d, b_d, c_d, M, N, K);

  CUDA_CALL(cudaDeviceSynchronize());

  // Download C matrix from GPUs
  CUDA_CALL(cudaMemcpy(C, c_d, M * N * sizeof(float), cudaMemcpyDeviceToHost));

  // DO NOT REMOVE; NEEDED FOR TIME MEASURE
  CUDA_CALL(cudaDeviceSynchronize());
}

void matmul_initialize(int M, int N, int K) {
  
  int num_devices;
  // Only root process do something
  CUDA_CALL(cudaGetDeviceCount(&num_devices));

  if (num_devices <= 0) {
    printf("No CUDA device found. Aborting\n");
    exit(1);
  }

  // Allocate device memory 
  CUDA_CALL(cudaMalloc(&a_d, M * K * sizeof(float)));
  CUDA_CALL(cudaMalloc(&b_d, K * N * sizeof(float)));
  CUDA_CALL(cudaMalloc(&c_d, M * N * sizeof(float)));
}

void matmul_finalize() {

  // Free GPU memory
  CUDA_CALL(cudaFree(a_d));
  CUDA_CALL(cudaFree(b_d));
  CUDA_CALL(cudaFree(c_d));
}