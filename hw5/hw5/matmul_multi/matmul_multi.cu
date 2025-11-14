#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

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

#define MAX_NUM_GPU 4
int num_devices = 0;

//
// 1. 타일링 커널 (이전과 동일)
//
__global__ void matmul_kernel(float *A, float *B, float *C, int M_local, int N,
                              int K) {
  
  __shared__ float sA[TILE_DIM][TILE_DIM];
  __shared__ float sB[TILE_DIM][TILE_DIM];

  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int row = blockDim.y * blockIdx.y + ty;
  int col = blockDim.x * blockIdx.x + tx;

  float sum = 0.0f;

  for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
    
    int a_row = row;
    int a_col = t * TILE_DIM + tx;
    if (a_row < M_local && a_col < K) {
      sA[ty][tx] = A[a_row * K + a_col];
    } else {
      sA[ty][tx] = 0.0f;
    }

    int b_row = t * TILE_DIM + ty;
    int b_col = col;
    if (b_row < K && b_col < N) {
      sB[ty][tx] = B[b_row * N + b_col];
    } else {
      sB[ty][tx] = 0.0f;
    }

    __syncthreads(); 

    for (int k = 0; k < TILE_DIM; ++k) {
      sum += sA[ty][k] * sB[k][tx];
    }

    __syncthreads(); 
  }

  if (row < M_local && col < N) {
    C[row * N + col] = sum;
  }
}

// Array of device (GPU) pointers
static float *a_d[MAX_NUM_GPU];
static float *b_d[MAX_NUM_GPU];
static float *c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];

//
// 2. 각 GPU를 위한 CUDA 스트림 배열 선언
//
static cudaStream_t streams[MAX_NUM_GPU];

//
// 3. matmul 함수: 비동기 (Async) API 및 스트림 사용
//
void matmul(const float *A, const float *B, float *C, int M, int N, int K) {

  // Upload A and B matrix to every GPU (Async)
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    // Async 복사: A 슬라이스
    CUDA_CALL(cudaMemcpyAsync(a_d[i], A + Mbegin[i] * K,
                         (Mend[i] - Mbegin[i]) * K * sizeof(float),
                         cudaMemcpyHostToDevice, streams[i]));
    // Async 복사: B 전체
    CUDA_CALL(
        cudaMemcpyAsync(b_d[i], B, K * N * sizeof(float), cudaMemcpyHostToDevice, streams[i]));
  }

  // Launch kernel on every GPU (in stream)
  for (int i = 0; i < num_devices; i++) {
    
    int M_local = Mend[i] - Mbegin[i];
    
    dim3 blockDim(TILE_DIM, TILE_DIM, 1);
    dim3 gridDim((N + TILE_DIM - 1) / TILE_DIM, (M_local + TILE_DIM - 1) / TILE_DIM, 1);

    CUDA_CALL(cudaSetDevice(i)); 
    
    // 커널을 지정된 스트림으로 실행
    matmul_kernel<<<gridDim, blockDim, 0, streams[i]>>>(a_d[i], b_d[i], c_d[i], M_local, N, K);
  }

  // Download C matrix from GPUs (Async)
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaMemcpyAsync(C + Mbegin[i] * N, c_d[i],
                         (Mend[i] - Mbegin[i]) * N * sizeof(float),
                         cudaMemcpyDeviceToHost, streams[i]));
  }

  // DO NOT REMOVE; NEEDED FOR TIME MEASURE
  // main.cpp의 타이머가 정확히 측정하도록 모든 스트림이 완료될 때까지 대기
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    // cudaDeviceSynchronize() 대신 스트림 동기화 사용
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
  }
}

//
// 4. matmul_initialize: 스트림 생성
//
void matmul_initialize(int M, int N, int K) {
  
  CUDA_CALL(cudaGetDeviceCount(&num_devices));
  if (num_devices > MAX_NUM_GPU) num_devices = MAX_NUM_GPU;

  printf("Using %d devices\n", num_devices);
  for (int i = 0; i < num_devices; i++) {
    cudaDeviceProp prop;
    CUDA_CALL(cudaGetDeviceProperties(&prop, i));
    printf("GPU %d: %s\n", i, prop.name);
  }

  if (num_devices <= 0) {
    printf("No CUDA device found. Aborting\n");
    exit(1);
  }

  // Setup problem size
  for (int i = 0; i < num_devices; i++) {
    Mbegin[i] = (M / num_devices) * i;
    Mend[i] = (M / num_devices) * (i + 1);
  }
  Mend[num_devices - 1] = M;

  // Allocate device memory AND Create streams
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    int M_local = Mend[i] - Mbegin[i];
    
    CUDA_CALL(cudaMalloc(&a_d[i], M_local * K * sizeof(float))); 
    CUDA_CALL(cudaMalloc(&b_d[i], K * N * sizeof(float)));     
    CUDA_CALL(cudaMalloc(&c_d[i], M_local * N * sizeof(float))); 
    
    // i번 GPU를 위한 스트림 생성
    CUDA_CALL(cudaStreamCreate(&streams[i]));
  }
}

//
// 5. matmul_finalize: 스트림 파괴
//
void matmul_finalize() {
  
  // Free all GPU memory and destroy streams
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaFree(a_d[i]));
    CUDA_CALL(cudaFree(b_d[i]));
    CUDA_CALL(cudaFree(c_d[i]));
    
    // 생성한 스트림 파괴
    CUDA_CALL(cudaStreamDestroy(streams[i]));
  }
}