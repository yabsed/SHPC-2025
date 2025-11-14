#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

// 1번 문제와 동일한 타일링 커널을 위한 TILE_DIM 정의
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
// 1. 뼈대 코드의 Naive 커널을 1번 문제의 최적화된 타일링 커널로 교체
//
__global__ void matmul_kernel(float *A, float *B, float *C, int M_local, int N,
                              int K) {
  
  // A와 B의 타일을 저장할 공유 메모리 선언
  __shared__ float sA[TILE_DIM][TILE_DIM];
  __shared__ float sB[TILE_DIM][TILE_DIM];

  // 블록 내 스레드 인덱스
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  // 이 스레드가 계산할 C 행렬의 *로컬* 행(row) 및 *전역* 열(col) 인덱스
  int row = blockDim.y * blockIdx.y + ty;
  int col = blockDim.x * blockIdx.x + tx;

  // C 요소의 부분 합계를 저장할 스레드 로컬 레지스터
  float sum = 0.0f;

  // K 차원을 TILE_DIM 크기로 나누어 타일 단위로 반복
  for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
    
    // 1. 글로벌 메모리 -> 공유 메모리로 타일 로드
    
    // sA 타일 로드
    int a_row = row;
    int a_col = t * TILE_DIM + tx;
    if (a_row < M_local && a_col < K) {
      sA[ty][tx] = A[a_row * K + a_col];
    } else {
      sA[ty][tx] = 0.0f;
    }

    // sB 타일 로드
    int b_row = t * TILE_DIM + ty;
    int b_col = col;
    if (b_row < K && b_col < N) {
      sB[ty][tx] = B[b_row * N + b_col];
    } else {
      sB[ty][tx] = 0.0f;
    }

    __syncthreads(); // 공유 메모리 로드 완료 대기

    // 2. 공유 메모리 -> 레지스터로 연산
    for (int k = 0; k < TILE_DIM; ++k) {
      sum += sA[ty][k] * sB[k][tx];
    }

    __syncthreads(); // 공유 메모리 연산 완료 대기
  }

  // 3. 최종 결과(sum)를 C의 글로벌 메모리에 저장
  // M_local은 이 GPU가 할당받은 행의 개수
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
// 2. *** 여기가 수정된 부분 ***
//    헤더 파일과 일치하도록 B 파라미터에 'const' 추가
//
void matmul(const float *A, const float *B, float *C, int M, int N, int K) {

  // Upload A and B matrix to every GPU
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaMemcpy(a_d[i], A + Mbegin[i] * K,
                         (Mend[i] - Mbegin[i]) * K * sizeof(float),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(
        cudaMemcpy(b_d[i], B, K * N * sizeof(float), cudaMemcpyHostToDevice));
  }

  // Launch kernel on every GPU
  for (int i = 0; i < num_devices; i++) {
    
    // 이 GPU가 처리할 로컬 M 크기
    int M_local = Mend[i] - Mbegin[i];
    
    dim3 blockDim(TILE_DIM, TILE_DIM, 1);
    dim3 gridDim((N + TILE_DIM - 1) / TILE_DIM, (M_local + TILE_DIM - 1) / TILE_DIM, 1);

    CUDA_CALL(cudaSetDevice(i)); 
    
    // 커널의 M 파라미터에 전역 M 대신 로컬 M_local을 전달
    matmul_kernel<<<gridDim, blockDim>>>(a_d[i], b_d[i], c_d[i], M_local, N, K);
  }

  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaDeviceSynchronize());
  }

  // Download C matrix from GPUs
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaMemcpy(C + Mbegin[i] * N, c_d[i],
                         (Mend[i] - Mbegin[i]) * N * sizeof(float),
                         cudaMemcpyDeviceToHost));
  }

  // DO NOT REMOVE; NEEDED FOR TIME MEASURE
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaDeviceSynchronize());
  }
}

//
// 3. 뼈대 코드와 동일 (수정 필요 없음)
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

  // Setup problem size for each GPU (M 차원을 분할)
  for (int i = 0; i < num_devices; i++) {
    Mbegin[i] = (M / num_devices) * i;
    Mend[i] = (M / num_devices) * (i + 1);
  }
  Mend[num_devices - 1] = M;

  // Allocate device memory for each GPU
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    int M_local = Mend[i] - Mbegin[i];
    
    CUDA_CALL(cudaMalloc(&a_d[i], M_local * K * sizeof(float))); // A 슬라이스
    CUDA_CALL(cudaMalloc(&b_d[i], K * N * sizeof(float)));     // B 전체
    CUDA_CALL(cudaMalloc(&c_d[i], M_local * N * sizeof(float))); // C 슬라이스
  }
}

//
// 4. 뼈대 코드와 동일 (수정 필요 없음)
//
void matmul_finalize() {
  
  // Free all GPU memory
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaFree(a_d[i]));
    CUDA_CALL(cudaFree(b_d[i]));
    CUDA_CALL(cudaFree(c_d[i]));
  }
}