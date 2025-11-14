#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

// --- 1. 누락되었던 define문 ---

// 커널 파라미터
#define TILE_DIM 32
#define WORK_PER_THREAD 4 // 한 스레드가 맡을 C 행렬의 '행' 개수

// CUDA 오류 체크 매크로
#define CUDA_CALL(f)                                                           \
  {                                                                            \
    cudaError_t err = (f);                                                     \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at [%s:%d] %d %s\n", __FILE__, __LINE__,     \
              err, cudaGetErrorString(err));                                   \
      exit(1);                                                                 \
    }                                                                          \
  }

// GPU 최대 개수
#define MAX_NUM_GPU 4
// 사용 중인 GPU 개수 (전역 변수)
int num_devices = 0;

// --- 2. 고성능 커널 (256 스레드, 스레드당 4개 작업) ---
__global__ void matmul_kernel(float *A, float *B, float *C, int M_local, int N,
                              int K) {
  
  // 블록 차원 (TILE_DIM, TILE_DIM / WORK_PER_THREAD) -> (32, 8) = 256 스레드
  __shared__ float sA[TILE_DIM][TILE_DIM];
  __shared__ float sB[TILE_DIM][TILE_DIM];

  int tx = threadIdx.x; // 0..31
  int ty = threadIdx.y; // 0..7

  int col = blockDim.x * blockIdx.x + tx;
  int ty_base = ty * WORK_PER_THREAD; 
  int row_base = blockDim.y * blockIdx.y * WORK_PER_THREAD;

  float sum[WORK_PER_THREAD] = {0.0f};

  for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
    
    // sA 로드 (256 스레드가 1024개 로드)
    for (int i = 0; i < WORK_PER_THREAD; i++) {
      int a_row = row_base + ty_base + i;
      int a_col = t * TILE_DIM + tx;
      if (a_row < M_local && a_col < K) {
        sA[ty_base + i][tx] = A[a_row * K + a_col];
      } else {
        sA[ty_base + i][tx] = 0.0f;
      }
    }

    // sB 로드 (256 스레드가 1024개 로드)
    for (int i = 0; i < WORK_PER_THREAD; i++) {
      int b_row = t * TILE_DIM + ty_base + i;
      int b_col = col; 
      if (b_row < K && b_col < N) {
        sB[ty_base + i][tx] = B[b_row * N + b_col];
      } else {
        sB[ty_base + i][tx] = 0.0f;
      }
    }
    
    __syncthreads(); 

    // 연산 (레지스터 사용)
    for (int k = 0; k < TILE_DIM; ++k) {
      for (int i = 0; i < WORK_PER_THREAD; i++) {
        sum[i] += sA[ty_base + i][k] * sB[k][tx];
      }
    }

    __syncthreads(); 
  }

  // C 글로벌 메모리에 저장
  for (int i = 0; i < WORK_PER_THREAD; i++) {
    int final_row = row_base + ty_base + i;
    if (final_row < M_local && col < N) {
      C[final_row * N + col] = sum[i];
    }
  }
}

// --- 3. 전역 변수 선언 ---

// 디바이스 포인터 배열
static float *a_d[MAX_NUM_GPU];
static float *b_d[MAX_NUM_GPU];
static float *c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];

// CUDA 스트림 배열
static cudaStream_t streams[MAX_NUM_GPU];


// --- 4. matmul 함수 (비동기, 커널 런치 설정 수정) ---
void matmul(const float *A, const float *B, float *C, int M, int N, int K) {

  // Upload A and B (Async)
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaMemcpyAsync(a_d[i], A + Mbegin[i] * K,
                         (Mend[i] - Mbegin[i]) * K * sizeof(float),
                         cudaMemcpyHostToDevice, streams[i]));
    CUDA_CALL(
        cudaMemcpyAsync(b_d[i], B, K * N * sizeof(float), cudaMemcpyHostToDevice, streams[i]));
  }

  // Launch kernel on every GPU
  for (int i = 0; i < num_devices; i++) {
    
    int M_local = Mend[i] - Mbegin[i];
    
    // 블록 차원 변경: (32, 8)
    dim3 blockDim(TILE_DIM, TILE_DIM / WORK_PER_THREAD, 1); 
    
    // 그리드 차원 변경
    dim3 gridDim((N + TILE_DIM - 1) / TILE_DIM, 
                 (M_local + TILE_DIM - 1) / TILE_DIM, 
                 1);

    CUDA_CALL(cudaSetDevice(i)); 
    
    matmul_kernel<<<gridDim, blockDim, 0, streams[i]>>>(a_d[i], b_d[i], c_d[i], M_local, N, K);
  }

  // Download C matrix (Async)
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaMemcpyAsync(C + Mbegin[i] * N, c_d[i],
                         (Mend[i] - Mbegin[i]) * N * sizeof(float),
                         cudaMemcpyDeviceToHost, streams[i]));
  }

  // Synchronize
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
  }
}


// --- 5. matmul_initialize 함수 (스트림 생성) ---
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

// --- 6. matmul_finalize 함수 (스트림 파괴) ---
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