#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

// --- 1. 커널 파라미터 (128x64 C-Tile) ---
// 이전과 동일한, 하드웨어 한계에 도달한 커널을 사용합니다.
#define TILE_DIM 32 
#define BLOCK_M 128
#define BLOCK_N 64
#define WPT_M 8
#define WPT_N 2
#define BLOCK_X 32
#define BLOCK_Y 16 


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

// --- 2. 하드웨어 한계 커널 (128x64 C-Tile, 512 스레드) ---
// (이전과 동일한 커널)
__global__ void matmul_kernel(float *A, float *B, float *C, int M_local, int N,
                              int K) {
  
  __shared__ float sA[BLOCK_M][TILE_DIM]; // 128x32
  __shared__ float sB[TILE_DIM][BLOCK_N]; // 32x64

  int tx = threadIdx.x; // 0..31
  int ty = threadIdx.y; // 0..15

  int col_base = blockIdx.x * BLOCK_N;
  int row_base = blockIdx.y * BLOCK_M;

  int col_thread_base = col_base + tx * WPT_N; 
  int row_thread_base = row_base + ty * WPT_M; 

  float sum[WPT_M][WPT_N] = {{0.0f}};

  for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
    
    // sA 로드 (128x32)
    #pragma unroll
    for (int i = 0; i < WPT_M; i++) { 
      int a_row_local = ty * WPT_M + i;
      int a_col_local = tx;
      int a_row_global = row_base + a_row_local;
      int a_col_global = t * TILE_DIM + a_col_local;

      if (a_row_global < M_local && a_col_global < K) {
        sA[a_row_local][a_col_local] = A[a_row_global * K + a_col_global];
      } else {
        sA[a_row_local][a_col_local] = 0.0f;
      }
    }

    // sB 로드 (32x64)
    #pragma unroll
    for (int i = 0; i < 2; i++) { 
      #pragma unroll
      for (int j = 0; j < 2; j++) { 
        int b_row_local = ty * 2 + i;
        int b_col_local = tx * 2 + j;
        int b_row_global = t * TILE_DIM + b_row_local;
        int b_col_global = col_base + b_col_local;

        if (b_row_global < K && b_col_global < N) {
            sB[b_row_local][b_col_local] = B[b_row_global * N + b_col_global];
        } else {
            sB[b_row_local][b_col_local] = 0.0f;
        }
      }
    }
    
    __syncthreads(); 

    // 연산
    for (int k = 0; k < TILE_DIM; ++k) {
      #pragma unroll
      for (int i = 0; i < WPT_M; i++) { 
        #pragma unroll
        for (int j = 0; j < WPT_N; j++) { 
          sum[i][j] += sA[ty * WPT_M + i][k] * sB[k][tx * WPT_N + j];
        }
      }
    }

    __syncthreads(); 
  }

  // C 글로벌 메모리에 저장
  #pragma unroll
  for (int i = 0; i < WPT_M; i++) {
    #pragma unroll
    for (int j = 0; j < WPT_N; j++) {
      int C_row = row_thread_base + i;
      int C_col = col_thread_base + j;
      if (C_row < M_local && C_col < N) {
        C[C_row * N + C_col] = sum[i][j];
      }
    }
  }
}

// --- 3. 전역 변수 선언 (스트림 및 이벤트 추가) ---

// 디바이스 포인터 배열
static float *a_d[MAX_NUM_GPU];
static float *b_d[MAX_NUM_GPU];
static float *c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];

// --- A, B 복사를 병렬로 처리하기 위한 다중 스트림 및 이벤트 ---
static cudaStream_t streams_compute[MAX_NUM_GPU];
static cudaStream_t streams_copy_A[MAX_NUM_GPU];
static cudaStream_t streams_copy_B[MAX_NUM_GPU];

static cudaEvent_t event_A_ready[MAX_NUM_GPU];
static cudaEvent_t event_B_ready[MAX_NUM_GPU];


// --- 4. matmul 함수 (병렬 복사 적용) ---
void matmul(const float *A, const float *B, float *C, int M, int N, int K) {

  // Launch parallel H2D copies and kernel
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    
    int M_local = Mend[i] - Mbegin[i];
    
    // 1. Stream A: A 복사
    CUDA_CALL(cudaMemcpyAsync(a_d[i], A + Mbegin[i] * K,
                         (M_local) * K * sizeof(float),
                         cudaMemcpyHostToDevice, streams_copy_A[i]));
    // A 복사 완료 이벤트 기록
    CUDA_CALL(cudaEventRecord(event_A_ready[i], streams_copy_A[i]));

    // 2. Stream B: B 복사
    CUDA_CALL(
        cudaMemcpyAsync(b_d[i], B, K * N * sizeof(float), 
                        cudaMemcpyHostToDevice, streams_copy_B[i]));
    // B 복사 완료 이벤트 기록
    CUDA_CALL(cudaEventRecord(event_B_ready[i], streams_copy_B[i]));

    // 3. Compute Stream: A, B 이벤트 대기
    CUDA_CALL(cudaStreamWaitEvent(streams_compute[i], event_A_ready[i], 0));
    CUDA_CALL(cudaStreamWaitEvent(streams_compute[i], event_B_ready[i], 0));
    
    // 4. Compute Stream: A, B가 준비되면 커널 런치
    dim3 blockDim(BLOCK_X, BLOCK_Y, 1); 
    dim3 gridDim((N + BLOCK_N - 1) / BLOCK_N, 
                 (M_local + BLOCK_M - 1) / BLOCK_M, 
                 1);
    matmul_kernel<<<gridDim, blockDim, 0, streams_compute[i]>>>(a_d[i], b_d[i], c_d[i], M_local, N, K);
    
    // 5. Compute Stream: 커널 완료 후 D2H C 복사
    CUDA_CALL(cudaMemcpyAsync(C + Mbegin[i] * N, c_d[i],
                         (M_local) * N * sizeof(float),
                         cudaMemcpyDeviceToHost, streams_compute[i]));
  }

  // Synchronize (Compute Stream만 동기화하면 모든 작업이 완료됨)
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamSynchronize(streams_compute[i]));
  }
}


// --- 5. matmul_initialize 함수 (스트림 및 이벤트 생성) ---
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

  // Allocate device memory AND Create streams/events
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    int M_local = Mend[i] - Mbegin[i];
    
    CUDA_CALL(cudaMalloc(&a_d[i], M_local * K * sizeof(float))); 
    CUDA_CALL(cudaMalloc(&b_d[i], K * N * sizeof(float)));     
    CUDA_CALL(cudaMalloc(&c_d[i], M_local * N * sizeof(float))); 
    
    // 3개의 스트림 생성
    CUDA_CALL(cudaStreamCreate(&streams_compute[i]));
    CUDA_CALL(cudaStreamCreate(&streams_copy_A[i]));
    CUDA_CALL(cudaStreamCreate(&streams_copy_B[i]));

    // 2개의 이벤트 생성
    CUDA_CALL(cudaEventCreate(&event_A_ready[i]));
    CUDA_CALL(cudaEventCreate(&event_B_ready[i]));
  }
}

// --- 6. matmul_finalize 함수 (스트림 및 이벤트 파괴) ---
void matmul_finalize() {
  
  // Free all GPU memory and destroy streams/events
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); 
    CUDA_CALL(cudaFree(a_d[i]));
    CUDA_CALL(cudaFree(b_d[i]));
    CUDA_CALL(cudaFree(c_d[i]));
    
    // 생성한 3개의 스트림 파괴
    CUDA_CALL(cudaStreamDestroy(streams_compute[i]));
    CUDA_CALL(cudaStreamDestroy(streams_copy_A[i]));
    CUDA_CALL(cudaStreamDestroy(streams_copy_B[i]));

    // 생성한 2개의 이벤트 파괴
    CUDA_CALL(cudaEventDestroy(event_A_ready[i]));
    CUDA_CALL(cudaEventDestroy(event_B_ready[i]));
  }
}