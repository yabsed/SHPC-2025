#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

// --- 1. 커널 파라미터 정의 (128x64 C-Tile) ---

// K 방향 타일링 (Warp 크기)
#define TILE_DIM 32 

// --- C-Tile Block Dimensions ---
// C-Tile의 M(행) 방향 크기
#define BLOCK_M 128
// C-Tile의 N(열) 방향 크기
#define BLOCK_N 64

// --- Work-per-thread (Register block) ---
// 한 스레드가 맡을 M(행) 방향 C 값 개수
#define WPT_M 8
// 한 스레드가 맡을 N(열) 방향 C 값 개수
#define WPT_N 2

// --- Block Shape (512 Threads) ---
// blockDim.x
#define BLOCK_X 32
// blockDim.y
#define BLOCK_Y 16 // 32 * 16 = 512 threads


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

// --- 2. 하드웨어 한계 커널 (128x64 C-Tile, 512 스레드, AI: 85.3) ---
__global__ void matmul_kernel(float *A, float *B, float *C, int M_local, int N,
                              int K) {
  
  // sA: 128x32, sB: 32x64
  __shared__ float sA[BLOCK_M][TILE_DIM]; // 128x32
  __shared__ float sB[TILE_DIM][BLOCK_N]; // 32x64

  int tx = threadIdx.x; // 0..31
  int ty = threadIdx.y; // 0..15

  // C 매트릭스의 블록 기준 좌표
  int col_base = blockIdx.x * BLOCK_N;
  int row_base = blockIdx.y * BLOCK_M;

  // C 매트릭스의 스레드 기준 좌표
  int col_thread_base = col_base + tx * WPT_N; // tx * 2
  int row_thread_base = row_base + ty * WPT_M; // ty * 8

  // 스레드가 계산할 C 값 (8x2 = 16개 레지스터)
  float sum[WPT_M][WPT_N] = {{0.0f}};

  // K 방향으로 타일 이동
  for (int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t) {
    
    // --- sA 로드 (128x32) ---
    // 512 스레드가 4096개 로드 (스레드당 8개)
    #pragma unroll
    for (int i = 0; i < WPT_M; i++) { // i = 0..7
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

    // --- sB 로드 (32x64) ---
    // 512 스레드가 2048개 로드 (스레드당 4개)
    #pragma unroll
    for (int i = 0; i < 2; i++) { // 2 = 32 / 16 (ty)
      #pragma unroll
      for (int j = 0; j < 2; j++) { // 2 = 64 / 32 (tx)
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

    // --- 연산 (8x2 레지스터 블록) ---
    for (int k = 0; k < TILE_DIM; ++k) {
      #pragma unroll
      for (int i = 0; i < WPT_M; i++) { // i = 0..7
        #pragma unroll
        for (int j = 0; j < WPT_N; j++) { // j = 0..1
          sum[i][j] += sA[ty * WPT_M + i][k] * sB[k][tx * WPT_N + j];
        }
      }
    }

    __syncthreads(); 
  }

  // --- C 글로벌 메모리에 저장 ---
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
    
    // 블록 차원: (32, 16) -> 512 threads
    dim3 blockDim(BLOCK_X, BLOCK_Y, 1); 
    
    // 그리드 차원 변경: (N+63)/64, (M_local+127)/128
    dim3 gridDim((N + BLOCK_N - 1) / BLOCK_N, 
                 (M_local + BLOCK_M - 1) / BLOCK_M, 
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