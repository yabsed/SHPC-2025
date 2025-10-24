#include "util.h"
#include <omp.h>
#include <stdio.h>

// 이 값을 바꿔가며 컴파일하여 실험을 진행합니다.
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 32
#endif

// min 함수
static inline int min(int a, int b) { return a < b ? a : b; }

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {
  omp_set_num_threads(num_threads);

  // 6중 루프를 사용한 기본적인 블록 행렬 곱셈
  // 외부 3개 루프는 블록을 순회하고, 내부 3개 루프는 블록 내에서 계산을 수행합니다.
  // 병렬화는 가장 바깥 루프에 적용하여 스레드들이 서로 다른 C의 블록을 계산하도록 합니다.
  #pragma omp parallel for schedule(dynamic)
  for (int ii = 0; ii < M; ii += BLOCK_SIZE) {
    for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
      for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
        
        // 현재 블록의 실제 경계를 계산합니다 (행렬 끝부분 처리).
        int M_end = min(ii + BLOCK_SIZE, M);
        int N_end = min(jj + BLOCK_SIZE, N);
        int K_end = min(kk + BLOCK_SIZE, K);

        // 블록 내에서의 곱셈 (ikj 순서로 캐시 효율성 증대)
        for (int i = ii; i < M_end; ++i) {
          for (int k = kk; k < K_end; ++k) {
            float a_val = A[i * K + k];
            for (int j = jj; j < N_end; ++j) {
              C[i * N + j] += a_val * B[k * N + j];
            }
          }
        }
      }
    }
  }
}