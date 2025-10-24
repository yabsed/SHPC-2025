#include "util.h"
#include <omp.h>
#include <stdio.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 32
#endif

static inline int min(int a, int b) { return a < b ? a : b; }

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {
  omp_set_num_threads(num_threads);

  #pragma omp parallel for schedule(dynamic)
  for (int ii = 0; ii < M; ii += BLOCK_SIZE) {
    for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
      for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
        
        int M_end = min(ii + BLOCK_SIZE, M);
        int N_end = min(jj + BLOCK_SIZE, N);
        int K_end = min(kk + BLOCK_SIZE, K);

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