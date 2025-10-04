#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h> 

#define BLOCK_SIZE 128

struct thread_arg {
  const float *A;
  const float *B_t;
  float *C;
  int M;
  int N;
  int K;
  int num_threads;
  int rank;
} args[256];
static pthread_t threads[256];


static void *matmul_kernel_simd(void *arg) {
  struct thread_arg *input = (struct thread_arg *)arg;
  const float *A = (*input).A;
  const float *B_t = (*input).B_t;
  float *C = (*input).C;
  int M = (*input).M;
  int N = (*input).N;
  int K = (*input).K;
  int num_threads = (*input).num_threads;
  int rank = (*input).rank;


  for (int ii = rank * BLOCK_SIZE; ii < M; ii += num_threads * BLOCK_SIZE) {
    for (int jj = 0; jj < N; jj += BLOCK_SIZE) {

      // Box => [ii, ii+Box), [jj, jj+Box)

      for (int kk = 0; kk < K; kk += BLOCK_SIZE) {

        // Inner Product => [kk, kk+Box)

        for (int i = ii; i < ii + BLOCK_SIZE && i < M; ++i) {

          // Cache A[i][kk,kk+Box) 
          const float *a_row = &A[i * K];

          for (int j = jj; j < jj + BLOCK_SIZE && j < N; ++j) {

            // Cache B^T[j][kk,kk+Box) 
            const float *b_column = &B_t[j * K];

            int k = kk;
            int k_end = kk + BLOCK_SIZE < K ? kk + BLOCK_SIZE : K;

            __m256 sum_vec = _mm256_setzero_ps();

            for (; k + 7 < k_end; k += 8) {
              __m256 a_vec = _mm256_loadu_ps(a_row + k);
              __m256 b_vec = _mm256_loadu_ps(b_column + k);

              sum_vec = _mm256_fmadd_ps(a_vec, b_vec, sum_vec);
            }

            float partial_sum[8];
            _mm256_storeu_ps(partial_sum, sum_vec);
            float scalar_sum = partial_sum[0] + partial_sum[1] + partial_sum[2] + partial_sum[3] +
                               partial_sum[4] + partial_sum[5] + partial_sum[6] + partial_sum[7];

            for (; k < k_end; ++k) {
              scalar_sum += a_row[k] * b_column[k];
            }

            C[i * N + j] += scalar_sum;
          }
        }
      }
    }
  }
  return NULL;
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {

  if (num_threads > 256) {
    fprintf(stderr, "num_threads must be <= 256\n");
    exit(EXIT_FAILURE);
  }

  float *B_t = (float *)malloc(N * K * sizeof(float));
  if (B_t == NULL) {
      fprintf(stderr, "Failed to allocate memory for transposed matrix\n");
      exit(EXIT_FAILURE);
  }
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < N; ++j) {
      B_t[j * K + k] = B[k * N + j];
    }
  }
  
  memset(C, 0, (size_t)M * N * sizeof(float));

  int err;
  for (int t = 0; t < num_threads; ++t) {
    args[t].A = A;
    args[t].B_t = B_t;
    args[t].C = C;
    args[t].M = M;
    args[t].N = N;
    args[t].K = K;
    args[t].num_threads = num_threads;
    args[t].rank = t;
    
    err = pthread_create(&threads[t], NULL, matmul_kernel_simd, (void *)&args[t]);
    if (err) {
      printf("pthread_create(%d) failed with err %d\n", t, err);
      exit(EXIT_FAILURE);
    }
  }

  for (int t = 0; t < num_threads; ++t) {
    err = pthread_join(threads[t], NULL);
    if (err) {
      printf("pthread_join(%d) failed with err %d\n", t, err);
      exit(EXIT_FAILURE);
    }
  }

  free(B_t);
}