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

static inline float hsum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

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
      for (int kk = 0; kk < K; kk += BLOCK_SIZE) {

        const int i_end = ii + BLOCK_SIZE < M ? ii + BLOCK_SIZE : M;
        for (int i = ii; i < i_end; ++i) {

          

          const int j_end = jj + BLOCK_SIZE < N ? jj + BLOCK_SIZE : N;
          for (int j = jj; j < j_end; ++j) {

            const float *a_row = &A[i * K];
            const float *b_column = &B_t[j * K];

            int k_end = kk + BLOCK_SIZE < K ? kk + BLOCK_SIZE : K;
            int k = kk;
            __m256 sum_vec = _mm256_setzero_ps();

            for (; k + 7 < k_end; k += 8) {
              __m256 a_vec = _mm256_loadu_ps(a_row + k);
              __m256 b_vec = _mm256_loadu_ps(b_column + k);
              sum_vec = _mm256_fmadd_ps(a_vec, b_vec, sum_vec);
            }

            float sum = hsum_avx(sum_vec);

            for (; k < k_end; ++k) {
              sum += a_row[k] * b_column[k];
            }

            if (kk == 0) {
              C[i * N + j] = sum;
            } else {
              C[i * N + j] += sum;
            }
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
  
  // memset(C, 0, (size_t)M * N * sizeof(float));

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