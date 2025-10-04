#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define BLOCK_SIZE 32

struct thread_arg {
  const float *A;
  const float *B;
  float *C;
  int M;
  int N;
  int K;
  int num_threads;
  int rank; /* id of this thread */
} args[256];
static pthread_t threads[256];

static void *matmul_kernel(void *arg) {
  struct thread_arg *input = (struct thread_arg *)arg;
  const float *A = (*input).A;
  const float *B = (*input).B;
  float *C = (*input).C;
  int M = (*input).M;
  int N = (*input).N;
  int K = (*input).K;
  int num_threads = (*input).num_threads;
  int rank = (*input).rank;

  /*
  TODO: FILL IN HERE
  */
  for (int ii = rank * BLOCK_SIZE; ii < M; ii += num_threads * BLOCK_SIZE) {
        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
            for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
                
                // 실제 계산이 일어나는 블록 내부 루프
                for (int i = ii; i < ii + BLOCK_SIZE && i < M; ++i) {
                    for (int j = jj; j < jj + BLOCK_SIZE && j < N; ++j) {
                        // C[i][j] 값을 미리 레지스터에 로드하여 접근 최소화
                        float sum = (kk == 0) ? 0.0f : C[i * N + j];
                        for (int k = kk; k < kk + BLOCK_SIZE && k < K; ++k) {
                            sum += A[i * K + k] * B[j * K + k];
                        }
                        C[i * N + j] = sum;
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

  // ====================== 

  float *B_t = (float *)malloc(N * K * sizeof(float));

  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < N; ++j) {
      B_t[j * K + k] = B[k * N + j];
    }
  }
  // ======================

  int err;
  for (int t = 0; t < num_threads; ++t) {
    args[t].A = A, args[t].B = B_t, args[t].C = C, args[t].M = M, args[t].N = N,
    args[t].K = K, args[t].num_threads = num_threads, args[t].rank = t;
    err = pthread_create(&threads[t], NULL, matmul_kernel, (void *)&args[t]);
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
