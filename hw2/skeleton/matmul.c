#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h> 

#define BLOCK_SIZE 128
#define MR 4 // 마이크로 커널의 행 크기 (i 방향)
#define NR 8 // 마이크로 커널의 열 크기 (j 방향)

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

// 수평 합산 함수는 나머지 부분 처리에 필요하므로 유지합니다.
static inline float hsum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

/**
 * 4x8 마이크로 커널 (레지스터 블로킹)
 * C의 4x8 블록을 A의 열과 B의 행을 이용한 외적(Outer Product)의 합으로 계산합니다.
 * C_4x8 += A_col(k)_4x1 * B_row(k)_1x8
 */
static void micro_kernel_4x8(int K, const float *A, const float *B, float *C, int lda, int ldb, int ldc, int kk) {
    __m256 c_regs[MR]; // 4개의 벡터 레지스터가 C의 4x8 블록의 각 행을 담당

    // kk가 0이면 C 블록을 0으로 초기화, 아니면 기존 값을 로드하여 누적
    if (kk == 0) {
        for (int i = 0; i < MR; ++i) {
            c_regs[i] = _mm256_setzero_ps();
        }
    } else {
        for (int i = 0; i < MR; ++i) {
            c_regs[i] = _mm256_loadu_ps(&C[i * ldc]);
        }
    }

    const float *a_ptr = A;
    const float *b_ptr = B;

    for (int k = 0; k < K; ++k) {
        // 1. B로부터 1x8 벡터 로드 (B의 k번째 행)
        __m256 b_vec = _mm256_loadu_ps(b_ptr);

        // 2. A로부터 4x1 스칼라 로드 (A의 k번째 열) 및 브로드캐스트
        __m256 a0_br = _mm256_set1_ps(a_ptr[0 * lda]);
        __m256 a1_br = _mm256_set1_ps(a_ptr[1 * lda]);
        __m256 a2_br = _mm256_set1_ps(a_ptr[2 * lda]);
        __m256 a3_br = _mm256_set1_ps(a_ptr[3 * lda]);

        // 3. FMA 연산으로 4개의 C 레지스터 동시 업데이트
        c_regs[0] = _mm256_fmadd_ps(a0_br, b_vec, c_regs[0]);
        c_regs[1] = _mm256_fmadd_ps(a1_br, b_vec, c_regs[1]);
        c_regs[2] = _mm256_fmadd_ps(a2_br, b_vec, c_regs[2]);
        c_regs[3] = _mm256_fmadd_ps(a3_br, b_vec, c_regs[3]);
        
        a_ptr++; // A 포인터를 다음 열로 이동
        b_ptr += ldb; // B 포인터를 다음 행으로 이동
    }

    // 계산된 4x8 블록을 C 행렬에 저장
    for (int i = 0; i < MR; ++i) {
        _mm256_storeu_ps(&C[i * ldc], c_regs[i]);
    }
}

static void *matmul_kernel(void *arg) {
    struct thread_arg *input = (struct thread_arg *)arg;
    const float *A = (*input).A;
    const float *B = (*input).B; // 전치되지 않은 B
    float *C = (*input).C;
    int M = (*input).M;
    int N = (*input).N;
    int K = (*input).K;
    int num_threads = (*input).num_threads;
    int rank = (*input).rank;

    // i-j-k 루프 순서를 유지하며 블로킹 수행
    for (int ii = rank * BLOCK_SIZE; ii < M; ii += num_threads * BLOCK_SIZE) {
        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
            for (int kk = 0; kk < K; kk += BLOCK_SIZE) {

                const int i_end = ii + BLOCK_SIZE < M ? ii + BLOCK_SIZE : M;
                const int j_end = jj + BLOCK_SIZE < N ? jj + BLOCK_SIZE : N;
                const int k_end = kk + BLOCK_SIZE < K ? kk + BLOCK_SIZE : K;

                int i = ii;
                // 4x8 마이크로 커널을 사용하여 주 계산 수행
                for (; i + MR - 1 < i_end; i += MR) {
                    int j = jj;
                    for (; j + NR - 1 < j_end; j += NR) {
                        micro_kernel_4x8(k_end - kk, &A[i * K + kk], &B[kk * N + j], &C[i * N + j], K, N, N, kk);
                    }
                     // N이 8의 배수가 아닐 경우 나머지 열 처리 (기존 스칼라 방식 활용)
                    for (; j < j_end; ++j) {
                        float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
                        for (int k = kk; k < k_end; ++k) {
                            float b_val = B[k * N + j];
                            sum0 += A[(i+0) * K + k] * b_val;
                            sum1 += A[(i+1) * K + k] * b_val;
                            sum2 += A[(i+2) * K + k] * b_val;
                            sum3 += A[(i+3) * K + k] * b_val;
                        }
                        if (kk == 0) {
                            C[(i+0)*N+j] = sum0; C[(i+1)*N+j] = sum1;
                            C[(i+2)*N+j] = sum2; C[(i+3)*N+j] = sum3;
                        } else {
                            C[(i+0)*N+j] += sum0; C[(i+1)*N+j] += sum1;
                            C[(i+2)*N+j] += sum2; C[(i+3)*N+j] += sum3;
                        }
                    }
                }

                // M이 4의 배수가 아닐 경우 나머지 행 처리 (기존 스칼라 방식 활용)
                for (; i < i_end; ++i) {
                    for (int j = jj; j < j_end; ++j) {
                        float sum = 0;
                        for (int k = kk; k < k_end; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        if (kk == 0) C[i * N + j] = sum;
                        else C[i * N + j] += sum;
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

  int err;
  for (int t = 0; t < num_threads; ++t) {
    args[t].A = A, args[t].B = B, args[t].C = C, args[t].M = M, args[t].N = N,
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
}