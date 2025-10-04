#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h> 

#define BLOCK_SIZE 128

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

// The original horizontal sum function, which is correct and needed.
static inline float hsum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

static void *matmul_kernel(void *arg) {
    struct thread_arg *input = (struct thread_arg *)arg;
    const float *A = (*input).A;
    const float *B_t = (*input).B;
    float *C = (*input).C;
    int M = (*input).M;
    int N = (*input).N;
    int K = (*input).K;
    int num_threads = (*input).num_threads;
    int rank = (*input).rank;

    // Use the original, correct i-j-k loop order for blocking.
    for (int ii = rank * BLOCK_SIZE; ii < M; ii += num_threads * BLOCK_SIZE) {
        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
            for (int kk = 0; kk < K; kk += BLOCK_SIZE) {

                const int i_end = ii + BLOCK_SIZE < M ? ii + BLOCK_SIZE : M;
                const int j_end = jj + BLOCK_SIZE < N ? jj + BLOCK_SIZE : N;
                const int k_end = kk + BLOCK_SIZE < K ? kk + BLOCK_SIZE : K;

                int i = ii;
                // Process 4 rows at a time for better data reuse of B_t
                for (; i + 3 < i_end; i += 4) {
                    for (int j = jj; j < j_end; ++j) {
                        
                        // Vector accumulators for 4 dot products
                        __m256 sum_vec0 = _mm256_setzero_ps();
                        __m256 sum_vec1 = _mm256_setzero_ps();
                        __m256 sum_vec2 = _mm256_setzero_ps();
                        __m256 sum_vec3 = _mm256_setzero_ps();

                        const float *b_col = &B_t[j * K];

                        // K loop vectorized
                        int k = kk;
                        for (; k + 7 < k_end; k += 8) {
                            __m256 b_vec = _mm256_loadu_ps(b_col + k);

                            __m256 a_vec0 = _mm256_loadu_ps(&A[(i + 0) * K + k]);
                            sum_vec0 = _mm256_fmadd_ps(a_vec0, b_vec, sum_vec0);
                            
                            __m256 a_vec1 = _mm256_loadu_ps(&A[(i + 1) * K + k]);
                            sum_vec1 = _mm256_fmadd_ps(a_vec1, b_vec, sum_vec1);
                            
                            __m256 a_vec2 = _mm256_loadu_ps(&A[(i + 2) * K + k]);
                            sum_vec2 = _mm256_fmadd_ps(a_vec2, b_vec, sum_vec2);
                            
                            __m256 a_vec3 = _mm256_loadu_ps(&A[(i + 3) * K + k]);
                            sum_vec3 = _mm256_fmadd_ps(a_vec3, b_vec, sum_vec3);
                        }

                        // Horizontal sum of accumulators
                        float sum0 = hsum_avx(sum_vec0);
                        float sum1 = hsum_avx(sum_vec1);
                        float sum2 = hsum_avx(sum_vec2);
                        float sum3 = hsum_avx(sum_vec3);

                        // Handle scalar remainder for k loop
                        for (; k < k_end; ++k) {
                            float b_val = b_col[k];
                            sum0 += A[(i + 0) * K + k] * b_val;
                            sum1 += A[(i + 1) * K + k] * b_val;
                            sum2 += A[(i + 2) * K + k] * b_val;
                            sum3 += A[(i + 3) * K + k] * b_val;
                        }
                        
                        // Accumulate results into C matrix
                        if (kk == 0) {
                            C[(i + 0) * N + j] = sum0;
                            C[(i + 1) * N + j] = sum1;
                            C[(i + 2) * N + j] = sum2;
                            C[(i + 3) * N + j] = sum3;
                        } else {
                            C[(i + 0) * N + j] += sum0;
                            C[(i + 1) * N + j] += sum1;
                            C[(i + 2) * N + j] += sum2;
                            C[(i + 3) * N + j] += sum3;
                        }
                    }
                }

                // Handle remaining rows (if M is not a multiple of 4) using the original scalar code
                for (; i < i_end; ++i) {
                    for (int j = jj; j < j_end; ++j) {
                        const float *a_row = &A[i * K];
                        const float *b_column = &B_t[j * K];

                        __m256 sum_vec = _mm256_setzero_ps();
                        int k = kk;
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


static inline void transpose_8x8_avx(float *B_t, const float *B, int N, int K) {
  
    // 8개의 행을 8개의 YMM 레지스터로 로드
    __m256 row0 = _mm256_loadu_ps(&B[0 * N]);
    __m256 row1 = _mm256_loadu_ps(&B[1 * N]);
    __m256 row2 = _mm256_loadu_ps(&B[2 * N]);
    __m256 row3 = _mm256_loadu_ps(&B[3 * N]);
    __m256 row4 = _mm256_loadu_ps(&B[4 * N]);
    __m256 row5 = _mm256_loadu_ps(&B[5 * N]);
    __m256 row6 = _mm256_loadu_ps(&B[6 * N]);
    __m256 row7 = _mm256_loadu_ps(&B[7 * N]);

    __m256 __t0, __t1, __t2, __t3, __t4, __t5, __t6, __t7;
    __m256 __tt0, __tt1, __tt2, __tt3, __tt4, __tt5, __tt6, __tt7;

    // Level 1: 2x2 블록 단위 전치 (unpack)
    __t0 = _mm256_unpacklo_ps(row0, row1);
    __t1 = _mm256_unpackhi_ps(row0, row1);
    __t2 = _mm256_unpacklo_ps(row2, row3);
    __t3 = _mm256_unpackhi_ps(row2, row3);
    __t4 = _mm256_unpacklo_ps(row4, row5);
    __t5 = _mm256_unpackhi_ps(row4, row5);
    __t6 = _mm256_unpacklo_ps(row6, row7);
    __t7 = _mm256_unpackhi_ps(row6, row7);

    // Level 2: 4x4 블록 단위 전치 (shuffle)
    __tt0 = _mm256_shuffle_ps(__t0,__t2,_MM_SHUFFLE(1,0,1,0));
    __tt1 = _mm256_shuffle_ps(__t0,__t2,_MM_SHUFFLE(3,2,3,2));
    __tt2 = _mm256_shuffle_ps(__t1,__t3,_MM_SHUFFLE(1,0,1,0));
    __tt3 = _mm256_shuffle_ps(__t1,__t3,_MM_SHUFFLE(3,2,3,2));
    __tt4 = _mm256_shuffle_ps(__t4,__t6,_MM_SHUFFLE(1,0,1,0));
    __tt5 = _mm256_shuffle_ps(__t4,__t6,_MM_SHUFFLE(3,2,3,2));
    __tt6 = _mm256_shuffle_ps(__t5,__t7,_MM_SHUFFLE(1,0,1,0));
    __tt7 = _mm256_shuffle_ps(__t5,__t7,_MM_SHUFFLE(3,2,3,2));

    // Level 3: 8x8 블록 단위 전치 (permute)
    row0 = _mm256_permute2f128_ps(__tt0, __tt4, 0x20);
    row1 = _mm256_permute2f128_ps(__tt1, __tt5, 0x20);
    row2 = _mm256_permute2f128_ps(__tt2, __tt6, 0x20);
    row3 = _mm256_permute2f128_ps(__tt3, __tt7, 0x20);
    row4 = _mm256_permute2f128_ps(__tt0, __tt4, 0x31);
    row5 = _mm256_permute2f128_ps(__tt1, __tt5, 0x31);
    row6 = _mm256_permute2f128_ps(__tt2, __tt6, 0x31);
    row7 = _mm256_permute2f128_ps(__tt3, __tt7, 0x31);

    // 전치된 8개의 레지스터(이제 열 데이터)를 B_t에 순차적으로 저장
    _mm256_storeu_ps(&B_t[0 * K], row0);
    _mm256_storeu_ps(&B_t[1 * K], row1);
    _mm256_storeu_ps(&B_t[2 * K], row2);
    _mm256_storeu_ps(&B_t[3 * K], row3);
    _mm256_storeu_ps(&B_t[4 * K], row4);
    _mm256_storeu_ps(&B_t[5 * K], row5);
    _mm256_storeu_ps(&B_t[6 * K], row6);
    _mm256_storeu_ps(&B_t[7 * K], row7);
}

void transpose_B_avx(float *B_t, const float *B, int N, int K) {

    // 8x8 블록으로 나누어 떨어지는 주 영역을 AVX로 처리
    for (int k = 0; k < K - (K % 8); k += 8) {
        for (int j = 0; j < N - (N % 8); j += 8) {
            transpose_8x8_avx(&B_t[j * K + k], &B[k * N + j], N, K);
        }
    }
    
    // 나머지 부분(Fringe)은 원래의 스칼라 방식으로 처리
    // 1. 오른쪽 나머지 열 처리
    for (int k = 0; k < K; ++k) {
        for (int j = N - (N % 8); j < N; ++j) {
            B_t[j * K + k] = B[k * N + j];
        }
    }

    // 2. 아래쪽 나머지 행 처리
    for (int k = K - (K % 8); k < K; ++k) {
        // 오른쪽 나머지 열과 겹치지 않도록 N의 처리된 부분까지만 루프
        for (int j = 0; j < N - (N % 8); ++j) {
            B_t[j * K + k] = B[k * N + j];
        }
    }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {


    float *B_t = (float *)malloc((size_t)N * K * sizeof(float));
    if (B_t == NULL) {
        fprintf(stderr, "Failed to allocate memory for transposed matrix\n");
        exit(EXIT_FAILURE);
    }
    transpose_B_avx(B_t, B, N, K);

    if (num_threads > 256) {
        fprintf(stderr, "num_threads must be <= 256\n");
        exit(EXIT_FAILURE);
    }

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