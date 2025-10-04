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

// The original horizontal sum function, which is correct and needed.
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

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {

    if (num_threads > 256) {
        fprintf(stderr, "num_threads must be <= 256\n");
        exit(EXIT_FAILURE);
    }

    float *B_t = (float *)malloc((size_t)N * K * sizeof(float));
    if (B_t == NULL) {
        fprintf(stderr, "Failed to allocate memory for transposed matrix\n");
        exit(EXIT_FAILURE);
    }
    // Transpose B to B_t for cache-friendly access
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            B_t[j * K + k] = B[k * N + j];
        }
    }
    
    // C must be initialized to 0 for the if(kk==0) logic to work across threads,
    // but the logic inside the kernel handles initialization, so memset is not strictly needed here.
    // It's good practice to zero it out anyway to avoid uninitialized reads.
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