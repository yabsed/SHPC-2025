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

/**
 * A 행렬의 (M_dim x K_dim) 블록을 packed_A 버퍼로 패킹합니다.
 * 마이크로 커널이 A의 열벡터에 효율적으로 접근할 수 있도록 데이터를 재배치합니다.
 * (A[i*K+k], A[(i+1)*K+k], ... 순서로 접근하는 것을 메모리상에서 순차적이 되도록 함)
 */
static void pack_A_panel(const float* A, float* packed_A, int M_dim, int K_dim, int K_lda) {
    int pack_idx = 0;
    // MR 크기의 스트립 단위로 A의 행을 순회
    for (int i = 0; i < M_dim; i += MR) {
        const int M_strip_end = (i + MR < M_dim) ? i + MR : M_dim;
        // 열 우선 순회
        for (int k = 0; k < K_dim; ++k) {
            // 스트립 내의 행을 복사
            for (int i_inner = i; i_inner < M_strip_end; ++i_inner) {
                packed_A[pack_idx++] = A[i_inner * K_lda + k];
            }
            // M_dim이 MR의 배수가 아닐 경우, 남은 공간을 0으로 패딩
            for (int i_pad = M_strip_end; i_pad < i + MR; ++i_pad) {
                packed_A[pack_idx++] = 0.0f;
            }
        }
    }
}

/**
 * B 행렬의 (K_dim x N_dim) 블록을 packed_B 버퍼로 패킹합니다.
 * 단순히 해당 블록을 연속적인 메모리 공간(row-major)으로 복사합니다.
 */
static void pack_B_panel(const float* B, float* packed_B, int K_dim, int N_dim, int N_lda) {
    for (int k = 0; k < K_dim; ++k) {
        memcpy(packed_B + k * N_dim, B + k * N_lda, N_dim * sizeof(float));
    }
}


/**
 * 4x8 마이크로 커널 (레지스터 블로킹)
 * 패킹된 A와 B를 사용하여 C의 4x8 블록을 계산합니다.
 */
static void micro_kernel_4x8(int K, const float *A, const float *B, float *C, int ldb_packed, int ldc, int kk) {
    __m256 c_regs[MR];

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
        __m256 b_vec = _mm256_loadu_ps(b_ptr);

        // 패킹된 A 덕분에 메모리 접근이 순차적으로 이루어짐
        __m256 a0_br = _mm256_set1_ps(a_ptr[0]);
        __m256 a1_br = _mm256_set1_ps(a_ptr[1]);
        __m256 a2_br = _mm256_set1_ps(a_ptr[2]);
        __m256 a3_br = _mm256_set1_ps(a_ptr[3]);

        c_regs[0] = _mm256_fmadd_ps(a0_br, b_vec, c_regs[0]);
        c_regs[1] = _mm256_fmadd_ps(a1_br, b_vec, c_regs[1]);
        c_regs[2] = _mm256_fmadd_ps(a2_br, b_vec, c_regs[2]);
        c_regs[3] = _mm256_fmadd_ps(a3_br, b_vec, c_regs[3]);
        
        // 패킹된 데이터에 맞춰 포인터 이동
        a_ptr += MR;       // A 포인터는 MR만큼 이동
        b_ptr += ldb_packed; // B 포인터는 패킹된 B 블록의 폭만큼 이동
    }

    for (int i = 0; i < MR; ++i) {
        _mm256_storeu_ps(&C[i * ldc], c_regs[i]);
    }
}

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

    // 스레드별로 패킹에 사용할 버퍼를 한 번만 할당 (AVX 연산을 위해 32바이트 정렬)
    float *packed_A = (float *)_mm_malloc(BLOCK_SIZE * BLOCK_SIZE * sizeof(float), 32);
    float *packed_B = (float *)_mm_malloc(BLOCK_SIZE * BLOCK_SIZE * sizeof(float), 32);
    if (!packed_A || !packed_B) {
        fprintf(stderr, "Failed to allocate packed buffers\n");
        return NULL;
    }

    for (int ii = rank * BLOCK_SIZE; ii < M; ii += num_threads * BLOCK_SIZE) {
        const int i_end = ii + BLOCK_SIZE < M ? ii + BLOCK_SIZE : M;
        const int M_block_dim = i_end - ii;

        for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
            const int k_end = kk + BLOCK_SIZE < K ? kk + BLOCK_SIZE : K;
            const int K_block_dim = k_end - kk;

            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                const int j_end = jj + BLOCK_SIZE < N ? jj + BLOCK_SIZE : N;
                const int N_block_dim = j_end - jj;

                // A와 B의 현재 블록을 연속된 메모리 공간으로 패킹
                pack_A_panel(&A[ii * K + kk], packed_A, M_block_dim, K_block_dim, K);
                pack_B_panel(&B[kk * N + jj], packed_B, K_block_dim, N_block_dim, N);

                int i = 0;
                // 패킹된 데이터를 사용하여 주 계산 수행
                for (; i + MR - 1 < M_block_dim; i += MR) {
                    int j = 0;
                    for (; j + NR - 1 < N_block_dim; j += NR) {
                        micro_kernel_4x8(K_block_dim,
                                         &packed_A[i * K_block_dim],      // 패킹된 A의 현재 위치
                                         &packed_B[j],                  // 패킹된 B의 현재 위치
                                         &C[(ii + i) * N + (jj + j)],
                                         N_block_dim,                     // 패킹된 B의 ldb
                                         N,                               // C의 ldc
                                         kk);
                    }
                     // N이 8의 배수가 아닐 경우 나머지 열 처리 (원본 행렬 사용)
                    for (; j < N_block_dim; ++j) {
                        float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
                        for (int k = 0; k < K_block_dim; ++k) {
                            float b_val = B[(kk+k) * N + (jj+j)];
                            sum0 += A[(ii+i+0) * K + (kk+k)] * b_val;
                            sum1 += A[(ii+i+1) * K + (kk+k)] * b_val;
                            sum2 += A[(ii+i+2) * K + (kk+k)] * b_val;
                            sum3 += A[(ii+i+3) * K + (kk+k)] * b_val;
                        }
                        if (kk == 0) {
                            C[(ii+i+0)*N+(jj+j)] = sum0; C[(ii+i+1)*N+(jj+j)] = sum1;
                            C[(ii+i+2)*N+(jj+j)] = sum2; C[(ii+i+3)*N+(jj+j)] = sum3;
                        } else {
                            C[(ii+i+0)*N+(jj+j)] += sum0; C[(ii+i+1)*N+(jj+j)] += sum1;
                            C[(ii+i+2)*N+(jj+j)] += sum2; C[(ii+i+3)*N+(jj+j)] += sum3;
                        }
                    }
                }

                // M이 4의 배수가 아닐 경우 나머지 행 처리 (원본 행렬 사용)
                for (; i < M_block_dim; ++i) {
                    for (int j = 0; j < N_block_dim; ++j) {
                        float sum = 0;
                        for (int k = 0; k < K_block_dim; ++k) {
                            sum += A[(ii + i) * K + (kk + k)] * B[(kk + k) * N + (jj + j)];
                        }
                        if (kk == 0) C[(ii + i) * N + (jj + j)] = sum;
                        else C[(ii + i) * N + (jj + j)] += sum;
                    }
                }
            }
        }
    }

    _mm_free(packed_A);
    _mm_free(packed_B);
    return NULL;
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {

    if (num_threads > 256) {
        fprintf(stderr, "num_threads must be <= 256\n");
        exit(EXIT_FAILURE);
    }

    // C 행렬 초기화 (필요시)
    // memset(C, 0, M * N * sizeof(float));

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