#include "util.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h> // For malloc, free, rand, srand, rand_r
#include <string.h> // For memcpy
#include <time.h>   // For time()

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 32
#endif

static inline int min(int a, int b) { return a < b ? a : b; }

// (ii, jj) 블록 쌍을 저장하기 위한 구조체
typedef struct {
    int ii;
    int jj;
} BlockPair;

// BlockPair 배열을 셔플하는 함수 (Fisher-Yates)
static void shuffle_pairs(BlockPair *array, int n) {
    if (n <= 1) return;
    for (int i = 0; i < n - 1; i++) {
        // (i)와 (n-1) 사이의 랜덤 인덱스 j 선택
        int j = i + rand() / (RAND_MAX / (n - i) + 1);
        // array[i]와 array[j] 교환
        BlockPair temp = array[i];
        array[i] = array[j];
        array[j] = temp;
    }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {
    omp_set_num_threads(num_threads);

    // (ii, jj) 페어 셔플을 위해 메인 스레드에서 RNG 시드 설정
    srand(time(NULL)); 

    // 1. 블록 개수 계산
    int num_M_blocks = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int num_N_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int num_K_blocks = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int total_pairs = num_M_blocks * num_N_blocks;

    // 작업이 없는 경우 조기 종료
    if (total_pairs == 0 || num_K_blocks == 0) return;

    // 2. (ii, jj) 블록 페어 리스트 생성 및 채우기
    BlockPair *pairs = (BlockPair *)malloc(total_pairs * sizeof(BlockPair));
    if (pairs == NULL) { 
        perror("Failed to allocate memory for pairs"); 
        return; 
    }
    
    int pair_idx = 0;
    for (int ii = 0; ii < M; ii += BLOCK_SIZE) {
        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
            pairs[pair_idx].ii = ii;
            pairs[pair_idx].jj = jj;
            pair_idx++;
        }
    }
    
    // 3. (ii, jj) 페어 리스트 셔플 (랜덤 순서)
    shuffle_pairs(pairs, total_pairs);

    // 4. (kk) 인덱스 리스트 (템플릿) 생성
    int *k_indices = (int *)malloc(num_K_blocks * sizeof(int));
    if (k_indices == NULL) { 
        perror("Failed to allocate memory for k_indices"); 
        free(pairs); 
        return; 
    }
    
    int k_idx = 0;
    for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
        k_indices[k_idx++] = kk;
    }

    // 5. 병렬 영역 시작
    #pragma omp parallel
    {
        // 각 스레드는 스레드 안전(thread-safe)한 rand_r을 위한 고유 시드 가짐
        unsigned int thread_seed = (unsigned int)time(NULL) ^ (unsigned int)omp_get_thread_num();
        
        // 각 스레드는 (kk) 인덱스의 개인화된(private) 셔플 복사본을 가짐
        int *private_k_indices = (int *)malloc(num_K_blocks * sizeof(int));
        
        if (private_k_indices) { // 메모리 할당 확인
            memcpy(private_k_indices, k_indices, num_K_blocks * sizeof(int));

            // rand_r을 사용하여 스레드 안전하게 private_k_indices 셔플
            if (num_K_blocks > 1) {
                for (int i = 0; i < num_K_blocks - 1; i++) {
                    int j = i + rand_r(&thread_seed) / (RAND_MAX / (num_K_blocks - i) + 1);
                    int temp = private_k_indices[i];
                    private_k_indices[i] = private_k_indices[j];
                    private_k_indices[j] = temp;
                }
            }
        
            // 6. 셔플된 (ii, jj) 페어 리스트에 대해 병렬 루프 실행
            //    (schedule(dynamic)은 스레드가 작업을 동적으로 가져가도록 함)
            #pragma omp for schedule(dynamic)
            for (int p_idx = 0; p_idx < total_pairs; ++p_idx) {
                int ii = pairs[p_idx].ii;
                int jj = pairs[p_idx].jj;

                // 7. 스레드 개인의 셔플된 (kk) 인덱스 리스트 순회
                for (int k_loop_idx = 0; k_loop_idx < num_K_blocks; ++k_loop_idx) {
                    int kk = private_k_indices[k_loop_idx];
                    
                    // --- 원래의 가장 안쪽 계산 로직 ---
                    int M_end = min(ii + BLOCK_SIZE, M);
                    int N_end = min(jj + BLOCK_SIZE, N);
                    int K_end = min(kk + BLOCK_SIZE, K);

                    for (int i = ii; i < M_end; ++i) {
                        for (int k = kk; k < K_end; ++k) {
                            float a_val = A[i * K + k];
                            for (int j = jj; j < N_end; ++j) {
                                // (ii, jj)가 고유하므로 C 행렬 접근에 대한 레이스 컨디션 없음
                                C[i * N + j] += a_val * B[k * N + j];
                            }
                        }
                    }
                    // --- 계산 로직 끝 ---
                } // kk 루프 끝
            } // (ii, jj) 병렬 루프 끝
            
            free(private_k_indices); // 스레드 개인 메모리 해제
        } // if (private_k_indices) 끝
    } // --- 병렬 영역 끝 ---

    // 8. 공유 메모리 해제
    free(pairs);
    free(k_indices);
}