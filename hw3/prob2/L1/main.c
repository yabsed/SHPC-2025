#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h> // For omp_get_wtime()
#include <time.h> // For srand()

/**
 * @brief 현재 시간을 초 단위로 반환합니다 (고해상도).
 */
static inline double get_time() {
    return omp_get_wtime();
}

/**
 * @brief 주어진 배열 크기(바이트)에 대해 랜덤 인덱스 체인을 생성합니다.
 * * @param size_bytes 배열의 총 크기 (바이트)
 * @return long* 타입의 체인 배열 (성공 시), NULL (실패 시)
 */
long* create_random_chain(long size_bytes, long* num_elements_out) {
    // 8바이트 (long) 단위로 배열 생성
    long num_elements = size_bytes / sizeof(long);
    if (num_elements < 10) { // 너무 작은 배열은 테스트 의미 없음
        *num_elements_out = 0;
        return NULL;
    }
    
    long* array = (long*)malloc(size_bytes);
    if (!array) return NULL;

    // 1. 0, 1, 2, ... N-1 인덱스로 채우기
    long* indices = (long*)malloc(num_elements * sizeof(long));
    if (!indices) {
        free(array);
        return NULL;
    }
    for (long i = 0; i < num_elements; i++) {
        indices[i] = i;
    }

    // 2. 인덱스 셔플 (Fisher-Yates)
    for (long i = 0; i < num_elements - 1; i++) {
        // i와 (num_elements - 1) 사이의 랜덤 인덱스 j
        long j = i + rand() % (num_elements - i);
        // swap(indices[i], indices[j])
        long temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }

    // 3. 셔플된 인덱스를 기반으로 체인 생성
    // array[indices[0]] = indices[1]
    // array[indices[1]] = indices[2]
    // ...
    // array[indices[N-1]] = indices[0] (순환)
    for (long i = 0; i < num_elements - 1; i++) {
        array[indices[i]] = indices[i+1];
    }
    array[indices[num_elements - 1]] = indices[0]; // 마지막 원소 -> 첫 원소

    free(indices);
    *num_elements_out = num_elements;
    return array;
}


int main(int argc, char **argv) {
    // 테스트 범위 (KiB)
    int min_kb = 1;
    int max_kb = 64;
    int step_kb = 1;

    if (argc == 4) {
        min_kb = atoi(argv[1]);
        max_kb = atoi(argv[2]);
        step_kb = atoi(argv[3]);
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [min_kb max_kb step_kb]\n", argv[0]);
        fprintf(stderr, "Default: 1 64 1\n");
    }

    // 총 접근 횟수 (너무 많으면 오래 걸리고, 적으면 부정확)
    const long total_accesses = 200000000; // 2억 번
    
    srand(time(NULL)); // 랜덤 시드 초기화

    printf("array_size_kb,bytes_per_element,total_elements,time_per_access_ns\n");

    for (int size_kb = min_kb; size_kb <= max_kb; size_kb += step_kb) {
        long size_bytes = (long)size_kb * 1024;
        long num_elements = 0;
        
        long* array = create_random_chain(size_bytes, &num_elements);
        if (!array) {
            fprintf(stderr, "Failed to allocate or create chain for %d KiB\n", size_kb);
            continue;
        }

        // --- 1. 캐시 워밍업 ---
        // 측정을 시작하기 전에 L1 캐시에 데이터를 로드합니다.
        long p_warmup = 0;
        for (long i = 0; i < num_elements * 2; i++) {
            p_warmup = array[p_warmup];
        }

        // --- 2. 실제 측정 ---
        long p = p_warmup; // 워밍업 마지막 위치에서 시작
        double start_time = get_time();
        
        for (long i = 0; i < total_accesses; i++) {
            p = array[p]; // 포인터 체이싱
        }
        
        double end_time = get_time();
        
        // (p == 12345)는 컴파일러가 p 관련 루프를 최적화(삭제)하는 것을 방지
        if (p == 12345) { printf("dummy\n"); } 

        double total_time_s = end_time - start_time;
        // 접근 1회당 걸린 시간 (나노초)
        double time_per_access_ns = (total_time_s / total_accesses) * 1e9;

        printf("%d,%ld,%ld,%.4f\n", 
               size_kb, sizeof(long), num_elements, time_per_access_ns);

        free(array);
    }

    return 0;
}
