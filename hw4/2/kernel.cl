// 타일 크기 (M방향 16, N방향 16)
#define TS_M 16
#define TS_N 16

// Work-per-thread (N방향 4). float4를 사용하므로 4
#define WPT_N 4

// K방향 타일 크기 (공유 메모리 로딩/계산 단위)
#define TS_K 16

__kernel void sgemm(__global float *A, __global float *B, __global float *C, int M, int N, int K) {
    
    // --- 스레드 인덱스 정의 ---
    const int global_col_vec = get_global_id(0);
    const int global_row = get_global_id(1);
    const int local_col = get_local_id(0); 
    const int local_row = get_local_id(1);

    // --- 공유 메모리 선언 ---
    __local float A_tile[TS_M][TS_K];
    __local float4 B_tile[TS_K][TS_N];

    float4 sum = (float4)(0.0f);

    for (int t = 0; t < K; t += TS_K) {
        
        // --- 1. A_tile 로딩 (안전) ---
        int A_r = global_row;
        int A_c = t + local_col;
        if (A_r < M && A_c < K) {
            A_tile[local_row][local_col] = A[A_r * K + A_c];
        } else {
            A_tile[local_row][local_col] = 0.0f;
        }

        // --- 2. B_tile 로딩 (수정된 부분) ---
        int B_r = t + local_row;
        int B_c_vec = get_group_id(0) * TS_N + local_col;
        int B_c = B_c_vec * WPT_N; // float 인덱스 시작점

        // K 경계 검사
        if (B_r < K) {
            // N 경계를 검사하며 4개의 float를 개별적으로 로드
            float4 temp_b = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
            if (B_c + 0 < N) temp_b.s0 = B[B_r * N + B_c + 0];
            if (B_c + 1 < N) temp_b.s1 = B[B_r * N + B_c + 1];
            if (B_c + 2 < N) temp_b.s2 = B[B_r * N + B_c + 2];
            if (B_c + 3 < N) temp_b.s3 = B[B_r * N + B_c + 3];
            B_tile[local_row][local_col] = temp_b;
        } else {
            // K 경계를 벗어나면 0으로 채움
            B_tile[local_row][local_col] = (float4)(0.0f);
        }

        // 2. 동기화
        work_group_barrier(CLK_LOCAL_MEM_FENCE);

        // --- 3. 공유 메모리로 부분합 계산 ---
        for (int k = 0; k < TS_K; ++k) {
            float a_val = A_tile[local_row][k];
            float4 b_vec = B_tile[k][local_col];
            sum = fma(a_val, b_vec, sum);
        }

        // 4. 다음 타일 루프 전 동기화
        work_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

    // --- 5. 최종 결과를 C에 쓰기 (안전) ---
    int C_r = global_row;
    int C_c_vec = global_col_vec;
    
    if (C_r < M && (C_c_vec * WPT_N) < N) {
         int C_c = C_c_vec * WPT_N;
         
         if (C_c + 0 < N) C[C_r * N + C_c + 0] = sum.s0;
         if (C_c + 1 < N) C[C_r * N + C_c + 1] = sum.s1;
         if (C_c + 2 < N) C[C_r * N + C_c + 2] = sum.s2;
         if (C_c + 3 < N) C[C_r * N + C_c + 3] = sum.s3;
    }
}