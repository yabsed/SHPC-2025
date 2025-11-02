#define TS_M 32
#define TS_N 32

#define WPT_N 4

#define TS_K 32

__kernel void sgemm(__global float *A, __global float *B, __global float *C, int M, int N, int K) {
    
    const int global_col_vec = get_global_id(0);
    const int global_row = get_global_id(1);
    const int local_col = get_local_id(0); 
    const int local_row = get_local_id(1);

    __local float A_tile[TS_M][TS_K];
    __local float4 B_tile[TS_K][TS_N];

    float4 sum = (float4)(0.0f);

    for (int t = 0; t < K; t += TS_K) {
        
        int A_r = global_row;
        int A_c = t + local_col;
        if (A_r < M && A_c < K) {
            A_tile[local_row][local_col] = A[A_r * K + A_c];
        } else {
            A_tile[local_row][local_col] = 0.0f;
        }

        int B_r = t + local_row;
        int B_c_vec = get_group_id(0) * TS_N + local_col;
        int B_c = B_c_vec * WPT_N; // float 인덱스 시작점

        if (B_r < K) {
            float4 temp_b = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
            if (B_c + 0 < N) temp_b.s0 = B[B_r * N + B_c + 0];
            if (B_c + 1 < N) temp_b.s1 = B[B_r * N + B_c + 1];
            if (B_c + 2 < N) temp_b.s2 = B[B_r * N + B_c + 2];
            if (B_c + 3 < N) temp_b.s3 = B[B_r * N + B_c + 3];
            B_tile[local_row][local_col] = temp_b;
        } else {
            B_tile[local_row][local_col] = (float4)(0.0f);
        }

        work_group_barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TS_K; ++k) {
            float a_val = A_tile[local_row][k];
            float4 b_vec = B_tile[k][local_col];
            sum = fma(a_val, b_vec, sum);
        }

        work_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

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