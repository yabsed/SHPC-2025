#!/bin/bash

# ==============================================================================
# L3 캐시가 소켓 내에서 '공유'되는지 '프라이빗'인지 확인하는 스크립트
#
# [가설]
#   Socket 0의 16개 코어(0, 1, 2...)는 모두 22MB L3 캐시를 공유한다.
#
# [실험 설계]
#   S=1152 (스레드당 데이터 16MB) 사용. (16MB < L3 22MB)
#
#   1. Baseline (1 thread):
#      - CPU 0 사용. 16MB 데이터가 22MB L3에 잘 맞음. (성능 높음)
#   2. L3 Sharing Test (2 threads, same socket):
#      - CPU 0, 1 사용. 두 스레드가 *하나의* 22MB L3에
#        총 32MB (16+16) 데이터를 넣으려 하므로 L3 용량 초과. (성능 낮음)
# ==============================================================================

OUTPUT_FILE="l3_socket_sharing_results.csv"
echo "test_case,cpu_list,threads,matrix_size(S),total_data_kb_per_thread,gflops" > $OUTPUT_FILE

# M=N=K=S
S=1152 
M=$S
N=$S
K=$S

ITERATIONS=5
BLOCK_SIZE=32 # 최적화된 BS 고정
THREADS_CASE1=1
THREADS_CASE2=2

# 1. 컴파일 (한 번만)
echo "Compiling with fixed BLOCK_SIZE = $BLOCK_SIZE..."
make clean > /dev/null 2>&1
make CPPFLAGS="-O3 -Wall -march=native -fopenmp -DBLOCK_SIZE=$BLOCK_SIZE" > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "컴파일 실패!"
    exit 1
fi

# 총 데이터 크기 계산 (KB, 스레드 1개 기준)
TOTAL_DATA_BYTES=$((3 * S * S * 4))
TOTAL_DATA_KB=$(echo "scale=0; $TOTAL_DATA_BYTES / 1024" | bc)

echo "--- Testing S = $S (Data per thread ≈ ${TOTAL_DATA_KB}KB) ---"

# --- Case 1: Baseline (스레드 1개) ---
CPU_LIST_CASE1="0,32"
echo "Running Case 1 (Baseline) on CPU $CPU_LIST_CASE1..."
RESULT_CASE1=$(srun --nodes=1 --exclusive numactl --physcpubind=$CPU_LIST_CASE1 \
                ./main -t $THREADS_CASE1 -n $ITERATIONS $M $N $K)
GFLOPS_CASE1=$(echo "$RESULT_CASE1" | grep "Avg. throughput" | awk '{print $3}')
echo "baseline,$CPU_LIST_CASE1,$THREADS_CASE1,$S,$TOTAL_DATA_KB,$GFLOPS_CASE1" >> $OUTPUT_FILE


# --- Case 2: L3 Sharing Test (스레드 2개, 동일 소켓) ---
CPU_LIST_CASE2="0,1"
echo "Running Case 2 (L3 Sharing Test) on CPUs $CPU_LIST_CASE2..."
RESULT_CASE2=$(srun --nodes=1 --exclusive numactl --physcpubind=$CPU_LIST_CASE2 \
                ./main -t $THREADS_CASE2 -n $ITERATIONS $M $N $K)
GFLOPS_CASE2=$(echo "$RESULT_CASE2" | grep "Avg. throughput" | awk '{print $3}')
echo "l3_sharing_test,$CPU_LIST_CASE2,$THREADS_CASE2,$S,$TOTAL_DATA_KB,$GFLOPS_CASE2" >> $OUTPUT_FILE


echo "L3 socket sharing test finished. Results are in $OUTPUT_FILE"