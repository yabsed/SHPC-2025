#!/bin/bash

# L1, L2 캐시가 Private인지 확인하는 실험 스크립트 (srun 사용)
# 방법: 1. 별개 물리 코어 vs 2. 동일 물리 코어의 논리 코어(하이퍼스레딩) 사용
#       두 경우의 성능을 비교하여 캐시 경쟁 효과를 확인합니다.

OUTPUT_FILE="l1_l2_sharing_results.csv"
echo "test_case,threads,cpu_list,block_size,gflops" > $OUTPUT_FILE

M=2048 N=2048 K=2048
ITERATIONS=5

for BS in 32 64 128 256; do
    echo "Testing with BLOCK_SIZE = $BS..."
    make clean > /dev/null 2>&1
    make CPPFLAGS="-O3 -Wall -march=native -fopenmp -DBLOCK_SIZE=$BS" > /dev/null 2>&1

    # Case 1: 스레드 1개, 코어 1개 (기준 성능)
    CPU_LIST="0"
    THREADS=1
    RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=$CPU_LIST ./main -t $THREADS -n $ITERATIONS $M $N $K)
    GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')
    echo "single_core,$THREADS,$CPU_LIST,$BS,$GFLOPS" >> $OUTPUT_FILE

    # Case 2: 스레드 2개, 별개의 물리 코어 2개
    CPU_LIST="0,1"
    THREADS=2
    RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=$CPU_LIST ./main -t $THREADS -n $ITERATIONS $M $N $K)
    GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')
    echo "separate_cores,$THREADS,$CPU_LIST,$BS,$GFLOPS" >> $OUTPUT_FILE

    # Case 3: 스레드 2개, 동일 물리 코어의 논리 코어 2개 (lscpu 참고: 0과 32는 형제)
    CPU_LIST="0,32"
    THREADS=2
    RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=$CPU_LIST ./main -t $THREADS -n $ITERATIONS $M $N $K)
    GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')
    echo "hyper_threading,$THREADS,$CPU_LIST,$BS,$GFLOPS" >> $OUTPUT_FILE
done

echo "L1/L2 sharing test finished. Results are in $OUTPUT_FILE"