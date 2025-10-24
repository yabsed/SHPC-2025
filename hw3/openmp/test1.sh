#!/bin/bash

# 결과 저장 파일
OUTPUT_FILE="l1_l2_cache_stable_results.csv"
echo "block_size,working_set_kb,gflops" > $OUTPUT_FILE

# 전체 행렬 크기 고정
M=2048
N=2048
K=2048
THREADS=1
ITERATIONS=5 # 안정적인 측정을 위해 5번 반복 실행

# 테스트할 BLOCK_SIZE 범위
for BS in $(seq 8 8 256); do
  echo "Testing with BLOCK_SIZE = $BS (running $ITERATIONS iterations...)"

  # 1. BLOCK_SIZE를 지정하여 재컴파일
  make clean
  make CPPFLAGS="-O3 -Wall -march=native -mavx2 -mfma -fopenmp -DBLOCK_SIZE=$BS"

  # 2. 프로그램 실행 및 결과 파싱
  # srun을 사용하여 단일 코어에 작업을 고정 (예: 0번 코어)
  # -n $ITERATIONS 옵션을 추가하여 여러 번 실행하고 평균을 냄
  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=0 ./main -t $THREADS -n $ITERATIONS $M $N $K)
  
  # GFLOPS 값 추출
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  # 3. 작업 집합 크기 계산 (KB 단위)
  WORKING_SET_BYTES=$((BS * BS * 3 * 4)) # 3 matrices, 4 bytes per float
  WORKING_SET_KB=$(echo "$WORKING_SET_BYTES / 1024" | bc -l)

  # 4. 결과 파일에 저장
  echo "$BS,$WORKING_SET_KB,$GFLOPS" >> $OUTPUT_FILE
done

echo "L1/L2 cache stable test finished. Results are in $OUTPUT_FILE"
