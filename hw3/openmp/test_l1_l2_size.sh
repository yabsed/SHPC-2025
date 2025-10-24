#!/bin/bash

# L1, L2 캐시 크기 추정을 위한 실험 스크립트 (srun 사용)
# 방법: 단일 코어에서 블록 크기(BS)를 증가시키며 성능 변화를 관찰합니다.
#       워킹셋(3*BS*BS*4 bytes)이 캐시 크기를 초과하는 지점에서 성능이 급락하는 것을 확인합니다.

OUTPUT_FILE="l1_l2_size_results.csv"
echo "block_size,working_set_kb,gflops" > $OUTPUT_FILE

M=2048 N=2048 K=2048
THREADS=1
ITERATIONS=5

for BS in $(seq 8 8 320); do
  echo "Testing with BLOCK_SIZE = $BS..."

  # 1. 재컴파일
  make clean > /dev/null 2>&1
  make CPPFLAGS="-O3 -Wall -march=native -fopenmp -DBLOCK_SIZE=$BS" > /dev/null 2>&1

  # 2. srun으로 노드를 할당받고, numactl로 단일 코어(0번)에 작업을 고정하여 실행
  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=0 ./main -t $THREADS -n $ITERATIONS $M $N $K)
  
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  # 3. 워킹셋 크기 계산 (KB 단위)
  WORKING_SET_BYTES=$((3 * BS * BS * 4))
  WORKING_SET_KB=$(echo "scale=2; $WORKING_SET_BYTES / 1024" | bc)

  # 4. 결과 파일에 저장
  echo "$BS,$WORKING_SET_KB,$GFLOPS" >> $OUTPUT_FILE
done

echo "L1/L2 cache size test finished. Results are in $OUTPUT_FILE"