#!/bin/bash

# L3 캐시 크기 추정 및 Shared 특성 확인 실험 스크립트 (srun 사용)
# 방법: 단일 NUMA 노드(소켓)의 모든 물리 코어를 사용하여 전체 행렬 크기(S)를 증가시킵니다.
#       전체 데이터 크기가 L3 캐시를 초과할 때의 성능 하락을 관찰합니다.

OUTPUT_FILE="l3_cache_results.csv"
echo "matrix_size,total_data_mb,gflops" > $OUTPUT_FILE

BS=64
make clean > /dev/null 2>&1
make CPPFLAGS="-O3 -Wall -march=native -fopenmp -DBLOCK_SIZE=$BS" > /dev/null 2>&1

# NUMA 노드 0의 모든 물리 코어(0-15)를 사용
THREADS=16
CPU_LIST="0-15"
ITERATIONS=3

for S in $(seq 512 128 5120); do
  echo "Testing with Matrix Size = $S x $S..."

  # srun으로 노드를 할당받고, numactl로 NUMA 노드 0에 프로세스와 메모리를 고정
  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=$CPU_LIST --membind=0 ./main -t $THREADS -n $ITERATIONS $S $S $S)
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  # 총 데이터 크기 계산 (MB 단위)
  TOTAL_DATA_BYTES=$((3 * S * S * 4))
  TOTAL_DATA_MB=$(echo "scale=2; $TOTAL_DATA_BYTES / (1024*1024)" | bc)

  # 결과 저장
  echo "$S,$TOTAL_DATA_MB,$GFLOPS" >> $OUTPUT_FILE
done

echo "L3 cache test finished. Results are in $OUTPUT_FILE"