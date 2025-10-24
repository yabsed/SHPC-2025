#!/bin/bash

OUTPUT_FILE="l3_cache_stable_results.csv"
echo "matrix_size,total_data_mb,gflops" > $OUTPUT_FILE

# BLOCK_SIZE 고정하여 컴파일 (L1/L2에 효율적인 64로 고정)
make clean
make CPPFLAGS="-O3 -Wall -march=native -mavx2 -mfma -fopenmp -DBLOCK_SIZE=64"

# 사용 가능한 모든 코어 사용
THREADS=32

# 테스트할 전체 행렬 크기(S) 범위
# 참고: 8192까지 실행하면 매우 오래 걸릴 수 있습니다.
# 먼저 4096까지 테스트하는 것을 권장합니다.
# for S in $(seq 512 256 8192); do
for S in $(seq 512 256 8192); do
  echo "Testing with Matrix Size = $S (running 5 iterations...)"

  # 프로그램 실행 시 -n 5 옵션을 추가하여 5번 실행하고 평균을 냄
  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind=0-31 ./main -t $THREADS -n 5 $S $S $S)
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  # 총 데이터 크기 계산 (MB 단위)
  TOTAL_DATA_BYTES=$((S * S * 3 * 4))
  TOTAL_DATA_MB=$(echo "$TOTAL_DATA_BYTES / (1024*1024)" | bc -l)

  # 결과 저장
  echo "$S,$TOTAL_DATA_MB,$GFLOPS" >> $OUTPUT_FILE
done

echo "L3 cache STABLE test finished. Results are in $OUTPUT_FILE"
