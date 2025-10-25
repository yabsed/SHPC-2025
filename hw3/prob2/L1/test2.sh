#!/bin/bash

THREADS=16
COMMON_CFLAGS="-O3 -Wall -march=native -fopenmp"

echo "--- [Part 1] L1 캐시 크기 측정을 시작합니다 (Target: 1MiB) ---"

M_L1=4096
N_L1=4096
K_L1=4096
ITERATIONS_L1=2

BS_RANGE="$(seq 1 1 100)"

OUTPUT_FILE_L1="results2.csv"
echo "block_size,working_set_kb,gflops" > $OUTPUT_FILE_L1

for BS in $BS_RANGE; do
  echo "L1 Test: BLOCK_SIZE = $BS..."

  M_L1=$((BS * 64))
  N_L1=$((BS * 64))
  K_L1=$((BS * 64))

  make clean > /dev/null 2>&1
  make CPPFLAGS="$COMMON_CFLAGS -DBLOCK_SIZE=$BS" > /dev/null 2>&1
  
  if [ $? -ne 0 ]; then
    echo "컴파일 실패! (BLOCK_SIZE=$BS)"
    exit 1
  fi

  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind 0-15 ./main -t $THREADS -n $ITERATIONS_L1 $M_L1 $N_L1 $K_L1)
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  WORKING_SET_BYTES=$((3 * BS * BS * 4))
  WORKING_SET_KB=$(echo "scale=2; $WORKING_SET_BYTES / 1024" | bc)

  echo "$BS,$WORKING_SET_KB,$GFLOPS" >> $OUTPUT_FILE_L1
done