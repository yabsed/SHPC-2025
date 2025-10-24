#!/bin/bash

# ==============================================================================
# L1, L2, L3 캐시 크기 추정을 위한 통합 실험 스크립트
#
# [Part 1] L1 Cache Test
# - L1d: 1MiB (코어당) 가정
# - 워킹셋 (3*BS*BS*4)이 1MiB를 초과할 때 성능 하락을 관찰합니다.
#
# [Part 2] L2/L3 Cache Test
# - L2: 32MiB (공유), L3: 44MiB (공유) 가정
# - 총 데이터 (3*S*S*4)가 L2, L3 캐시를 초과할 때 성능 하락을 관찰합니다.
# ==============================================================================

# --- 공통 설정 ---
THREADS=8
# 기본 컴파일 플래그
COMMON_CFLAGS="-O3 -Wall -march=native -fopenmp"


# ==============================================================================
# [Part 1] L1 캐시 크기 측정 (L1d = 1MiB)
# ==============================================================================
echo "--- [Part 1] L1 캐시 크기 측정을 시작합니다 (Target: 1MiB) ---"

# L1 테스트용 설정
M_L1=4096 # L1 테스트를 위해 M,N,K도 충분히 크게 설정
N_L1=4096
K_L1=4096
ITERATIONS_L1=3 # BS가 커지면 오래 걸릴 수 있으므로 반복 줄임

# === 수정된 부분 (BS_RANGE) ===
# 1MiB (1024 KiB) L1d 캐시를 테스트하기 위해 BS 범위를 대폭 늘립니다.
# 3*BS*BS*4 (float) = 1MiB (1024*1024 바이트)
# 12 * BS^2 = 1,048,576
# BS^2 ≈ 87381
# BS ≈ 295
# 따라서 295 근처와 그 이상을 테스트해야 합니다.
BS_RANGE=$(seq 32 16 416) # 32부터 416까지 16씩 증가
# ===============================

OUTPUT_FILE_L1="l1_size_results.csv"
echo "block_size,working_set_kb,gflops" > $OUTPUT_FILE_L1

for BS in $BS_RANGE; do
  echo "L1 Test: BLOCK_SIZE = $BS..."

  # 1. 재컴파일 (매번 BLOCK_SIZE 변경)
  make clean > /dev/null 2>&1
  make CPPFLAGS="$COMMON_CFLAGS -DBLOCK_SIZE=$BS" > /dev/null 2>&1
  
  # 컴파일 성공 여부 확인
  if [ $? -ne 0 ]; then
    echo "컴파일 실패! (BLOCK_SIZE=$BS)"
    exit 1
  fi

  # 2. srun으로 8-thread 실행 (사용자 설정 유지)
  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind 0-31 ./main -t $THREADS -n $ITERATIONS_L1 $M_L1 $N_L1 $K_L1)
  
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  # 3. 워킹셋 크기 계산 (KB 단위)
  WORKING_SET_BYTES=$((3 * BS * BS * 4))
  WORKING_SET_KB=$(echo "scale=2; $WORKING_SET_BYTES / 1024" | bc)

  # 4. 결과 파일에 저장
  echo "$BS,$WORKING_SET_KB,$GFLOPS" >> $OUTPUT_FILE_L1
done

echo "--- [Part 1] L1 테스트 완료 ---"
echo "결과가 $OUTPUT_FILE_L1 에 저장되었습니다."
echo "파일을 열어 GFLOPS가 최대가 되는 'block_size' 값을 확인하세요."
echo "(성능이 ~BS=295 근처에서 급격히 하락하는지 확인하세요.)"
echo ""
