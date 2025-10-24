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
THREADS=16
# 기본 컴파일 플래그
COMMON_CFLAGS="-O3 -Wall -march=native -fopenmp"


# ==============================================================================
# [Part 2] L2 / L3 캐시 크기 측정 (사용자 입력 대기)
# ==============================================================================

# Part 1의 결과를 바탕으로 사용자에게 최적의 BS 값을 입력받음 : 32
read -p "L2/L3 테스트에 사용할 최적의 BLOCK_SIZE를 입력하세요 (예: 288): " OPTIMAL_BS

# 입력값 검증 (숫자인지 확인)
if ! [[ "$OPTIMAL_BS" =~ ^[0-9]+$ && $OPTIMAL_BS -gt 0 ]]; then
    echo "오류: 유효한 숫자를 입력해야 합니다."
    exit 1
fi

echo "--- [Part 2] L2/L3 캐시 측정을 시작합니다 (OPTIMAL_BS=$OPTIMAL_BS) ---"
echo "(Target: L2=32MiB, L3=44MiB)"

# L2/L3 테스트용 설정
ITERATIONS_L2=3 

# === S_RANGE 확인 ===
# L2 Cliff (32MiB):
# 3*S*S*4 = 32MiB (33,554,432 바이트)
# 12 * S^2 = 33,554,432
# S^2 ≈ 2,796,202
# S ≈ 1672
#
# L3 Cliff (44MiB):
# 3*S*S*4 = 44MiB (46,137,344 바이트)
# 12 * S^2 = 46,137,344
# S^2 ≈ 3,844,778
# S ≈ 1960
#
# 기존 S_RANGE (seq 256 128 4096)는 S=1664, 1792, 1920, 2048 등을 테스트하므로
# S=1672와 S=1960 부근의 성능 하락을 관찰하기에 매우 적합합니다.
# 따라서 S_RANGE는 수정할 필요가 없습니다.
# ========================
S_RANGE=$(seq 256 128 8192) 
OUTPUT_FILE_L2="l2_l3_size_results.csv"

# 1. 최적의 BS로 재컴파일 (한 번만 수행)
echo "Recompiling with fixed OPTIMAL_BS = $OPTIMAL_BS..."
make clean > /dev/null 2>&1
make CPPFLAGS="$COMMON_CFLAGS -DBLOCK_SIZE=$OPTIMAL_BS" > /dev/null 2>&1

if [ $? -ne 0 ]; then
  echo "컴파일 실패! (BLOCK_SIZE=$OPTIMAL_BS)"
  exit 1
fi

echo "size(S),total_data_kb,gflops" > $OUTPUT_FILE_L2

# 2. 행렬 크기 S (M=N=K=S)를 증가시키며 테스트
for S in $S_RANGE; do
  M=$S
  N=$S
  K=$S
  
  echo "L2/L3 Test: Size S = $S (M=N=K=$S)..."

  # 3. srun으로 실행
  # === 중요 수정 ===
  # Part 1과 동일하게 8개의 스레드를 0-31 코어에 바인딩해야 합니다.
  # (기존 `physcpubind=0`은 8개 스레드를 0번 코어 하나에 묶어버려 테스트가 망가집니다)
  RESULT=$(srun --nodes=1 --exclusive numactl --physcpubind 0-15 ./main -t $THREADS -n $ITERATIONS_L2 $M $N $K)
  # =================
  
  GFLOPS=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

  # 4. 총 데이터 크기 계산 (KB 단위) (A+B+C = 3*S*S*4 bytes)
  TOTAL_DATA_BYTES=$((3 * S * S * 4))
  TOTAL_DATA_KB=$(echo "scale=2; $TOTAL_DATA_BYTES / 1024" | bc)

  # 5. 결과 파일에 저장
  echo "$S,$TOTAL_DATA_KB,$GFLOPS" >> $OUTPUT_FILE_L2
done

