#!/bin/bash

# 스크립트가 있는 디렉토리로 이동하여 안정적인 실행 환경을 만듭니다.
cd ~/shpc2025/hw2/skeleton || { echo "디렉토리 이동에 실패했습니다."; exit 1; }

# 이전 빌드 파일 정리 및 새로 컴파일 (한 번만 실행)
echo "이전 빌드 파일을 정리하고 새로 컴파일합니다..."
make clean
make

# 결과가 저장될 파일 설정
RESULT_FILE="performance_results.txt"
# 파일이 이미 존재하면 초기화합니다.
> "$RESULT_FILE"

echo "행렬 곱셈 성능 측정을 시작합니다. 결과는 ${RESULT_FILE} 파일에 저장됩니다."
echo "==================================================" >> "$RESULT_FILE"
echo "                 행렬 곱셈 성능 측정 결과" >> "$RESULT_FILE"
echo "==================================================" >> "$RESULT_FILE"
echo "실행 시간: $(date)" >> "$RESULT_FILE"
echo "" >> "$RESULT_FILE"


# 테스트할 스레드 개수 배열 (1, 2, 4, ... , 256)
THREADS=(1 2 4 8 16 32 64 128 256)

# 각 스레드 개수에 대해 반복 실행
for t in "${THREADS[@]}"
do
  echo ">>> 스레드 개수: $t 실행 중..."
  
  # 실행 결과 헤더를 결과 파일에 추가
  echo "--------------------------------------------------" >> "$RESULT_FILE"
  echo "결과 (스레드 개수 = $t)" >> "$RESULT_FILE"
  echo "--------------------------------------------------" >> "$RESULT_FILE"
  
  # srun 명령을 실행하고, 화면과 파일에 동시에 결과를 추가(-a)합니다.
  # numactl을 통해 64개의 CPU 코어(0-63)에 작업을 바인딩합니다.
  srun --nodes=1 --exclusive numactl --physcpubind 0-63 ./main -v -t "$t" -n 10 4096 4096 4096 | tee -a "$RESULT_FILE"
  
  # 결과 파일에 가독성을 위한 빈 줄 추가
  echo "" >> "$RESULT_FILE"
done

echo ">>> 모든 테스트가 완료되었습니다."
echo "최종 결과는 ${RESULT_FILE} 파일에서 확인하세요."
