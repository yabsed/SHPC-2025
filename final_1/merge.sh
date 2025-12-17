#!/bin/bash

# 결과물이 저장될 파일 이름
OUTPUT_FILE="merged_project.txt"

# 기존 결과 파일이 있다면 삭제 (초기화)
if [ -f "$OUTPUT_FILE" ]; then
    rm "$OUTPUT_FILE"
fi

# include와 src 디렉터리에서 파일 찾기
# -type f: 파일만 찾기 (디렉터리 제외)
# sort: 파일명 순서대로 정렬
find include src -type f | sort | while read -r filepath; do
    echo "Processing: $filepath"

    # 결과 파일에 구분선과 파일명 기록
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "File Path: $filepath" >> "$OUTPUT_FILE"
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"

    # 파일 내용을 결과 파일에 추가
    cat "$filepath" >> "$OUTPUT_FILE"

    # 파일 간 구분을 위해 줄바꿈 추가
    echo -e "\n\n" >> "$OUTPUT_FILE"
done

# 같은 디렉토리에 있는 run.sh 파일 추가
RUN_SH="run.sh"
if [ -f "$RUN_SH" ]; then
    echo "Processing: $RUN_SH"
    
    # 결과 파일에 구분선과 파일명 기록
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "File Path: $RUN_SH" >> "$OUTPUT_FILE"
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
    
    # run.sh 파일 내용을 결과 파일에 추가
    cat "$RUN_SH" >> "$OUTPUT_FILE"
    
    # 파일 간 구분을 위해 줄바꿈 추가
    echo -e "\n\n" >> "$OUTPUT_FILE"
else
    echo "Warning: $RUN_SH 파일이 존재하지 않습니다. 건너뜁니다."
fi


# 같은 디렉토리에 있는 run.sh 파일 추가
RUN_SH="note.txt"
if [ -f "$RUN_SH" ]; then
    echo "Processing: $RUN_SH"
    
    # 결과 파일에 구분선과 파일명 기록
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "File Path: $RUN_SH" >> "$OUTPUT_FILE"
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
    
    # run.sh 파일 내용을 결과 파일에 추가
    cat "$RUN_SH" >> "$OUTPUT_FILE"
    
    # 파일 간 구분을 위해 줄바꿈 추가
    echo -e "\n\n" >> "$OUTPUT_FILE"
else
    echo "Warning: $RUN_SH 파일이 존재하지 않습니다. 건너뜁니다."
fi

# 같은 디렉토리에 있는 run.sh 파일 추가
RUN_SH="Makefile"
if [ -f "$RUN_SH" ]; then
    echo "Processing: $RUN_SH"
    
    # 결과 파일에 구분선과 파일명 기록
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "File Path: $RUN_SH" >> "$OUTPUT_FILE"
    echo "======================================================================" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
    
    # run.sh 파일 내용을 결과 파일에 추가
    cat "$RUN_SH" >> "$OUTPUT_FILE"
    
    # 파일 간 구분을 위해 줄바꿈 추가
    echo -e "\n\n" >> "$OUTPUT_FILE"
else
    echo "Warning: $RUN_SH 파일이 존재하지 않습니다. 건너뜁니다."
fi

echo "----------------------------------------------------------------------"
echo "완료되었습니다! 모든 파일이 '$OUTPUT_FILE'에 저장되었습니다."