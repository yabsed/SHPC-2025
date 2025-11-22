#!/bin/bash

# 파일명이 입력되지 않았을 때 예외 처리
if [ -z "$1" ]; then
  echo "사용법: ./build.sh <소스파일.cpp>"
  exit 1
fi

# 1. 컴파일 수행
# -fopenmp: OpenMP 활성화
# -o main: 실행 파일 이름을 무조건 'main'으로 지정
g++ -fopenmp -o main "$1"

# 2. 컴파일 성공 여부 확인 후 실행
if [ $? -eq 0 ]; then
  echo "🚀 컴파일 성공! 프로그램을 실행합니다."
  echo "--------------------------------------"
  ./main
else
  echo "❌ 컴파일 에러가 발생했습니다."
fi