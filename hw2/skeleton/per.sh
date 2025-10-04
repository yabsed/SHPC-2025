#!/bin/bash

# 컴파일

cd ~/shpc2025/hw2/skeleton

rm /home/s2/shpc059/shpc2025/hw2/skeleton/main
rm /home/s2/shpc059/shpc2025/hw2/skeleton/matmul.o

cd /home/s2/shpc059/shpc2025/hw2/skeleton

make

cd /home/s2/shpc059/shpc2025/hw2/skeleton

# srun 실행 결과를 화면에 출력하고 srun_results.txt 파일에 저장
srun --nodes=1 --exclusive numactl --physcpubind 0-63 ./main -v -t 32 -n 10 4096 4096 4096 | tee srun_results.txt