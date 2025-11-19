#!/bin/bash

: ${NODES:=4}

ulimit -l unlimited
ulimit -s unlimited

# 최적화된 설정
# 1. UCX 사용 (기본적으로 openib보다 빠름)
# 2. CUDA Aware MPI 활성화 (GPU Direct RDMA 사용 시도)
# 3. InfiniBand(mlx5) 강제 사용

salloc -p class1 -N $NODES --exclusive --gres=gpu:4 \
    mpirun --bind-to socket \
    -mca pml ucx \
    -mca btl ^openib \
    -mca opal_cuda_support 1 \
    -x UCX_TLS=rc,ud,sm,self \
    -x UCX_NET_DEVICES=mlx5_0:1 \
    -npernode 4 \
    ./main $@