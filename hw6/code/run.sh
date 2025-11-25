#!/bin/bash

: ${NODES:=4}

ulimit -l unlimited
ulimit -s unlimited

export UCX_TLS=rc,ud,sm,self
export UCX_NET_DEVICES=mlx5_0:1

salloc -p class1 -N $NODES --exclusive --gres=gpu:4            \
    mpirun --bind-to none -mca btl ^openib -npernode 1         \
    -mca pml ucx -mca opal_cuda_support 1                      \
    numactl --physcpubind 0-31                                 \
    ./main $@