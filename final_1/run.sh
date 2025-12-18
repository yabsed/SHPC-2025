#!/bin/bash

: ${NODES:=2}
: ${PROCS_PER_NODE:=4}

ulimit -l unlimited
ulimit -s unlimited

export LFM_PROFILE=1
export UCX_TLS=rc,ud,sm,self
export UCX_NET_DEVICES=mlx5_0:1

salloc -p class1 -N $NODES --exclusive --gres=gpu:4            \
    mpirun --bind-to none -mca btl ^openib -npernode $PROCS_PER_NODE \
    -mca pml ucx -mca opal_cuda_support 0                      \
    ./main -n 128 $@
