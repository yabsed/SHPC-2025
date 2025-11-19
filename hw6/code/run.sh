#!/bin/bash

: ${NODES:=4}

# UCX 에러 회피를 위해 TCP 통신 강제 (-mca pml ob1 -mca btl tcp,self)
# -npernode 4 : 노드당 4개의 프로세스 실행 (GPU 1개당 1 프로세스)
salloc -p class1 -N $NODES --exclusive --gres=gpu:4            \
    mpirun --bind-to none -mca pml ob1 -mca btl tcp,self -npernode 4  \
    numactl --physcpubind 0-31                                 \
    ./main $@