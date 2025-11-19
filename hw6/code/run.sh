#!/bin/bash

: ${NODES:=4}

ulimit -l unlimited
ulimit -s unlimited

# 수정된 부분: -mca pml ob1 -mca btl openib,self,vader
# (vader는 로컬 메모리 고속 통신, openib는 네트워크 고속 통신)
salloc -p class1 -N $NODES --exclusive --gres=gpu:4 \
    mpirun --bind-to socket \
    -mca pml ob1 \
    -mca btl openib,self,vader \
    -mca btl_openib_allow_ib 1 \
    -npernode 4 \
    ./main $@