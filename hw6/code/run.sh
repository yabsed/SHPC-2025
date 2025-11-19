#!/bin/bash

: ${NODES:=4}

# [설명]
# -mca pml ob1 : 최신 UCX 대신 안정적인 OB1 엔진 사용 (크래시 해결 핵심)
# -mca btl tcp,self : 통신에 TCP(이더넷)와 Self(메모리 복사)만 사용
# -mca btl_base_verbose 0 : 불필요한 로그 제거
# --bind-to socket : CPU 소켓 단위로 프로세스 바인딩 (데이터 로컬리티 향상)

salloc -p class1 -N $NODES --exclusive --gres=gpu:4 \
    mpirun --bind-to socket \
    -mca pml ob1 \
    -mca btl tcp,self \
    -mca btl_base_warn_component_unused 0 \
    -npernode 4 \
    ./main $@