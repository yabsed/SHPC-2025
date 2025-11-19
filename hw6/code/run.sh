#!/bin/bash

# 과제 요구사항: 기본적으로 4개 노드를 사용해 성능을 측정하므로 4로 설정하는 것이 테스트에 좋습니다.
: ${NODES:=4}

ulimit -l unlimited
ulimit -s unlimited

# [성능 최적화] UCX 및 Infiniband 설정 (사용자 코드 반영)
# 뼈대 코드에는 없었지만, 20,000 GFLOPS 달성을 위해 강력히 권장됩니다.
export UCX_TLS=rc,ud,sm,self
export UCX_NET_DEVICES=mlx5_0:1

# [스케줄러 요청]
# -N $NODES: 노드 개수 지정 
# --gres=gpu:4: 노드당 GPU 4개 요청 
salloc -p class1 -N $NODES --exclusive --gres=gpu:4            \
    mpirun --bind-to none -mca btl ^openib -npernode 1         \
    -mca pml ucx -mca opal_cuda_support 1                      \
    numactl --physcpubind 0-31                                 \
    ./main $@