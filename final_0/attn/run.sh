#!/bin/bash

srun --nodes=1 --exclusive --partition=class1 --gres=gpu:4 numactl --physcpubind 0-31 ./main $@