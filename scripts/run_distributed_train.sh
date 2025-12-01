#!/bin/bash
# 分布式训练启动脚本（使用torchrun）

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 使用哪些GPU
export MASTER_ADDR=localhost
export MASTER_PORT=12355

# 训练参数
CONFIG_FILE="configs/default.yaml"
NUM_GPUS=4

# 使用torchrun启动分布式训练
torchrun --nproc_per_node=$NUM_GPUS \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    scripts/train.py \
    --config $CONFIG_FILE


