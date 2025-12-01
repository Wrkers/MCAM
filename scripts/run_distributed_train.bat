@echo off
REM Windows分布式训练启动脚本（使用torchrun）

REM 设置环境变量
set CUDA_VISIBLE_DEVICES=0,1,2,3
set MASTER_ADDR=localhost
set MASTER_PORT=12355

REM 训练参数
set CONFIG_FILE=configs/default.yaml
set NUM_GPUS=4

REM 使用torchrun启动分布式训练
torchrun --nproc_per_node=%NUM_GPUS% ^
    --master_addr=%MASTER_ADDR% ^
    --master_port=%MASTER_PORT% ^
    scripts/train.py ^
    --config %CONFIG_FILE%


