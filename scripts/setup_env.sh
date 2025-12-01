#!/bin/bash
# Linux快速环境设置脚本

set -e  # 遇到错误立即退出

echo "=========================================="
echo "TA-MCAM 项目环境设置脚本 (Linux)"
echo "=========================================="

# 检查conda是否安装
if ! command -v conda &> /dev/null; then
    echo "错误: conda未安装。请先安装Anaconda或Miniconda。"
    exit 1
fi

echo "✓ Conda已安装"

# 创建虚拟环境
echo ""
echo "步骤1: 创建conda虚拟环境..."
read -p "请输入Python版本 (3.8/3.9/3.10，默认3.9): " python_version
python_version=${python_version:-3.9}

conda create -n tamcam python=$python_version -y
echo "✓ 虚拟环境创建成功"

# 激活环境
echo ""
echo "步骤2: 激活虚拟环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate tamcam
echo "✓ 虚拟环境已激活"

# 检查CUDA
echo ""
echo "步骤3: 检查CUDA版本..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=driver_version --format=csv,noheader
    echo "请根据上面的CUDA版本选择PyTorch安装命令"
    read -p "CUDA版本 (11.8/12.1/cpu，默认11.8): " cuda_version
    cuda_version=${cuda_version:-11.8}
else
    echo "未检测到NVIDIA GPU，将安装CPU版本"
    cuda_version="cpu"
fi

# 安装PyTorch
echo ""
echo "步骤4: 安装PyTorch..."
if [ "$cuda_version" = "cpu" ]; then
    conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
elif [ "$cuda_version" = "11.8" ]; then
    conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
elif [ "$cuda_version" = "12.1" ]; then
    conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
else
    echo "使用默认CUDA 11.8"
    conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
fi
echo "✓ PyTorch安装完成"

# 验证PyTorch
echo ""
echo "步骤5: 验证PyTorch安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

# 安装项目依赖
echo ""
echo "步骤6: 安装项目依赖..."
pip install --upgrade pip
pip install -r requirements.txt
echo "✓ 项目依赖安装完成"

# 验证安装
echo ""
echo "步骤7: 验证安装..."
python -c "import torch; import numpy; import yaml; import nibabel; print('✓ 所有核心库导入成功')"
python -c "from models import TAMCAM; from models.baselines import RFNet_TAMCAM, UNet3D_TAMCAM; print('✓ 项目模块导入成功')"

echo ""
echo "=========================================="
echo "环境设置完成！"
echo "=========================================="
echo ""
echo "使用以下命令激活环境:"
echo "  conda activate tamcam"
echo ""
echo "运行测试:"
echo "  python tests/test_models.py"
echo ""

