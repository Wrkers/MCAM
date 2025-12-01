# TA-MCAM 项目部署指南 - Linux版本

本指南将帮助您在Linux操作系统上使用conda创建虚拟环境并完整部署TA-MCAM项目。

## 📋 前置要求

- Linux操作系统（Ubuntu 18.04+, CentOS 7+, 或其他主流发行版）
- 已安装 Anaconda 或 Miniconda
- 已安装 CUDA（如果使用GPU训练，推荐CUDA 11.0+）
- 至少 10GB 可用磁盘空间
- 基本的命令行操作知识

## 🚀 部署步骤

### 步骤1: 检查conda安装

打开终端，检查conda是否已正确安装：

```bash
conda --version
```

如果显示版本号，说明conda已安装。如果未安装，请先安装：

**安装Miniconda（推荐）:**
```bash
# 下载Miniconda安装脚本
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# 运行安装脚本
bash Miniconda3-latest-Linux-x86_64.sh

# 按照提示完成安装，然后重新加载shell配置
source ~/.bashrc
# 或
source ~/.zshrc  # 如果使用zsh
```

**或安装Anaconda:**
```bash
wget https://repo.anaconda.com/archive/Anaconda3-2023.09-0-Linux-x86_64.sh
bash Anaconda3-2023.09-0-Linux-x86_64.sh
source ~/.bashrc
```

### 步骤2: 创建conda虚拟环境

在项目根目录下，创建Python 3.9的虚拟环境（推荐使用Python 3.9，兼容性最好）：

```bash
# 进入项目目录（根据您的实际路径调整）
cd ~/MCAM
# 或
cd /path/to/MCAM

# 创建虚拟环境
conda create -n tamcam python=3.9 -y
```

**注意**: 如果您的系统已有Python 3.8或3.10，也可以使用：
```bash
conda create -n tamcam python=3.8 -y
# 或
conda create -n tamcam python=3.10 -y
```

### 步骤3: 激活虚拟环境

```bash
conda activate tamcam
```

激活后，命令提示符前会显示 `(tamcam)`。

**注意**: 如果激活失败，可能需要初始化conda：
```bash
conda init bash
# 或
conda init zsh
source ~/.bashrc  # 或 source ~/.zshrc
```

### 步骤4: 安装PyTorch（GPU版本）

**重要**: 根据您的CUDA版本选择合适的PyTorch版本。

#### 4.1 检查CUDA版本

```bash
nvidia-smi
```

查看右上角显示的CUDA Version（例如：11.8, 12.1等）。

或者检查系统CUDA版本：
```bash
nvcc --version
```

#### 4.2 安装PyTorch

**CUDA 11.8:**
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

**CUDA 12.1:**
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
```

**仅CPU版本（不推荐，训练会很慢）:**
```bash
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
```

#### 4.3 验证PyTorch安装

```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
```

如果显示 `CUDA可用: True`，说明GPU支持已正确安装。

### 步骤5: 安装系统依赖（如果需要）

某些Python包可能需要系统库支持：

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install -y build-essential libssl-dev libffi-dev python3-dev
```

**CentOS/RHEL:**
```bash
sudo yum install -y gcc gcc-c++ make openssl-devel libffi-devel python3-devel
```

### 步骤6: 安装项目依赖

在项目根目录下，使用pip安装所有依赖：

```bash
# 确保在项目根目录
cd ~/MCAM  # 或您的实际路径

# 升级pip（推荐）
pip install --upgrade pip

# 安装依赖
pip install -r requirements.txt
```

### 步骤7: 安装nibabel（如果未自动安装）

nibabel用于读取NIfTI文件，确保已安装：

```bash
pip install nibabel
```

### 步骤8: 验证安装

运行以下命令验证所有依赖是否正确安装：

```bash
# 验证核心库
python -c "import torch; import numpy; import yaml; import nibabel; print('所有核心库导入成功！')"

# 验证项目模块
python -c "from models import TAMCAM; from models.baselines import UNet3D_TAMCAM; print('项目模块导入成功！')"
```

### 步骤9: 运行测试（可选）

运行模型测试以验证安装：

```bash
python tests/test_models.py
```

如果所有测试通过，说明安装成功。

## 🔧 常见问题解决

### 问题1: conda命令未找到

**解决方案**: 
- 确保conda已正确安装并初始化
- 运行 `conda init bash` 或 `conda init zsh`，然后重新加载shell配置
- 检查PATH环境变量是否包含conda路径

### 问题2: CUDA不可用

**解决方案**:
1. 检查NVIDIA驱动是否正确安装：`nvidia-smi`
2. 检查CUDA是否正确安装：`nvcc --version`
3. 确认安装的PyTorch版本与CUDA版本匹配
4. 重新安装匹配的PyTorch版本

### 问题3: 安装依赖时出现编译错误

**解决方案**:
- 安装系统开发工具（见步骤5）
- 确保gcc/g++版本足够新（gcc 7+）
- 使用conda安装有问题的包：`conda install <package_name>`

### 问题4: 权限错误

**解决方案**:
- 使用 `pip install --user -r requirements.txt` 安装到用户目录
- 或使用虚拟环境（推荐，已在使用）

### 问题5: 内存不足

**解决方案**:
- 减少batch_size（在configs/default.yaml中）
- 使用较小的target_shape（例如：[96, 96, 96]）
- 使用CPU训练（不推荐，会很慢）

### 问题6: 分布式训练问题

**解决方案**:
- 确保所有GPU可见：`nvidia-smi`
- 检查NCCL是否正确安装（conda会自动安装）
- 使用torchrun启动分布式训练

## 📝 环境管理命令

### 查看已安装的包
```bash
conda list
```

### 导出环境配置（用于备份）
```bash
conda env export > environment.yml
```

### 从配置文件创建环境（用于恢复）
```bash
conda env create -f environment.yml
```

### 退出虚拟环境
```bash
conda deactivate
```

### 删除虚拟环境（如果需要重新安装）
```bash
conda deactivate
conda env remove -n tamcam
```

## 🐧 Linux特定优化

### 设置conda自动激活（可选）

在 `~/.bashrc` 或 `~/.zshrc` 中添加：

```bash
# 自动激活tamcam环境（可选）
# conda activate tamcam
```

### 使用screen或tmux管理长时间训练

**使用screen:**
```bash
# 安装screen
sudo apt-get install screen  # Ubuntu/Debian
# 或
sudo yum install screen  # CentOS/RHEL

# 创建新会话
screen -S training

# 在会话中运行训练
conda activate tamcam
python scripts/train.py --config configs/default.yaml

# 分离会话: Ctrl+A, 然后按D
# 重新连接: screen -r training
```

**使用tmux:**
```bash
# 安装tmux
sudo apt-get install tmux  # Ubuntu/Debian

# 创建新会话
tmux new -s training

# 在会话中运行训练
conda activate tamcam
python scripts/train.py --config configs/default.yaml

# 分离会话: Ctrl+B, 然后按D
# 重新连接: tmux attach -t training
```

## ✅ 安装完成检查清单

- [ ] conda虚拟环境已创建并激活
- [ ] PyTorch已安装且CUDA可用
- [ ] 所有requirements.txt中的依赖已安装
- [ ] nibabel已安装
- [ ] 项目模块可以正常导入
- [ ] 测试脚本可以运行
- [ ] GPU可用（如果使用GPU训练）

## 🎯 下一步

安装完成后，您可以：

1. **准备数据**: 按照README.md中的数据准备说明组织BraTS数据集
2. **开始训练**: 运行 `python scripts/train.py --config configs/default.yaml`
3. **分布式训练**: 使用 `bash scripts/run_distributed_train.sh`
4. **查看文档**: 阅读README.md了解项目详细使用方法

## 📞 获取帮助

如果遇到问题，请检查：
1. 所有依赖版本是否兼容
2. CUDA版本是否匹配
3. Python版本是否为3.8-3.10
4. 磁盘空间是否充足
5. 系统库是否已安装

## 🔗 有用的链接

- [PyTorch官方安装指南](https://pytorch.org/get-started/locally/)
- [Conda用户指南](https://docs.conda.io/projects/conda/en/latest/user-guide/)
- [NVIDIA CUDA工具包](https://developer.nvidia.com/cuda-downloads)

祝您使用愉快！

