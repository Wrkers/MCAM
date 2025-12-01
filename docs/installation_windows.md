# TA-MCAM 项目部署指南 - Windows版本

本指南将帮助您在Windows操作系统上使用conda创建虚拟环境并完整部署TA-MCAM项目。

## 📋 前置要求

- Windows 10/11 操作系统
- 已安装 Anaconda 或 Miniconda
- 已安装 CUDA（如果使用GPU训练，推荐CUDA 11.0+）
- 至少 10GB 可用磁盘空间

## 🚀 部署步骤

### 步骤1: 检查conda安装

打开 **Anaconda Prompt** 或 **PowerShell**，检查conda是否已正确安装：

```bash
conda --version
```

如果显示版本号，说明conda已安装。如果未安装，请先安装 [Anaconda](https://www.anaconda.com/products/distribution) 或 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)。

### 步骤2: 创建conda虚拟环境

在项目根目录下，创建Python 3.9的虚拟环境（推荐使用Python 3.9，兼容性最好）：

```bash
# 进入项目目录
cd D:\LvZhiyuan\Documents\MCAM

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

### 步骤4: 安装PyTorch（GPU版本）

**重要**: 根据您的CUDA版本选择合适的PyTorch版本。

#### 4.1 检查CUDA版本

```bash
nvidia-smi
```

查看右上角显示的CUDA Version（例如：11.8, 12.1等）。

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

### 步骤5: 安装项目依赖

在项目根目录下，使用pip安装所有依赖：

```bash
# 确保在项目根目录
cd D:\LvZhiyuan\Documents\MCAM

# 安装依赖
pip install -r requirements.txt
```

### 步骤6: 安装nibabel（如果未自动安装）

nibabel用于读取NIfTI文件，确保已安装：

```bash
pip install nibabel
```

### 步骤7: 验证安装

运行以下命令验证所有依赖是否正确安装：

```bash
# 验证核心库
python -c "import torch; import numpy; import yaml; import nibabel; print('所有核心库导入成功！')"

# 验证项目模块
python -c "from models import TAMCAM; from models.baselines import UNet3D_TAMCAM; print('项目模块导入成功！')"
```

### 步骤8: 运行测试（可选）

运行模型测试以验证安装：

```bash
python tests/test_models.py
```

如果所有测试通过，说明安装成功。

## 🔧 常见问题解决

### 问题1: conda命令未找到

**解决方案**: 
- 确保使用 **Anaconda Prompt** 而不是普通的命令提示符
- 或者在PowerShell中初始化conda：`conda init powershell`，然后重启终端

### 问题2: CUDA不可用

**解决方案**:
1. 检查NVIDIA驱动是否正确安装：`nvidia-smi`
2. 确认安装的PyTorch版本与CUDA版本匹配
3. 重新安装匹配的PyTorch版本

### 问题3: 安装依赖时出现权限错误

**解决方案**:
- 以管理员身份运行Anaconda Prompt
- 或使用 `pip install --user -r requirements.txt`

### 问题4: nibabel导入失败

**解决方案**:
```bash
pip install --upgrade nibabel
```

### 问题5: 内存不足

**解决方案**:
- 减少batch_size（在configs/default.yaml中）
- 使用较小的target_shape（例如：[96, 96, 96]）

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

## ✅ 安装完成检查清单

- [ ] conda虚拟环境已创建并激活
- [ ] PyTorch已安装且CUDA可用
- [ ] 所有requirements.txt中的依赖已安装
- [ ] nibabel已安装
- [ ] 项目模块可以正常导入
- [ ] 测试脚本可以运行

## 🎯 下一步

安装完成后，您可以：

1. **准备数据**: 按照README.md中的数据准备说明组织BraTS数据集
2. **开始训练**: 运行 `python scripts/train.py --config configs/default.yaml`
3. **查看文档**: 阅读README.md了解项目详细使用方法

## 📞 获取帮助

如果遇到问题，请检查：
1. 所有依赖版本是否兼容
2. CUDA版本是否匹配
3. Python版本是否为3.8-3.10
4. 磁盘空间是否充足

祝您使用愉快！

