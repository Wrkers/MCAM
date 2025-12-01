# TA-MCAM: 任务感知的模态补偿注意力模块

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)
## 📖 项目概述

TA-MCAM (Task-Aware Modality Compensation Attention Module) 是一个创新的即插即用模块，专门用于解决**不完全多模态脑肿瘤分割**中的核心挑战。

### 问题背景
- 临床实践中常因设备限制、扫描协议导致模态缺失
- 不同MRI序列对肿瘤子区域具有差异化诊断价值
- 现有方法在关键模态缺失时性能急剧下降

### 解决方案
通过动态路由控制器和区域特异性补偿机制，实现智能的模态补偿，提升模型在真实临床场景中的鲁棒性。
## ✨ 主要特性

- 🧠 **智能路由决策** - 基于输入特征动态分配计算资源
- 🏥 **临床导向设计** - 充分考虑模态间语义贡献差异
- 🔌 **即插即用** - 轻松集成到现有分割网络中
- ⚡ **高效计算** - 轻量级设计，推理开销最小化
- 📊 **可解释性强** - 提供路由决策可视化


### 环境要求
- Python 3.8+
- PyTorch 1.9+
- CUDA 11.0+ (GPU训练推荐)

### 内置基线源码
- `models/baselines/3DUnetCNN-master/`: 官方 3D U-Net (pytorch-3dunet) 代码，用于 UNet3D 基线及其 TA-MCAM 集成。
- `models/baselines/RFNet-main/`: 官方 RFNet 代码，实现多模态区域感知分割。
- 项目已自动将上述源码加入 Python 搜索路径，**无需额外 pip 安装** 即可使用。

### 模型架构说明
## 🏗️ 模型架构

### 整体设计理念
TA-MCAM采用"**即插即用增强**"的设计哲学，不替代现有模型，而是在其基础上增加智能补偿能力。

### 核心设计原则
- **非侵入式集成**: 保持基线模型结构完整
- **条件计算**: 根据输入动态调整计算路径
- **语义感知**: 针对不同任务优化补偿策略

### 核心组件
1. **动态路由控制器**
   - 输入：多模态特征 + 可用性掩码
   - 输出：区域权重 [W_WT, W_TC, W_ET]

2. **区域特异性补偿器**
   - WT补偿器：专注整个肿瘤区域
   - TC补偿器：专注肿瘤核心区域
   - ET补偿器：专注增强肿瘤区域

3. **加权融合层**
   - 基于路由权重的特征融合
   - 残差连接保证信息完整性
### 模型整体架构图
```ascii
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│  Flair  │    │   T1c   │    │   T1    │    │   T2    │
│ 模态数据 │    │ 模态数据 │    │ 模态数据│    │ 模态数据 │
└─────────┘    └─────────┘    └─────────┘    └─────────┘
      │              │              │              │
      ▼              ▼              ▼              ▼
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│ Flair   │    │ T1c     │    │ T1      │    │ T2      │
│ 编码器   │   │ 编码器   │    │ 编码器   │    │ 编码器  │
└─────────┘    └─────────┘    └─────────┘    └─────────┘
      │              │              │              │
      └──────────────┼──────────────┼──────────────┘
                     │
                     ▼
        ┌───────────────────────────────────┐
        │         TA-MCAM核心模块            │
        │                                   │
        │  ┌─────────────────────────────┐  │
        │  │      动态路由控制器          │  │
        │  │  ┌─────┐ ┌─────┐ ┌───────┐  │  │
        │  │  │全局 │ │路由  │ │模态掩码│  │  │
        │  │  │池化 │ │网络  │ │       │  │  │
        │  │  └─────┘ └─────┘ └───────┘  │  │
        │  └─────────────────────────────┘  │
        │                                   │
        │  ┌─────────────────────────────┐  │
        │  │    区域特异性补偿器          │  │
        │  │  ┌─────┐ ┌─────┐ ┌───────┐  │  │
        │  │  │WT   │ │TC   │ │ET     │  │  │
        │  │  │补偿器│ │补偿器││补偿器  │  │  │
        │  │  └─────┘ └─────┘ └───────┘  │  │
        │  └─────────────────────────────┘  │
        │                                   │
        │  ┌─────────────────────────────┐  │
        │  │       加权融合层             │  │
        │  │  ┌─────┐ ┌─────┐ ┌───────┐  │  │
        │  │  │WT×  │ │TC×  │ │ET×    │  │  │
        │  │  │权重 │ │权重  │ │权重   │  │  │
        │  │  └─────┘ └─────┘ └───────┘  │  │
        │  └─────────────────────────────┘  │
        └───────────────────────────────────┘
                     │
                     ▼
              ┌─────────────┐
              │  融合解码器  │
              │ 上采样+卷积  │
              └─────────────┘
                     │
                     ▼
                ┌─────────┐
                │  输出层  │
                │ Softmax │
                └─────────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │       多类分割结果       │
        │ 背景/NCR·NET/ED/ET概率图 │
        └─────────────────────────┘
```





### 动态路由控制器 (详细架构)

```ascii
┌─────────────────────────────────────────┐
│ 输入: [F_T1, F_T1ce, F_T2, F_Flair]     │
├─────────────────────────────────────────┤
│ 步骤1: 全局特征池化                       │
│   ├─ 自适应平均池化 → [B, M, C]          │
│   └─ 统计信息提取                        │
├─────────────────────────────────────────┤
│ 步骤2: 可用性处理                         │
│   ├─ 掩码应用: 特征 × 可用性掩码          │
│   └─ 缺失模态特征置零                     │
├─────────────────────────────────────────┤
│ 步骤3: 路由决策                           │
│   ├─ 特征扁平化 → [B, M×C]               │
│   ├─ 拼接可用性信息 → [B, M×C + M]       │
│   ├─ MLP网络: [256] → [128] → [3]        │
│   └─ Softmax归一化 → [W_WT, W_TC, W_ET]  │
└─────────────────────────────────────────┘
```
### 📊 数据流描述

#### 前向传播流程
1. **输入阶段**
   ```python
   # 输入格式
   modalities = {
       't1': tensor[B, 1, H, W, D],      # T1序列
       't1ce': tensor[B, 1, H, W, D],    # 对比增强T1
       't2': tensor[B, 1, H, W, D],      # T2序列  
       'flair': tensor[B, 1, H, W, D]    # FLAIR序列
   }
   availability_mask = tensor[B, 4]      # 模态可用性
   
2. **特征提取阶段**
     # 基线模型编码
   ```python
   features = baseline_encoder(modalities)
   # 输出: [f_t1, f_t1ce, f_t2, f_flair] 每个形状 [B, C, H', W', D']

3.**TA-MCAM处理阶段**
   ```python
   # 动态路由
   region_weights = dynamic_router(features, availability_mask)
   # 输出: tensor[B, 3] - [weight_wt, weight_tc, weight_et]

   # 区域补偿 (并行)
   wt_features = wt_compensator(features)  # 整个肿瘤
   tc_features = tc_compensator(features)  # 肿瘤核心
   et_features = et_compensator(features)  # 增强肿瘤

   # 加权融合
   enhanced_features = weighted_fusion(
       [wt_features, tc_features, et_features], 
       region_weights
   )
   ```
4.**输出阶段**
```python
# 基线模型解码
segmentation = baseline_decoder(enhanced_features)
# 输出: tensor[B, 4, H, W, D] - [背景, WT, TC, ET]
```

## 📁 项目结构
```ascii
TA-MCAM/
├── models/                 # 模型定义
│   ├── __init__.py
│   ├── dynamic_router.py   # 动态路由控制器
│   ├── weighted_fusion.py  # 加权融合层
│   ├── region_compensator.py  # 区域特异性补偿器
│   ├── mcam.py         # 完整MCAM模块
│   └── baselines/         # 基线模型实现
│       ├── __init__.py
│       ├── rfnet.py       # RFNet基线模型
│       ├── mmformer.py    # mmFormer基线模型  
│       ├── unet3d.py      # 3D U-Net基线模型
│       └── enhanced/      # 增强版模型
│           ├── rfnet_tamcam.py    # RFNet + TA-MCAM
│           ├── mmformer_tamcam.py # mmFormer + TA-MCAM
│           └── unet3d_tamcam.py   # 3D U-Net + TA-MCAM
├── data/                  # 数据处理
│   ├── __init__.py
│   ├── dataloader.py      # 数据加载器
│   └── preprocess.py      # 数据预处理
├── configs/               # 配置文件
│   ├── default.yaml       # 默认配置
│   ├── train_brats.yaml   # BraTS训练配置
│   └── model/             # 模型配置
│       ├── rfnet.yaml
│       ├── mmformer.yaml
│       ├── unet3d.yaml
│       └── tamcam.yaml
├── scripts/               # 实用脚本
│   ├── train.py          # 训练脚本
│   ├── evaluate.py       # 评估脚本
│   └── visualize.py      # 可视化脚本
├── trainers/              # 训练器
│   ├── base_trainer.py   # 基础训练器
│   ├── rfnet_trainer.py  # RFNet训练器
│   └── mcam_trainer.py # MCAM训练器
├── utils/                 # 工具函数
│   ├── metrics.py        # 评估指标
│   ├── logger.py         # 日志记录
│   └── visualization.py  # 可视化工具
├── experiments/           # 实验配置
│   ├── ablation/         # 消融实验配置
│   ├── comparison/       # 对比实验配置
│   └── clinical/         # 临床场景实验配置
├── tests/                 # 测试代码
│   ├── test_models.py    # 模型测试
│   ├── test_data.py      # 数据测试
│   └── test_integration.py # 集成测试
├── docs/                  # 文档
│   ├── installation.md   # 安装指南
│   ├── tutorial.md       # 使用教程
│   └── api_reference.md  # API参考
├── requirements.txt       # 项目依赖
├── setup.py              # 安装脚本
└── README.md             # 项目说明
```

## 🚀 快速开始

### 安装

**推荐使用conda创建虚拟环境进行安装**，详细步骤请参考：
- [Windows安装指南](docs/installation_windows.md)
- [Linux安装指南](docs/installation_linux.md)

**快速安装方式：**

**方式1: 使用自动化脚本（推荐）**
```bash
# Linux
bash scripts/setup_env.sh

# Windows
scripts\setup_env.bat
```

**方式2: 手动安装（如果已配置好环境）**
```bash
# 1. 创建conda环境
conda create -n tamcam python=3.9 -y
conda activate tamcam

# 2. 安装PyTorch（根据CUDA版本选择）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 3. 安装项目依赖
pip install -r requirements.txt

# 4. 验证安装
python -c "from models import TAMCAM; print('安装成功！')"
```

**方式3: 仅安装依赖（如果已有PyTorch环境）**
```bash
pip install -r requirements.txt
```

### 数据准备

准备BraTS格式的数据集，目录结构如下：
```
data/brats/
├── train/
│   ├── case_001/
│   │   ├── flair.nii.gz
│   │   ├── t1ce.nii.gz
│   │   ├── t1.nii.gz
│   │   ├── t2.nii.gz
│   │   └── seg.nii.gz
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

修改 `configs/default.yaml` 中的 `data_root` 路径。

### 训练

**单GPU训练：**
```bash
python scripts/train.py --config configs/default.yaml
```

**多GPU分布式训练（Linux）：**
```bash
bash scripts/run_distributed_train.sh
```

**多GPU分布式训练（Windows）：**
```bash
scripts\run_distributed_train.bat
```

或者使用torchrun：
```bash
torchrun --nproc_per_node=4 scripts/train.py --config configs/default.yaml
```

### 评估

```bash
python scripts/evaluate.py --config configs/default.yaml --checkpoint ./checkpoints/best_model.pth
```

### 可视化测试结果

```bash
python scripts/visualize.py --config configs/default.yaml --checkpoint ./checkpoints/best_model.pth --output_dir ./test_results --save_nifti
```

## 💡 使用示例

### 基本使用

```python
import torch
from models import TAMCAM

# 创建TA-MCAM模块
tamcam = TAMCAM(
    in_channels=64,  # 特征提取后的通道数
    num_modalities=4,
    num_regions=3,
)

# 准备输入
features = torch.randn(2, 4, 64, 128, 128, 128)  # [B, M, C, H, W, D]
availability_mask = torch.ones(2, 4)  # [B, M]，1表示可用

# 前向传播
enhanced_features, region_weights = tamcam(features, availability_mask)

print(f"增强特征形状: {enhanced_features.shape}")  # [B, C, H, W, D]
print(f"区域权重形状: {region_weights.shape}")    # [B, 3]
```

### 使用RFNet + TA-MCAM集成模型（主要基线模型）

项目提供了完整的RFNet + TA-MCAM集成模型作为主要基线，**默认会在`x3`与`x4`两层同时插入TA-MCAM**，兼顾精度与计算开销：

```python
from models.baselines import RFNet_TAMCAM

# 创建模型
model = RFNet_TAMCAM(
    num_cls=4,
    tamcam_config={
        'num_regions': 3,
        'router_hidden_dim': 256,
        'num_heads': 8,
        'dropout': 0.1,
        'use_residual': True,
        'fusion_type': 'weighted_sum',
    },
    insert_position='x3_x4',  # TA-MCAM插入位置，可按需配置
)

# 前向传播
modalities = torch.randn(2, 4, 128, 128, 128)  # [B, M, H, W, D]
availability_mask = torch.ones(2, 4)  # [B, M]

output, logits, region_weights = model(
    modalities,
    availability_mask,
    return_logits=True,
    return_region_weights=True,
)

# 区域权重以字典形式返回，包含各插入层级
print(region_weights['x3'].shape)  # -> torch.Size([B, 3])
```

### 使用UNet3D + TA-MCAM集成模型（前期验证用）

UNet3D模型仅用于前期验证即插即用模块的有效性：

```python
from models.baselines import UNet3D_TAMCAM

# 创建模型
model = UNet3D_TAMCAM(
    num_modalities=4,
    base_channels=64,
    num_levels=4,
    out_channels=4,
    tamcam_config={
        'num_regions': 3,
        'router_hidden_dim': 256,
        'num_heads': 8,
        'dropout': 0.1,
        'use_residual': True,
        'fusion_type': 'weighted_sum',
    }
)
```

## 📊 核心模块说明

### 1. 动态路由控制器 (DynamicRouter)

- **功能**: 分析输入的多模态特征和模态可用性，动态生成区域特异性权重
- **输入**: 多模态特征 [B, M, C, H, W, D] + 可用性掩码 [B, M]
- **输出**: 区域权重 [B, 3] (WT, TC, ET)

### 2. 区域特异性补偿器 (RegionCompensator)

- **功能**: 通过交叉注意力机制动态重新加权可用模态，实现模态缺失补偿
- **类型**: 
  - `WTCompensator`: 整个肿瘤区域补偿器
  - `TCCompensator`: 肿瘤核心区域补偿器
  - `ETCompensator`: 增强肿瘤区域补偿器

### 3. 加权融合层 (WeightedFusion)

- **功能**: 根据路由权重融合不同区域补偿器的输出特征
- **特点**: 支持残差连接，保证信息完整性

## 🔧 配置说明

主要配置项在 `configs/default.yaml` 中：

- **数据配置**: 数据路径、模态列表、归一化方法等
- **模型配置**: 通道数、注意力头数、dropout等
- **训练配置**: batch size、学习率、训练轮数等

## 📈 评估指标

项目支持以下评估指标：
- **Dice系数**: 用于评估分割精度
- **Recall（敏感性）**: 用于评估漏检率
- **Hausdorff距离 (HD95)**: 用于评估边界精度
- **平均表面距离 (ASD)**: 用于评估边界精度
- 各类别（WT, TC, ET）的独立指标

## 🎯 训练特性

- **混合精度训练 (AMP)**: 加速训练，减少显存占用
- **分布式训练**: 支持多GPU并行训练
- **组合损失函数**: Dice Loss + CrossEntropy Loss，可配置权重
- **学习率调度**: 支持StepLR和CosineAnnealingLR

## ⚠️ 注意事项

1. **特征提取**: TA-MCAM作用于特征提取后的特征，需要先通过基线模型的编码器
2. **模态顺序**: 默认模态顺序为 [FLAIR, T1ce, T1, T2]，确保数据加载时保持一致
3. **内存使用**: 3D医学图像内存占用较大，建议根据GPU内存调整batch size
4. **数据格式**: 当前实现假设使用NIfTI格式，需要安装nibabel库

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

## 📧 联系方式

如有问题，请通过Issue联系。
