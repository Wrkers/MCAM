# RFNet集成更新日志

## 更新概述

本次更新将RFNet作为主要基线模型，并创建了RFNet + TA-MCAM集成模型。UNet3D模型保留用于前期验证即插即用模块的有效性。

## 主要变更

### 1. 对接官方RFNet源码

- 在 `models/baselines/RFNet-main/` 内引入官方RFNet完整源码；
- **`models/baselines/layers/__init__.py`** 会优先动态加载 `RFNet-main/layers.py` 中的实现，若缺失则回退到精简版本；
- 通过 `.rfnet` 中的相对导入彻底消除手动修改 `sys.path` 的需求。

### 2. 创建RFNet + TA-MCAM集成模型

**`models/baselines/rfnet_tamcam.py`**:
- 集成RFNet编码器和TA-MCAM模块；
- 新增多层级插入策略：默认在 `x3` 与 `x4` 两个特征层同时插入 TA-MCAM，可按需扩展为任意组合；
- 区域权重以 dict 形式返回，便于可视化不同层级的补偿贡献。

### 3. 更新模型导入

**`models/baselines/__init__.py`**:
- 添加`RFNet_TAMCAM`导入
- 更新`__all__`列表

### 4. 更新训练/评估/可视化脚本

**`scripts/train.py`**, **`scripts/evaluate.py`**, **`scripts/visualize.py`**:
- 支持通过配置选择模型类型（`rfnet`或`unet3d`）
- 默认使用RFNet + TA-MCAM作为主要基线模型
- UNet3D保留用于前期验证

### 5. 更新配置文件

**`configs/default.yaml`**:
- 添加`model.type`字段，支持`'rfnet'`和`'unet3d'`
- 默认使用`'rfnet'`
- 添加`insert_position`配置（TA-MCAM插入位置）

### 6. 更新依赖和安装脚本

**`requirements.txt`**:
- 说明 UNet3D 与 RFNet 源码已随仓库提供，仅在需要切换官方仓库时才需额外安装

**`scripts/setup_env.sh`** 和 **`scripts/setup_env.bat`**:
- 更新验证命令，包含RFNet_TAMCAM导入测试

### 7. 更新测试文件

**`tests/test_models.py`**:
- 添加`test_rfnet_tamcam()`测试函数

### 8. 更新文档

**`README.md`**:
- 更新项目概述，说明基线模型定位
- 更新使用示例，突出RFNet + TA-MCAM作为主要模型
- 说明UNet3D仅用于前期验证

## 模型使用说明

### RFNet + TA-MCAM（主要基线模型）

```python
from models.baselines import RFNet_TAMCAM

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
    insert_position='x3_x4',
)
```

### UNet3D + TA-MCAM（前期验证用）

```python
from models.baselines import UNet3D_TAMCAM

model = UNet3D_TAMCAM(
    num_modalities=4,
    base_channels=64,
    num_levels=4,
    out_channels=4,
    tamcam_config={...},
)
```

## 配置说明

在`configs/default.yaml`中：

```yaml
model:
  type: 'rfnet'  # 或 'unet3d'
  num_classes: 4
  insert_position: 'x3_x4'  # TA-MCAM插入位置（仅RFNet，可选x1/x2/x3/x4/all组合）
  tamcam_kwargs:
    num_regions: 3
    router_hidden_dim: 256
    # ...
```

## 注意事项

1. **UNet3D依赖**: `3DUnetCNN` 源码已内置于 `models/baselines/3DUnetCNN-master/`，默认无需额外安装；
2. **RFNet layers**: 通过动态加载 `RFNet-main/layers.py`，保持与官方实现一致；
3. **模型选择**: 通过配置文件中的 `model.type` 字段选择 `rfnet` 或 `unet3d`；
4. **TA-MCAM插入位置**: 默认在 `x3` 与 `x4` 层同时插入，可通过 `insert_position` 调整为其他组合或 `all`。

## 后续工作

1. 进一步验证不同插入策略（例如 `x2+x3+x4`）的性能-计算权衡；
2. 针对多GPU/多机场景，探索更高效的路由权重同步策略；
3. 添加更多测试用例，确保模型在各种模态缺失情况下正常工作。

