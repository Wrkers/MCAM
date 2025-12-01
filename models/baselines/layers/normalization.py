"""
归一化层模块

提供RFNet所需的归一化层
"""

import torch.nn as nn


def normalization(channels, norm_type='group', num_groups=8):
    """
    归一化层工厂函数
    
    Args:
        channels: 通道数
        norm_type: 归一化类型，'group', 'batch', 'instance', 或 None
        num_groups: GroupNorm的组数（当norm_type='group'时）
    
    Returns:
        norm_layer: 归一化层模块
    """
    if norm_type == 'group':
        return nn.GroupNorm(num_groups, channels)
    elif norm_type == 'batch':
        return nn.BatchNorm3d(channels)
    elif norm_type == 'instance':
        return nn.InstanceNorm3d(channels)
    elif norm_type is None:
        return nn.Identity()
    else:
        raise ValueError(f"不支持的归一化类型: {norm_type}")

