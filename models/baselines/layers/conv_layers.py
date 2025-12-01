"""
卷积层模块

提供RFNet所需的通用3D卷积层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def general_conv3d(
    in_channels,
    out_channels,
    k_size=3,
    stride=1,
    padding=1,
    pad_type='reflect',
    bias=True,
):
    """
    通用3D卷积层
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        k_size: 卷积核大小
        stride: 步长
        padding: 填充大小
        pad_type: 填充类型，'reflect' 或 'zero'
        bias: 是否使用偏置
    
    Returns:
        conv_layer: 卷积层模块
    """
    if pad_type == 'reflect':
        # 使用反射填充
        return nn.Sequential(
            nn.ReflectionPad3d(padding),
            nn.Conv3d(in_channels, out_channels, kernel_size=k_size, stride=stride, padding=0, bias=bias)
        )
    else:
        # 使用零填充
        return nn.Conv3d(in_channels, out_channels, kernel_size=k_size, stride=stride, padding=padding, bias=bias)

