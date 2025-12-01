"""
PRM (Probabilistic Region Map) 生成器模块

用于生成区域概率图，用于RFNet的区域感知模态融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PRMGenerator(nn.Module):
    """
    PRM生成器基类
    
    用于生成区域概率图，指导模态融合
    """
    
    def __init__(self, in_channel, num_cls=4):
        super(PRMGenerator, self).__init__()
        self.num_cls = num_cls
        
        # 生成区域概率图的网络
        self.conv = nn.Sequential(
            nn.Conv3d(in_channel, in_channel // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, in_channel // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channel // 2, num_cls, kernel_size=1, padding=0),
        )
        
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x, *args):
        """
        Args:
            x: 输入特征 [B, C, H, W, D]
            *args: 其他参数（用于兼容不同接口）
        
        Returns:
            prm: 区域概率图 [B, num_cls, H, W, D]
        """
        prm = self.conv(x)
        prm = self.softmax(prm)
        return prm


def prm_generator(in_channel, num_cls=4):
    """
    创建PRM生成器
    
    Args:
        in_channel: 输入通道数
        num_cls: 类别数
    
    Returns:
        PRMGenerator实例
    """
    return PRMGenerator(in_channel, num_cls)


def prm_generator_laststage(in_channel, num_cls=4):
    """
    创建最后一层的PRM生成器（与prm_generator相同，但接口可能不同）
    
    Args:
        in_channel: 输入通道数
        num_cls: 类别数
    
    Returns:
        PRMGenerator实例
    """
    return PRMGenerator(in_channel, num_cls)

