"""
区域感知模态融合模块

用于RFNet的区域感知模态融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionAwareModalFusion(nn.Module):
    """
    区域感知模态融合模块
    
    根据区域概率图（PRM）和模态可用性掩码，进行区域感知的模态融合
    """
    
    def __init__(self, in_channel, num_cls=4):
        super(RegionAwareModalFusion, self).__init__()
        self.in_channel = in_channel
        self.num_cls = num_cls
        
        # 模态融合网络
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(in_channel, in_channel, kernel_size=3, padding=1),
            nn.GroupNorm(8, in_channel),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x, prm, mask):
        """
        区域感知模态融合
        
        Args:
            x: 输入特征 [B, M, C, H, W, D] 或 [B, C, H, W, D]
            prm: 区域概率图 [B, num_cls, H, W, D]
            mask: 模态可用性掩码 [B, M]
        
        Returns:
            fused: 融合后的特征 [B, C, H, W, D]
        """
        # 处理输入格式
        if x.dim() == 6:
            # [B, M, C, H, W, D] -> 需要融合多模态
            B, M, C, H, W, D = x.shape
            
            # 应用模态可用性掩码
            if mask.dim() == 2:
                mask_expanded = mask.view(B, M, 1, 1, 1, 1)  # [B, M, 1, 1, 1, 1]
                x = x * mask_expanded
            
            # 融合多模态特征（加权平均）
            x = x.mean(dim=1)  # [B, C, H, W, D]
        else:
            # 已经是 [B, C, H, W, D] 格式
            pass
        
        # 使用PRM加权特征
        # prm: [B, num_cls, H, W, D]
        # 使用PRM的加权平均
        prm_weighted = prm.mean(dim=1, keepdim=True)  # [B, 1, H, W, D]
        
        # 应用PRM权重
        weighted_x = x * prm_weighted
        
        # 融合
        fused = self.fusion_conv(weighted_x)
        
        return fused


def region_aware_modal_fusion(in_channel, num_cls=4):
    """
    创建区域感知模态融合模块
    
    Args:
        in_channel: 输入通道数
        num_cls: 类别数
    
    Returns:
        RegionAwareModalFusion实例
    """
    return RegionAwareModalFusion(in_channel, num_cls)

