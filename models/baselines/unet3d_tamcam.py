"""
UNet3D + TA-MCAM集成模型

将TA-MCAM模块集成到多模态UNet3D中，实现完整的分割流程。
"""

import torch
import torch.nn as nn

from .multimodal_unet3d import MultiModalUNet3D
from ..mcam import TAMCAM


class UNet3D_TAMCAM(nn.Module):
    """
    UNet3D + TA-MCAM集成模型
    
    数据流：
    1. 多模态输入 -> UNet3D编码器（每个模态独立编码）
    2. 编码特征 -> TA-MCAM（模态补偿和增强）
    3. 增强特征 -> UNet3D解码器 -> 分割结果
    
    Args:
        num_modalities: 模态数量，默认为4
        base_channels: UNet3D基础通道数，默认为64
        num_levels: 编码器/解码器层数，默认为4
        out_channels: 输出类别数，默认为4
        tamcam_config: TA-MCAM配置字典
    """
    
    def __init__(
        self,
        num_modalities=4,
        base_channels=64,
        num_levels=4,
        out_channels=4,
        tamcam_config=None,
    ):
        super(UNet3D_TAMCAM, self).__init__()
        
        self.num_modalities = num_modalities
        self.base_channels = base_channels
        self.num_levels = num_levels
        
        # 创建多模态UNet3D编码器
        self.unet3d = MultiModalUNet3D(
            num_modalities=num_modalities,
            base_channels=base_channels,
            num_levels=num_levels,
            out_channels=out_channels,
        )
        
        # 获取编码器输出的通道数
        encoder_output_channels = self.unet3d.get_encoder_output_channels()
        
        # 创建TA-MCAM模块
        if tamcam_config is None:
            tamcam_config = {
                'in_channels': encoder_output_channels,
                'num_modalities': num_modalities,
                'num_regions': 3,
                'router_hidden_dim': 256,
                'num_heads': 8,
                'dropout': 0.1,
                'use_residual': True,
                'fusion_type': 'weighted_sum',
            }
        else:
            # 确保in_channels正确
            tamcam_config['in_channels'] = encoder_output_channels
            if 'num_modalities' not in tamcam_config:
                tamcam_config['num_modalities'] = num_modalities
        
        self.tamcam = TAMCAM(**tamcam_config)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm3d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, modalities, availability_mask=None, return_logits=False, return_region_weights=False):
        """
        前向传播
        
        Args:
            modalities: 多模态输入 [B, M, H, W, D]
            availability_mask: 模态可用性掩码 [B, M]
            return_logits: 是否返回logits
            return_region_weights: 是否返回区域权重（用于可视化）
        
        Returns:
            output: 分割结果 [B, out_channels, H, W, D]
            logits: 未归一化的logits（如果return_logits=True）
            region_weights: 区域权重 [B, 3]（如果return_region_weights=True）
        """
        # 步骤1: 通过UNet3D编码器编码多模态输入
        encoded_features = self.unet3d.encode(modalities, availability_mask)
        
        # 步骤2: 提取最深层特征用于TA-MCAM
        # encoded_features[-1] 是 [B, M, C, H, W, D]
        deepest_features = encoded_features[-1]
        
        # 步骤3: 通过TA-MCAM进行模态补偿和增强
        # 获取原始特征（用于残差连接）
        original_features = deepest_features.mean(dim=1)  # [B, C, H, W, D]
        
        # TA-MCAM处理
        enhanced_features, region_weights = self.tamcam(
            features=deepest_features,
            availability_mask=availability_mask,
            original_features=original_features,
        )  # enhanced_features: [B, C, H, W, D]
        
        # 步骤4: 将增强特征替换回编码特征列表
        # 需要将enhanced_features扩展回多模态格式 [B, M, C, H, W, D]
        # 这里我们复制增强特征到所有模态位置
        enhanced_features_expanded = enhanced_features.unsqueeze(1).expand(-1, self.num_modalities, -1, -1, -1, -1)
        encoded_features[-1] = enhanced_features_expanded
        
        # 步骤5: 通过UNet3D解码器生成分割结果
        output, logits = self.unet3d.decode(encoded_features)
        
        # 准备返回值
        result = [output]
        if return_logits:
            result.append(logits)
        if return_region_weights:
            result.append(region_weights)
        
        if len(result) == 1:
            return result[0]
        return tuple(result)
    
    def get_model_info(self):
        """获取模型信息"""
        encoder_channels = self.unet3d.get_encoder_output_channels()
        return {
            'num_modalities': self.num_modalities,
            'base_channels': self.base_channels,
            'num_levels': self.num_levels,
            'encoder_output_channels': encoder_channels,
            'tamcam_config': {
                'in_channels': encoder_channels,
                'num_modalities': self.num_modalities,
            },
        }


