"""
RFNet + TA-MCAM集成模型

将TA-MCAM模块集成到RFNet中，实现完整的分割流程。
RFNet作为主要基线模型，TA-MCAM作为即插即用模块增强其模态缺失处理能力。

数据流：
1. 多模态输入 -> RFNet编码器（每个模态独立编码）
2. 编码特征 -> TA-MCAM（模态补偿和增强）
3. 增强特征 -> RFNet解码器 -> 分割结果
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List

from .rfnet import Model as RFNet
from ..mcam import TAMCAM


class RFNet_TAMCAM(nn.Module):
    """
    RFNet + TA-MCAM集成模型
    
    Args:
        num_cls: 输出类别数，默认为4
        tamcam_config: TA-MCAM配置字典
        insert_position: TA-MCAM插入位置，'x4'（最深层）或 'all'（所有层），默认为'x4'
    """
    
    LEVEL_CHANNELS = {
        'x1': 16,
        'x2': 32,
        'x3': 64,
        'x4': 128,
    }
    
    def __init__(
        self,
        num_cls=4,
        tamcam_config=None,
        insert_position='x3_x4',
    ):
        super(RFNet_TAMCAM, self).__init__()
        
        self.num_cls = num_cls
        self.insert_position = insert_position
        
        # 创建RFNet的各个组件
        # 注意：我们直接实例化RFNet然后提取组件，避免重复创建
        rfnet_base = RFNet(num_cls=num_cls)
        self.flair_encoder = rfnet_base.flair_encoder
        self.t1ce_encoder = rfnet_base.t1ce_encoder
        self.t1_encoder = rfnet_base.t1_encoder
        self.t2_encoder = rfnet_base.t2_encoder
        self.decoder_fuse = rfnet_base.decoder_fuse
        
        # 解析需要插入TA-MCAM的层级
        self.active_levels = self._parse_insert_positions(insert_position)
        
        # 创建基础配置
        base_config = tamcam_config.copy() if tamcam_config else {}
        base_config.setdefault('num_modalities', 4)
        base_config.setdefault('num_regions', 3)
        base_config.setdefault('router_hidden_dim', 256)
        base_config.setdefault('num_heads', 8)
        base_config.setdefault('dropout', 0.1)
        base_config.setdefault('use_residual', True)
        base_config.setdefault('fusion_type', 'weighted_sum')
        
        # 为各层级构建独立的TA-MCAM
        self.tamcam_modules = nn.ModuleDict()
        for level in self.active_levels:
            config = base_config.copy()
            config['in_channels'] = self.LEVEL_CHANNELS[level]
            self.tamcam_modules[level] = TAMCAM(**config)
        
        # 训练模式标志
        self.is_training = False
        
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
    
    def forward(self, x, mask, return_logits=False, return_region_weights=False):
        """
        前向传播
        
        Args:
            x: 多模态输入 [B, M, H, W, D]，其中M=4（FLAIR, T1ce, T1, T2）
            mask: 模态可用性掩码 [B, M]
            return_logits: 是否返回logits
            return_region_weights: 是否返回区域权重（用于可视化）
        
        Returns:
            output: 分割结果 [B, num_cls, H, W, D]
            logits: 未归一化的logits（如果return_logits=True）
            region_weights: 区域权重 [B, 3]（如果return_region_weights=True）
        """
        # 步骤1: 通过RFNet编码器编码多模态输入
        flair_x1, flair_x2, flair_x3, flair_x4 = self.flair_encoder(x[:, 0:1, :, :, :])
        t1ce_x1, t1ce_x2, t1ce_x3, t1ce_x4 = self.t1ce_encoder(x[:, 1:2, :, :, :])
        t1_x1, t1_x2, t1_x3, t1_x4 = self.t1_encoder(x[:, 2:3, :, :, :])
        t2_x1, t2_x2, t2_x3, t2_x4 = self.t2_encoder(x[:, 3:4, :, :, :])
        
        # 步骤2: 堆叠各层特征 [B, M, C, H, W, D]
        x1 = torch.stack((flair_x1, t1ce_x1, t1_x1, t2_x1), dim=1)  # [B, 4, C1, H1, W1, D1]
        x2 = torch.stack((flair_x2, t1ce_x2, t1_x2, t2_x2), dim=1)  # [B, 4, C2, H2, W2, D2]
        x3 = torch.stack((flair_x3, t1ce_x3, t1_x3, t2_x3), dim=1)  # [B, 4, C3, H3, W3, D3]
        x4 = torch.stack((flair_x4, t1ce_x4, t1_x4, t2_x4), dim=1)  # [B, 4, C4, H4, W4, D4]
        
        # 步骤3: 通过TA-MCAM进行模态补偿和增强
        feature_map = {'x1': x1, 'x2': x2, 'x3': x3, 'x4': x4}
        region_weights_dict: Dict[str, torch.Tensor] = {}
        
        for level, module in self.tamcam_modules.items():
            level_features = feature_map[level]  # [B, 4, C, H, W, D]
            original = level_features.mean(dim=1)  # [B, C, H, W, D]
            
            enhanced, weights = module(
                features=level_features,
                availability_mask=mask,
                original_features=original,
            )
            # 保存区域权重
            region_weights_dict[level] = weights
            
            # 将增强特征扩展回多模态格式
            enhanced_expanded = enhanced.unsqueeze(1).expand_as(level_features)
            feature_map[level] = enhanced_expanded
        
        x1, x2, x3, x4 = feature_map['x1'], feature_map['x2'], feature_map['x3'], feature_map['x4']
        
        # 步骤4: 通过RFNet解码器生成分割结果
        # decoder_fuse期望的输入格式是 [B, M, C, H, W, D] 的多模态特征
        # 我们的x4已经通过TA-MCAM增强，直接传入decoder
        output, prm_preds = self.decoder_fuse(x1, x2, x3, x4, mask)
        
        # decoder_fuse返回的是softmax后的概率，我们需要logits
        # 为了获取logits，我们通过逆操作（近似）
        logits = torch.log(output + 1e-8)  # 从概率转回logits（近似）
        
        # 准备返回值
        result = [output]
        if return_logits:
            result.append(logits)
        if return_region_weights:
            result.append(region_weights_dict)
        
        if len(result) == 1:
            return result[0]
        return tuple(result)
    
    def get_model_info(self):
        """获取模型信息"""
        return {
            'num_cls': self.num_cls,
            'insert_position': self.insert_position,
            'active_levels': self.active_levels,
            'tamcam_levels': {level: self.LEVEL_CHANNELS[level] for level in self.active_levels},
        }
    
    def _parse_insert_positions(self, insert_position) -> List[str]:
        """解析插入位置配置，返回有效层级列表"""
        if isinstance(insert_position, str):
            normalized = insert_position.lower().replace('+', ',').replace('-', ',')
            if normalized.strip() == 'all':
                tokens = list(self.LEVEL_CHANNELS.keys())
            else:
                tokens = [token.strip() for token in normalized.split(',') if token.strip()]
        elif isinstance(insert_position, (list, tuple, set)):
            tokens = [str(token).strip().lower() for token in insert_position if str(token).strip()]
        else:
            raise ValueError(f"不支持的insert_position类型: {type(insert_position)}")
        
        levels: List[str] = []
        for token in tokens:
            if not token:
                continue
            level = token if token.startswith('x') else f'x{token}'
            if level not in self.LEVEL_CHANNELS:
                raise ValueError(f"无效的插入层级: {token}，可选项: {list(self.LEVEL_CHANNELS.keys())}")
            if level not in levels:
                levels.append(level)
        
        if not levels:
            raise ValueError("insert_position 至少需要包含一个有效层级")
        return levels

