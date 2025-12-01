"""
TA-MCAM (Task-Aware Modality Compensation Attention Module) 完整模块

该模块整合了动态路由控制器、区域特异性补偿器和加权融合层，实现了
完整的数据流：数据输入->动态路由控制器->区域特异补偿器->融合模块->残差链接

设计特点：
1. 即插即用：可以轻松集成到现有的分割网络中
2. 动态路由：根据输入模态组合动态激活不同的补偿路径
3. 区域特异性：针对不同肿瘤区域使用专用补偿器
4. 残差连接：保证信息完整性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_router import DynamicRouter
from .region_compensator import WTCompensator, TCCompensator, ETCompensator
from .weighted_fusion import WeightedFusion


class TAMCAM(nn.Module):
    """
    TA-MCAM (Task-Aware Modality Compensation Attention Module)
    
    完整的模态补偿注意力模块，整合了动态路由、区域补偿和特征融合功能。
    
    Args:
        in_channels (int): 输入特征通道数
        num_modalities (int): 模态数量，默认为4（FLAIR, T1ce, T1, T2）
        num_regions (int): 区域数量，默认为3（WT, TC, ET）
        router_hidden_dim (int): 路由控制器隐藏层维度，默认为256
        num_heads (int): 交叉注意力头数，默认为8
        dropout (float): Dropout概率，默认为0.1
        use_residual (bool): 是否使用残差连接，默认为True
        fusion_type (str): 融合类型，'weighted_sum' 或 'attention'，默认为'weighted_sum'
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        num_regions: int = 3,
        router_hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_residual: bool = True,
        fusion_type: str = 'weighted_sum',
    ):
        super(TAMCAM, self).__init__()
        
        self.in_channels = in_channels
        self.num_modalities = num_modalities
        self.num_regions = num_regions
        self.use_residual = use_residual
        
        # 动态路由控制器
        # 分析模态组合与内容特征，生成区域权重
        self.dynamic_router = DynamicRouter(
            in_channels=in_channels,
            num_modalities=num_modalities,
            hidden_dim=router_hidden_dim,
            num_regions=num_regions,
        )
        
        # 区域特异性补偿器
        # WT补偿器：专注整个肿瘤区域
        self.wt_compensator = WTCompensator(
            in_channels=in_channels,
            num_modalities=num_modalities,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # TC补偿器：专注肿瘤核心区域
        self.tc_compensator = TCCompensator(
            in_channels=in_channels,
            num_modalities=num_modalities,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # ET补偿器：专注增强肿瘤区域
        self.et_compensator = ETCompensator(
            in_channels=in_channels,
            num_modalities=num_modalities,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # 加权融合层
        # 基于路由权重融合区域补偿特征
        self.weighted_fusion = WeightedFusion(
            in_channels=in_channels,
            num_regions=num_regions,
            use_residual=use_residual,
            fusion_type=fusion_type,
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        features: torch.Tensor,
        availability_mask: torch.Tensor,
        original_features: torch.Tensor = None,
    ) -> tuple:
        """
        前向传播
        
        完整的数据流：
        1. 动态路由控制器分析模态组合与内容特征
        2. 区域特异性补偿器生成补偿特征
        3. 加权融合层融合补偿特征
        4. 残差连接（如果启用）
        
        Args:
            features: 多模态特征 [B, M, C, H, W, D]
                    其中B是batch size，M是模态数，C是通道数，H/W/D是空间维度
            availability_mask: 模态可用性掩码 [B, M]
                             1表示可用，0表示缺失
            original_features: 原始特征 [B, C, H, W, D]，用于残差连接（可选）
                             如果为None，将从features中提取（取第一个可用模态或平均）
        
        Returns:
            enhanced_features: 增强后的特征 [B, C, H, W, D]
            region_weights: 区域权重 [B, num_regions]，用于可视化和分析
        """
        try:
            # 验证输入
            if features.dim() != 6:
                raise ValueError(f"特征维度应为6维 [B, M, C, H, W, D]，实际为 {features.dim()} 维")
            
            B, M, C, H, W, D = features.shape
            
            if availability_mask.shape != (B, M):
                raise ValueError(
                    f"可用性掩码形状应为 [B, M] = [{B}, {M}]，实际为 {availability_mask.shape}"
                )
            
            # 步骤1: 动态路由控制器
            # 分析模态组合与内容特征，生成区域权重
            region_weights = self.dynamic_router(features, availability_mask)  # [B, num_regions]
            
            # 步骤2: 区域特异性补偿器（并行处理）
            # WT补偿器：专注整个肿瘤区域
            wt_features = self.wt_compensator(features, availability_mask)  # [B, C, H, W, D]
            
            # TC补偿器：专注肿瘤核心区域
            tc_features = self.tc_compensator(features, availability_mask)  # [B, C, H, W, D]
            
            # ET补偿器：专注增强肿瘤区域
            et_features = self.et_compensator(features, availability_mask)  # [B, C, H, W, D]
            
            # 步骤3: 加权融合层
            # 如果未提供原始特征，从输入特征中提取
            if original_features is None:
                # 使用第一个可用模态的特征，或所有可用模态的平均
                # 找到第一个可用模态
                first_available = None
                for m in range(M):
                    if availability_mask[:, m].any():  # 至少有一个样本该模态可用
                        first_available = m
                        break
                
                if first_available is not None:
                    # 使用第一个可用模态的特征
                    original_features = features[:, first_available, :, :, :, :]  # [B, C, H, W, D]
                else:
                    # 如果所有模态都缺失（不应该发生），使用所有模态的平均
                    original_features = features.mean(dim=1)  # [B, C, H, W, D]
            
            # 融合区域补偿特征
            enhanced_features = self.weighted_fusion(
                region_features=[wt_features, tc_features, et_features],
                region_weights=region_weights,
                original_features=original_features,
            )  # [B, C, H, W, D]
            
            return enhanced_features, region_weights
            
        except Exception as e:
            print(f"[TAMCAM] 前向传播错误: {str(e)}")
            print(f"  输入特征形状: {features.shape if features is not None else 'None'}")
            print(f"  可用性掩码形状: {availability_mask.shape if availability_mask is not None else 'None'}")
            print(f"  原始特征形状: {original_features.shape if original_features is not None else 'None'}")
            import traceback
            traceback.print_exc()
            raise
    
    def get_compensation_paths(self, availability_mask: torch.Tensor) -> dict:
        """
        获取当前模态组合下的补偿路径信息
        
        Args:
            availability_mask: 模态可用性掩码 [B, M]
        
        Returns:
            paths_info: 包含补偿路径信息的字典
        """
        B = availability_mask.shape[0]
        
        # 统计可用模态
        available_modalities = []
        for b in range(B):
            available = [i for i in range(self.num_modalities) if availability_mask[b, i] > 0]
            available_modalities.append(available)
        
        paths_info = {
            'available_modalities': available_modalities,
            'num_available': [len(avail) for avail in available_modalities],
        }
        
        return paths_info


def create_tamcam(config: dict) -> TAMCAM:
    """
    根据配置创建TA-MCAM模块
    
    Args:
        config: 配置字典，包含以下键：
            - in_channels: 特征通道数（必需）
            - num_modalities: 模态数量（可选，默认4）
            - num_regions: 区域数量（可选，默认3）
            - router_hidden_dim: 路由控制器隐藏层维度（可选，默认256）
            - num_heads: 注意力头数（可选，默认8）
            - dropout: Dropout概率（可选，默认0.1）
            - use_residual: 是否使用残差连接（可选，默认True）
            - fusion_type: 融合类型（可选，默认'weighted_sum'）
    
    Returns:
        TAMCAM实例
    """
    return TAMCAM(
        in_channels=config['in_channels'],
        num_modalities=config.get('num_modalities', 4),
        num_regions=config.get('num_regions', 3),
        router_hidden_dim=config.get('router_hidden_dim', 256),
        num_heads=config.get('num_heads', 8),
        dropout=config.get('dropout', 0.1),
        use_residual=config.get('use_residual', True),
        fusion_type=config.get('fusion_type', 'weighted_sum'),
    )

