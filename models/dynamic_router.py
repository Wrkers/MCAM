"""
动态路由控制器模块

该模块负责分析输入的多模态特征和模态可用性，动态决定不同区域补偿器的权重。
根据模态组合和内容特征，为WT、TC、ET三个区域分配不同的权重。

设计思路：
1. 全局特征池化：提取多模态特征的全局统计信息
2. 可用性处理：结合模态可用性掩码，处理缺失模态
3. 路由决策：通过MLP网络生成区域权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicRouter(nn.Module):
    """
    动态路由控制器
    
    根据输入的多模态特征和模态可用性，动态生成区域特异性权重。
    
    Args:
        in_channels (int): 每个模态的特征通道数
        num_modalities (int): 模态数量，默认为4（FLAIR, T1ce, T1, T2）
        hidden_dim (int): 隐藏层维度，默认为256
        num_regions (int): 区域数量，默认为3（WT, TC, ET）
        pool_size (int): 全局池化后的空间维度，默认为1（全局平均池化）
    
    Input:
        features (torch.Tensor): 多模态特征，形状为 [B, M, C, H, W, D]
                                其中B是batch size，M是模态数，C是通道数
        availability_mask (torch.Tensor): 模态可用性掩码，形状为 [B, M]
                                        1表示可用，0表示缺失
    
    Output:
        region_weights (torch.Tensor): 区域权重，形状为 [B, num_regions]
                                      每个值表示对应区域补偿器的重要性
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        hidden_dim: int = 256,
        num_regions: int = 3,
        pool_size: int = 1,
    ):
        super(DynamicRouter, self).__init__()
        
        self.in_channels = in_channels
        self.num_modalities = num_modalities
        self.hidden_dim = hidden_dim
        self.num_regions = num_regions
        self.pool_size = pool_size
        
        # 全局特征池化层 - 自适应池化到固定尺寸
        # 使用自适应平均池化提取全局特征
        self.global_pool = nn.AdaptiveAvgPool3d(pool_size)
        
        # 特征扁平化后的维度：M * C * pool_size^3
        feature_dim = num_modalities * in_channels * (pool_size ** 3)
        # 加上模态可用性信息：M
        input_dim = feature_dim + num_modalities
        
        # 路由决策网络（MLP）
        # 第一层：特征提取
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.1)
        
        # 第二层：特征压缩
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.1)
        
        # 输出层：生成区域权重
        self.fc3 = nn.Linear(hidden_dim // 2, num_regions)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        features: torch.Tensor,
        availability_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            features: 多模态特征 [B, M, C, H, W, D]
            availability_mask: 模态可用性掩码 [B, M]
        
        Returns:
            region_weights: 区域权重 [B, num_regions]，经过softmax归一化
        """
        try:
            B, M, C, H, W, D = features.shape
            
            # 步骤1: 全局特征池化
            # 将每个模态的特征池化到固定尺寸
            pooled_features = []
            for m in range(M):
                # 提取单个模态的特征 [B, C, H, W, D]
                modal_feat = features[:, m, :, :, :, :]
                # 全局池化 [B, C, pool_size, pool_size, pool_size]
                pooled = self.global_pool(modal_feat)
                pooled_features.append(pooled)
            
            # 拼接所有模态的池化特征 [B, M*C, pool_size, pool_size, pool_size]
            pooled_concat = torch.cat(pooled_features, dim=1)
            
            # 扁平化 [B, M*C*pool_size^3]
            pooled_flat = pooled_concat.view(B, -1)
            
            # 步骤2: 可用性处理
            # 将可用性掩码转换为float类型并拼接
            # availability_mask: [B, M] -> [B, M]
            avail_float = availability_mask.float()
            
            # 拼接特征和可用性信息 [B, M*C*pool_size^3 + M]
            router_input = torch.cat([pooled_flat, avail_float], dim=1)
            
            # 步骤3: 路由决策
            # 通过MLP网络生成路由权重
            x = self.fc1(router_input)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.dropout1(x)
            
            x = self.fc2(x)
            x = self.bn2(x)
            x = self.relu2(x)
            x = self.dropout2(x)
            
            # 输出区域权重
            region_weights = self.fc3(x)
            
            # Softmax归一化，确保权重和为1
            region_weights = F.softmax(region_weights, dim=1)
            
            return region_weights
            
        except Exception as e:
            # 错误监控：记录错误发生的具体位置
            print(f"[DynamicRouter] 前向传播错误: {str(e)}")
            print(f"  输入特征形状: {features.shape if features is not None else 'None'}")
            print(f"  可用性掩码形状: {availability_mask.shape if availability_mask is not None else 'None'}")
            raise


def create_dynamic_router(config: dict) -> DynamicRouter:
    """
    根据配置创建动态路由控制器
    
    Args:
        config: 配置字典，包含以下键：
            - in_channels: 特征通道数
            - num_modalities: 模态数量（可选，默认4）
            - hidden_dim: 隐藏层维度（可选，默认256）
            - num_regions: 区域数量（可选，默认3）
            - pool_size: 池化尺寸（可选，默认1）
    
    Returns:
        DynamicRouter实例
    """
    return DynamicRouter(
        in_channels=config['in_channels'],
        num_modalities=config.get('num_modalities', 4),
        hidden_dim=config.get('hidden_dim', 256),
        num_regions=config.get('num_regions', 3),
        pool_size=config.get('pool_size', 1),
    )

