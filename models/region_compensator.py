"""
区域特异性补偿器模块

该模块实现了针对不同肿瘤区域的专用补偿器（WT、TC、ET），通过交叉注意力机制
在特征层面动态重新加权可用模态，实现模态缺失时的智能补偿。

设计思路：
1. 交叉注意力机制：让可用模态之间相互关注，学习模态间的互补关系
2. 动态权重调整：根据模态可用性动态调整各模态的贡献权重
3. 区域特异性：不同区域补偿器关注不同的模态组合和特征模式
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossModalAttention(nn.Module):
    """
    交叉模态注意力机制
    
    用于实现模态间的相互关注，当某个模态缺失时，其他模态可以通过交叉注意力
    学习到缺失模态的信息模式，从而实现补偿。
    
    Args:
        in_channels (int): 输入特征通道数
        num_heads (int): 注意力头数，默认为8
        dropout (float): Dropout概率，默认为0.1
    """
    
    def __init__(
        self,
        in_channels: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super(CrossModalAttention, self).__init__()
        
        assert in_channels % num_heads == 0, f"in_channels ({in_channels}) 必须能被 num_heads ({num_heads}) 整除"
        
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Query, Key, Value投影层
        self.q_proj = nn.Linear(in_channels, in_channels, bias=False)
        self.k_proj = nn.Linear(in_channels, in_channels, bias=False)
        self.v_proj = nn.Linear(in_channels, in_channels, bias=False)
        
        # 输出投影层
        self.out_proj = nn.Linear(in_channels, in_channels)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        availability_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            query: 查询特征 [B, M, C] 或 [B, M, N, C]，其中M是模态数，N是空间位置数
            key: 键特征 [B, M, C] 或 [B, M, N, C]
            value: 值特征 [B, M, C] 或 [B, M, N, C]
            availability_mask: 模态可用性掩码 [B, M]，1表示可用，0表示缺失
        
        Returns:
            output: 注意力输出，形状与query相同
        """
        try:
            # 处理不同的输入形状
            if query.dim() == 3:
                # [B, M, C] - 全局特征
                B, M, C = query.shape
                N = 1
                need_reshape = True
            elif query.dim() == 4:
                # [B, M, N, C] - 空间特征
                B, M, N, C = query.shape
                need_reshape = False
            else:
                raise ValueError(f"不支持的输入维度: {query.dim()}")
            
            # 投影到Q, K, V
            q = self.q_proj(query)  # [B, M, N, C] 或 [B, M, C]
            k = self.k_proj(key)
            v = self.v_proj(value)
            
            # 重塑为多头注意力格式
            if need_reshape:
                q = q.unsqueeze(2)  # [B, M, 1, C]
                k = k.unsqueeze(2)
                v = v.unsqueeze(2)
                N = 1
            
            # 重塑为 [B, M, N, num_heads, head_dim]
            q = q.view(B, M, N, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)  # [B, num_heads, M, N, head_dim]
            k = k.view(B, M, N, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
            v = v.view(B, M, N, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
            
            # 计算注意力分数 [B, num_heads, M, N, N] -> 改为模态间注意力 [B, num_heads, M, M]
            # 对每个空间位置，计算模态间的注意力
            # 将N维度平均池化，得到模态级特征
            q_modal = q.mean(dim=3)  # [B, num_heads, M, head_dim]
            k_modal = k.mean(dim=3)  # [B, num_heads, M, head_dim]
            v_modal = v.mean(dim=3)  # [B, num_heads, M, head_dim]
            
            # 计算模态间注意力分数
            attn_scores = torch.matmul(q_modal, k_modal.transpose(-2, -1)) * self.scale  # [B, num_heads, M, M]
            
            # 应用可用性掩码（如果提供）
            if availability_mask is not None:
                # availability_mask: [B, M] -> [B, 1, M, 1]
                mask = availability_mask.unsqueeze(1).unsqueeze(-1)  # [B, 1, M, 1]
                # 将缺失模态的注意力分数设为负无穷
                attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
            
            # Softmax归一化
            attn_weights = F.softmax(attn_scores, dim=-1)  # [B, num_heads, M, M]
            attn_weights = self.dropout(attn_weights)
            
            # 应用注意力权重到值
            attn_output = torch.matmul(attn_weights, v_modal)  # [B, num_heads, M, head_dim]
            
            # 重塑回原始形状
            attn_output = attn_output.permute(0, 2, 1, 3).contiguous()  # [B, M, num_heads, head_dim]
            attn_output = attn_output.view(B, M, -1)  # [B, M, C]
            
            # 如果需要，扩展到空间维度
            if not need_reshape:
                attn_output = attn_output.unsqueeze(2).expand(-1, -1, N, -1)  # [B, M, N, C]
            
            # 输出投影
            output = self.out_proj(attn_output)
            
            return output
            
        except Exception as e:
            print(f"[CrossModalAttention] 前向传播错误: {str(e)}")
            print(f"  query形状: {query.shape if query is not None else 'None'}")
            print(f"  key形状: {key.shape if key is not None else 'None'}")
            print(f"  value形状: {value.shape if value is not None else 'None'}")
            raise


class ModalityWeightGenerator(nn.Module):
    """
    模态权重生成器
    
    根据可用模态和特征内容，动态生成每个模态的权重。
    当某个模态缺失时，自动增加其他可用模态的权重。
    
    Args:
        in_channels (int): 输入特征通道数
        num_modalities (int): 模态数量，默认为4
        hidden_dim (int): 隐藏层维度，默认为128
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        hidden_dim: int = 128,
    ):
        super(ModalityWeightGenerator, self).__init__()
        
        self.in_channels = in_channels
        self.num_modalities = num_modalities
        
        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # 权重生成网络
        self.fc1 = nn.Linear(in_channels * num_modalities + num_modalities, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.fc2 = nn.Linear(hidden_dim, num_modalities)
        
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
        availability_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            features: 多模态特征 [B, M, C, H, W, D]
            availability_mask: 模态可用性掩码 [B, M]
        
        Returns:
            modality_weights: 模态权重 [B, M]，经过softmax归一化
        """
        try:
            B, M, C, H, W, D = features.shape
            
            # 全局池化每个模态的特征
            pooled_features = []
            for m in range(M):
                modal_feat = features[:, m, :, :, :, :]  # [B, C, H, W, D]
                pooled = self.global_pool(modal_feat)  # [B, C, 1, 1, 1]
                pooled = pooled.view(B, C)  # [B, C]
                pooled_features.append(pooled)
            
            # 拼接所有模态的全局特征
            pooled_concat = torch.cat(pooled_features, dim=1)  # [B, M*C]
            
            # 拼接可用性信息
            avail_float = availability_mask.float()  # [B, M]
            weight_input = torch.cat([pooled_concat, avail_float], dim=1)  # [B, M*C + M]
            
            # 生成权重
            x = self.fc1(weight_input)
            x = self.bn1(x)
            x = self.relu1(x)
            
            modality_weights = self.fc2(x)  # [B, M]
            
            # 应用可用性掩码：缺失模态的权重设为很小的值
            modality_weights = modality_weights.masked_fill(availability_mask == 0, float('-inf'))
            
            # Softmax归一化
            modality_weights = F.softmax(modality_weights, dim=1)
            
            return modality_weights
            
        except Exception as e:
            print(f"[ModalityWeightGenerator] 前向传播错误: {str(e)}")
            print(f"  输入特征形状: {features.shape if features is not None else 'None'}")
            print(f"  可用性掩码形状: {availability_mask.shape if availability_mask is not None else 'None'}")
            raise


class RegionCompensator(nn.Module):
    """
    区域特异性补偿器基类
    
    这是所有区域补偿器的基类，实现了通用的补偿逻辑：
    1. 交叉注意力机制学习模态间关系
    2. 动态权重调整补偿缺失模态
    3. 特征融合生成补偿后的特征
    
    Args:
        in_channels (int): 输入特征通道数
        num_modalities (int): 模态数量，默认为4
        num_heads (int): 注意力头数，默认为8
        dropout (float): Dropout概率，默认为0.1
        region_type (str): 区域类型（'WT', 'TC', 'ET'），用于区分不同补偿策略
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        region_type: str = 'WT',
    ):
        super(RegionCompensator, self).__init__()
        
        self.in_channels = in_channels
        self.num_modalities = num_modalities
        self.region_type = region_type
        
        # 交叉模态注意力
        self.cross_attention = CrossModalAttention(
            in_channels=in_channels,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # 模态权重生成器
        self.weight_generator = ModalityWeightGenerator(
            in_channels=in_channels,
            num_modalities=num_modalities,
        )
        
        # 特征融合卷积层
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(in_channels * num_modalities, in_channels, kernel_size=1, padding=0),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        features: torch.Tensor,
        availability_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            features: 多模态特征 [B, M, C, H, W, D]
            availability_mask: 模态可用性掩码 [B, M]
        
        Returns:
            compensated_features: 补偿后的特征 [B, C, H, W, D]
        """
        try:
            B, M, C, H, W, D = features.shape
            
            # 步骤1: 交叉注意力机制 - 学习模态间关系
            # 将特征重塑为 [B, M, C] 用于注意力计算
            # 先进行全局池化得到模态级特征
            global_pool = nn.AdaptiveAvgPool3d(1)
            modal_features = []
            for m in range(M):
                modal_feat = features[:, m, :, :, :, :]  # [B, C, H, W, D]
                pooled = global_pool(modal_feat).squeeze(-1).squeeze(-1).squeeze(-1)  # [B, C]
                modal_features.append(pooled)
            
            modal_features = torch.stack(modal_features, dim=1)  # [B, M, C]
            
            # 应用交叉注意力
            attended_features = self.cross_attention(
                query=modal_features,
                key=modal_features,
                value=modal_features,
                availability_mask=availability_mask,
            )  # [B, M, C]
            
            # 步骤2: 生成动态模态权重
            modality_weights = self.weight_generator(features, availability_mask)  # [B, M]
            
            # 步骤3: 将注意力特征和权重应用到空间特征
            # 将模态级特征扩展回空间维度
            attended_features = attended_features.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, M, C, 1, 1, 1]
            attended_features = attended_features.expand(-1, -1, -1, H, W, D)  # [B, M, C, H, W, D]
            
            # 应用模态权重
            modality_weights = modality_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, M, 1, 1, 1, 1]
            weighted_features = attended_features * modality_weights  # [B, M, C, H, W, D]
            
            # 步骤4: 融合多模态特征
            # 重塑为 [B, M*C, H, W, D]
            weighted_features = weighted_features.view(B, M * C, H, W, D)
            
            # 通过融合卷积生成最终特征
            compensated_features = self.fusion_conv(weighted_features)  # [B, C, H, W, D]
            
            return compensated_features
            
        except Exception as e:
            print(f"[RegionCompensator-{self.region_type}] 前向传播错误: {str(e)}")
            print(f"  输入特征形状: {features.shape if features is not None else 'None'}")
            print(f"  可用性掩码形状: {availability_mask.shape if availability_mask is not None else 'None'}")
            raise


class WTCompensator(RegionCompensator):
    """
    WT (Whole Tumor) 补偿器
    
    专注于整个肿瘤区域的模态补偿。WT区域通常需要FLAIR和T2序列的信息。
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super(WTCompensator, self).__init__(
            in_channels=in_channels,
            num_modalities=num_modalities,
            num_heads=num_heads,
            dropout=dropout,
            region_type='WT',
        )


class TCCompensator(RegionCompensator):
    """
    TC (Tumor Core) 补偿器
    
    专注于肿瘤核心区域的模态补偿。TC区域通常需要T1ce和T1序列的信息。
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super(TCCompensator, self).__init__(
            in_channels=in_channels,
            num_modalities=num_modalities,
            num_heads=num_heads,
            dropout=dropout,
            region_type='TC',
        )


class ETCompensator(RegionCompensator):
    """
    ET (Enhancing Tumor) 补偿器
    
    专注于增强肿瘤区域的模态补偿。ET区域通常需要T1ce序列的信息。
    """
    
    def __init__(
        self,
        in_channels: int,
        num_modalities: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super(ETCompensator, self).__init__(
            in_channels=in_channels,
            num_modalities=num_modalities,
            num_heads=num_heads,
            dropout=dropout,
            region_type='ET',
        )


def create_region_compensator(
    compensator_type: str,
    in_channels: int,
    num_modalities: int = 4,
    num_heads: int = 8,
    dropout: float = 0.1,
) -> RegionCompensator:
    """
    创建区域补偿器的工厂函数
    
    Args:
        compensator_type: 补偿器类型，'WT', 'TC', 或 'ET'
        in_channels: 输入特征通道数
        num_modalities: 模态数量
        num_heads: 注意力头数
        dropout: Dropout概率
    
    Returns:
        RegionCompensator实例
    """
    compensator_map = {
        'WT': WTCompensator,
        'TC': TCCompensator,
        'ET': ETCompensator,
    }
    
    if compensator_type not in compensator_map:
        raise ValueError(f"不支持的补偿器类型: {compensator_type}。支持的类型: {list(compensator_map.keys())}")
    
    return compensator_map[compensator_type](
        in_channels=in_channels,
        num_modalities=num_modalities,
        num_heads=num_heads,
        dropout=dropout,
    )

