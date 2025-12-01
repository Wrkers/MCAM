"""
加权融合层模块

该模块负责根据动态路由控制器生成的区域权重，融合不同区域补偿器的输出特征。
采用加权求和的方式，并结合残差连接保证信息完整性。

设计思路：
1. 加权融合：根据路由权重动态融合WT、TC、ET三个补偿器的输出
2. 残差连接：保留原始特征，确保信息不丢失
3. 特征增强：通过卷积层进一步融合和增强特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedFusion(nn.Module):
    """
    加权融合层
    
    根据动态路由控制器生成的区域权重，融合不同区域补偿器的输出特征。
    
    Args:
        in_channels (int): 输入特征通道数
        num_regions (int): 区域数量，默认为3（WT, TC, ET）
        use_residual (bool): 是否使用残差连接，默认为True
        fusion_type (str): 融合类型，'weighted_sum' 或 'attention'，默认为'weighted_sum'
    """
    
    def __init__(
        self,
        in_channels: int,
        num_regions: int = 3,
        use_residual: bool = True,
        fusion_type: str = 'weighted_sum',
    ):
        super(WeightedFusion, self).__init__()
        
        self.in_channels = in_channels
        self.num_regions = num_regions
        self.use_residual = use_residual
        self.fusion_type = fusion_type
        
        if fusion_type == 'weighted_sum':
            # 简单的加权求和，不需要额外参数
            self.fusion_layer = None
        elif fusion_type == 'attention':
            # 使用注意力机制进行融合
            self.fusion_layer = nn.Sequential(
                nn.Conv3d(in_channels * num_regions, in_channels, kernel_size=1, padding=0),
                nn.BatchNorm3d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv3d(in_channels, num_regions, kernel_size=1, padding=0),
            )
        else:
            raise ValueError(f"不支持的融合类型: {fusion_type}。支持的类型: ['weighted_sum', 'attention']")
        
        # 特征增强卷积层（可选）
        self.enhance_conv = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, in_channels, kernel_size=1, padding=0),
            nn.BatchNorm3d(in_channels),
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
        region_features: list,
        region_weights: torch.Tensor,
        original_features: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            region_features: 区域补偿器输出的特征列表，每个元素形状为 [B, C, H, W, D]
                           列表长度为 num_regions，顺序为 [WT, TC, ET]
            region_weights: 区域权重 [B, num_regions]，由动态路由控制器生成
            original_features: 原始多模态特征 [B, C, H, W, D]，用于残差连接（可选）
        
        Returns:
            fused_features: 融合后的特征 [B, C, H, W, D]
        """
        try:
            # 验证输入
            if len(region_features) != self.num_regions:
                raise ValueError(
                    f"区域特征数量 ({len(region_features)}) 与区域数量 ({self.num_regions}) 不匹配"
                )
            
            B = region_features[0].shape[0]
            C, H, W, D = region_features[0].shape[1:]
            
            # 验证所有区域特征的形状是否一致
            for i, feat in enumerate(region_features):
                if feat.shape != (B, C, H, W, D):
                    raise ValueError(
                        f"区域特征 {i} 的形状 {feat.shape} 与预期 {(B, C, H, W, D)} 不匹配"
                    )
            
            # 验证区域权重的形状
            if region_weights.shape != (B, self.num_regions):
                raise ValueError(
                    f"区域权重形状 {region_weights.shape} 与预期 {(B, self.num_regions)} 不匹配"
                )
            
            # 步骤1: 根据融合类型进行特征融合
            if self.fusion_type == 'weighted_sum':
                # 加权求和融合
                fused_features = self._weighted_sum_fusion(region_features, region_weights)
            elif self.fusion_type == 'attention':
                # 注意力融合
                fused_features = self._attention_fusion(region_features, region_weights)
            else:
                raise ValueError(f"不支持的融合类型: {self.fusion_type}")
            
            # 步骤2: 特征增强
            enhanced_features = self.enhance_conv(fused_features)
            
            # 步骤3: 残差连接（如果启用且提供了原始特征）
            if self.use_residual and original_features is not None:
                # 确保原始特征的形状与融合特征一致
                if original_features.shape != (B, C, H, W, D):
                    # 如果形状不匹配，尝试通过平均池化或插值调整
                    if original_features.shape[2:] != (H, W, D):
                        original_features = F.interpolate(
                            original_features,
                            size=(H, W, D),
                            mode='trilinear',
                            align_corners=True,
                        )
                    # 如果通道数不匹配，使用1x1卷积调整
                    if original_features.shape[1] != C:
                        adjust_conv = nn.Conv3d(
                            original_features.shape[1],
                            C,
                            kernel_size=1,
                            padding=0,
                        ).to(original_features.device)
                        original_features = adjust_conv(original_features)
                
                # 残差连接
                output = enhanced_features + original_features
            else:
                output = enhanced_features
            
            return output
            
        except Exception as e:
            print(f"[WeightedFusion] 前向传播错误: {str(e)}")
            print(f"  区域特征数量: {len(region_features) if region_features else 0}")
            if region_features:
                print(f"  第一个区域特征形状: {region_features[0].shape if region_features[0] is not None else 'None'}")
            print(f"  区域权重形状: {region_weights.shape if region_weights is not None else 'None'}")
            print(f"  原始特征形状: {original_features.shape if original_features is not None else 'None'}")
            raise
    
    def _weighted_sum_fusion(
        self,
        region_features: list,
        region_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        加权求和融合
        
        Args:
            region_features: 区域特征列表
            region_weights: 区域权重 [B, num_regions]
        
        Returns:
            fused_features: 融合后的特征 [B, C, H, W, D]
        """
        B, C, H, W, D = region_features[0].shape
        
        # 将区域权重扩展到空间维度
        # region_weights: [B, num_regions] -> [B, num_regions, 1, 1, 1, 1]
        region_weights = region_weights.view(B, self.num_regions, 1, 1, 1, 1)
        
        # 堆叠所有区域特征
        # stacked_features: [B, num_regions, C, H, W, D]
        stacked_features = torch.stack(region_features, dim=1)
        
        # 应用权重并求和
        # weighted_features: [B, num_regions, C, H, W, D]
        weighted_features = stacked_features * region_weights
        
        # 求和得到融合特征
        # fused_features: [B, C, H, W, D]
        fused_features = weighted_features.sum(dim=1)
        
        return fused_features
    
    def _attention_fusion(
        self,
        region_features: list,
        region_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        注意力融合
        
        Args:
            region_features: 区域特征列表
            region_weights: 区域权重 [B, num_regions]（作为初始权重）
        
        Returns:
            fused_features: 融合后的特征 [B, C, H, W, D]
        """
        B, C, H, W, D = region_features[0].shape
        
        # 堆叠所有区域特征
        # stacked_features: [B, num_regions*C, H, W, D]
        stacked_features = torch.cat(region_features, dim=1)
        
        # 通过注意力层生成注意力权重
        attention_weights = self.fusion_layer(stacked_features)  # [B, num_regions, H, W, D]
        
        # 将区域权重与注意力权重结合
        # region_weights: [B, num_regions] -> [B, num_regions, 1, 1, 1]
        region_weights = region_weights.view(B, self.num_regions, 1, 1, 1)
        combined_weights = F.softmax(attention_weights + region_weights, dim=1)  # [B, num_regions, H, W, D]
        
        # 应用权重并求和
        fused_features = torch.zeros(B, C, H, W, D, device=region_features[0].device)
        for i, feat in enumerate(region_features):
            weight = combined_weights[:, i:i+1, :, :, :]  # [B, 1, H, W, D]
            fused_features = fused_features + feat * weight
        
        return fused_features


def create_weighted_fusion(
    in_channels: int,
    num_regions: int = 3,
    use_residual: bool = True,
    fusion_type: str = 'weighted_sum',
) -> WeightedFusion:
    """
    创建加权融合层的工厂函数
    
    Args:
        in_channels: 输入特征通道数
        num_regions: 区域数量
        use_residual: 是否使用残差连接
        fusion_type: 融合类型
    
    Returns:
        WeightedFusion实例
    """
    return WeightedFusion(
        in_channels=in_channels,
        num_regions=num_regions,
        use_residual=use_residual,
        fusion_type=fusion_type,
    )

