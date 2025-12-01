"""
多模态UNet3D实现

为每个模态创建独立的编码器，然后在编码器输出后集成TA-MCAM模块。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv3D(nn.Module):
    """3D双卷积块"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(DoubleConv3D, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size, padding=padding),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class Encoder3D(nn.Module):
    """3D编码器"""
    
    def __init__(self, in_channels, base_channels=64, num_levels=4):
        super(Encoder3D, self).__init__()
        self.num_levels = num_levels
        
        # 计算每层的通道数
        self.channels = [base_channels * (2 ** i) for i in range(num_levels)]
        
        # 第一层
        self.encoders = nn.ModuleList()
        self.encoders.append(DoubleConv3D(in_channels, self.channels[0]))
        
        # 后续层
        for i in range(1, num_levels):
            self.encoders.append(
                nn.Sequential(
                    nn.MaxPool3d(2),
                    DoubleConv3D(self.channels[i-1], self.channels[i])
                )
            )
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W, D]
        
        Returns:
            features: 各层特征列表，从浅到深
        """
        features = []
        for encoder in self.encoders:
            x = encoder(x)
            features.append(x)
        return features


class Decoder3D(nn.Module):
    """3D解码器"""
    
    def __init__(self, base_channels=64, num_levels=4, out_channels=4):
        super(Decoder3D, self).__init__()
        self.num_levels = num_levels
        
        # 计算每层的通道数
        self.channels = [base_channels * (2 ** i) for i in range(num_levels)]
        
        # 解码器层
        self.decoders = nn.ModuleList()
        for i in range(num_levels - 1, 0, -1):
            self.decoders.append(
                nn.Sequential(
                    nn.Conv3d(self.channels[i] + self.channels[i-1], self.channels[i-1], 3, padding=1),
                    nn.GroupNorm(8, self.channels[i-1]),
                    nn.ReLU(inplace=True),
                    nn.Conv3d(self.channels[i-1], self.channels[i-1], 3, padding=1),
                    nn.GroupNorm(8, self.channels[i-1]),
                    nn.ReLU(inplace=True),
                )
            )
        
        # 最终输出层
        self.final_conv = nn.Conv3d(self.channels[0], out_channels, 1)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, features):
        """
        Args:
            features: 编码器输出的特征列表（从浅到深）
        
        Returns:
            output: 分割结果 [B, out_channels, H, W, D]
        """
        x = features[-1]  # 从最深层开始
        
        # 上采样并融合
        for i, decoder in enumerate(self.decoders):
            # 上采样
            x = F.interpolate(x, size=features[-(i+2)].shape[2:], mode='trilinear', align_corners=True)
            # 拼接跳跃连接
            x = torch.cat([x, features[-(i+2)]], dim=1)
            # 解码
            x = decoder(x)
        
        # 最终输出
        logits = self.final_conv(x)
        output = self.softmax(logits)
        
        return output, logits


class MultiModalUNet3D(nn.Module):
    """
    多模态UNet3D模型
    
    为每个模态创建独立的编码器，然后在编码器输出后可以集成TA-MCAM模块。
    
    Args:
        num_modalities: 模态数量，默认为4
        base_channels: 基础通道数，默认为64
        num_levels: 编码器/解码器层数，默认为4
        out_channels: 输出类别数，默认为4
    """
    
    def __init__(
        self,
        num_modalities=4,
        base_channels=64,
        num_levels=4,
        out_channels=4,
    ):
        super(MultiModalUNet3D, self).__init__()
        
        self.num_modalities = num_modalities
        self.base_channels = base_channels
        self.num_levels = num_levels
        
        # 为每个模态创建独立的编码器
        self.modal_encoders = nn.ModuleList([
            Encoder3D(in_channels=1, base_channels=base_channels, num_levels=num_levels)
            for _ in range(num_modalities)
        ])
        
        # 解码器（共享）
        self.decoder = Decoder3D(
            base_channels=base_channels,
            num_levels=num_levels,
            out_channels=out_channels,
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
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def encode(self, modalities, availability_mask=None):
        """
        编码多模态输入
        
        Args:
            modalities: 多模态输入 [B, M, H, W, D]，其中M是模态数
            availability_mask: 模态可用性掩码 [B, M]，1表示可用，0表示缺失
        
        Returns:
            encoded_features: 编码后的特征列表，每个元素是 [B, M, C, H', W', D']
        """
        B, M, H, W, D = modalities.shape
        
        # 为每一层存储所有模态的特征
        all_level_features = []
        
        # 先对每个模态进行完整编码，获取所有层的特征
        modal_all_features = []
        for modal_idx in range(M):
            # 提取单个模态 [B, H, W, D]
            modal_input = modalities[:, modal_idx:modal_idx+1, :, :, :]  # [B, 1, H, W, D]
            
            # 应用可用性掩码
            if availability_mask is not None:
                mask = availability_mask[:, modal_idx:modal_idx+1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                modal_input = modal_input * mask
            
            # 通过对应模态的编码器，获取所有层的特征
            encoder = self.modal_encoders[modal_idx]
            encoder_features = encoder(modal_input)  # 返回各层特征列表
            modal_all_features.append(encoder_features)
        
        # 按层组织特征
        for level in range(self.num_levels):
            level_features = []
            for modal_idx in range(M):
                level_features.append(modal_all_features[modal_idx][level])  # [B, C, H', W', D']
            
            # 堆叠所有模态的特征 [B, M, C, H', W', D']
            stacked_features = torch.stack(level_features, dim=1)
            all_level_features.append(stacked_features)
        
        return all_level_features
    
    def decode(self, encoded_features):
        """
        解码特征
        
        Args:
            encoded_features: 编码后的特征列表（从浅到深）
        
        Returns:
            output: 分割结果 [B, out_channels, H, W, D]
            logits: 未归一化的logits [B, out_channels, H, W, D]
        """
        # 使用最深层特征进行解码
        # 将多模态特征融合（简单平均或拼接）
        # 这里使用平均融合作为默认方式
        deepest_features = encoded_features[-1]  # [B, M, C, H, W, D]
        fused_features = deepest_features.mean(dim=1)  # [B, C, H, W, D]
        
        # 构建解码器需要的特征列表
        # 解码器需要从深到浅的特征列表
        decoder_features = [fused_features]
        
        # 对于其他层，也进行融合
        for level_features in reversed(encoded_features[:-1]):
            fused = level_features.mean(dim=1)  # [B, C, H, W, D]
            decoder_features.append(fused)
        
        # 反转列表，使其从浅到深（解码器会反转使用）
        decoder_features = list(reversed(decoder_features))
        
        # 通过解码器
        output, logits = self.decoder(decoder_features)
        
        return output, logits
    
    def forward(self, modalities, availability_mask=None, return_logits=False):
        """
        前向传播
        
        Args:
            modalities: 多模态输入 [B, M, H, W, D]
            availability_mask: 模态可用性掩码 [B, M]
            return_logits: 是否返回logits
        
        Returns:
            output: 分割结果 [B, out_channels, H, W, D]
            logits: 未归一化的logits（如果return_logits=True）
        """
        # 编码
        encoded_features = self.encode(modalities, availability_mask)
        
        # 解码
        output, logits = self.decode(encoded_features)
        
        if return_logits:
            return output, logits
        return output
    
    def get_encoder_output_channels(self):
        """获取编码器输出的通道数（用于配置TA-MCAM）"""
        return self.base_channels * (2 ** (self.num_levels - 1))

