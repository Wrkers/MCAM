"""
测试UNet3D + TA-MCAM集成模型
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baselines import UNet3D_TAMCAM, MultiModalUNet3D


def test_multimodal_unet3d():
    """测试多模态UNet3D"""
    print("测试多模态UNet3D...")
    
    model = MultiModalUNet3D(
        num_modalities=4,
        base_channels=32,  # 使用较小的通道数以便测试
        num_levels=3,
        out_channels=4,
    )
    
    # 创建测试输入
    modalities = torch.randn(2, 4, 64, 64, 64)  # [B, M, H, W, D]
    availability_mask = torch.ones(2, 4)
    
    # 测试编码
    encoded_features = model.encode(modalities, availability_mask)
    assert len(encoded_features) == 3, f"编码特征层数错误: {len(encoded_features)}"
    assert encoded_features[0].shape[1] == 4, f"模态数错误: {encoded_features[0].shape[1]}"
    
    # 测试完整前向传播
    output, logits = model(modalities, availability_mask, return_logits=True)
    assert output.shape == (2, 4, 64, 64, 64), f"输出形状错误: {output.shape}"
    assert logits.shape == (2, 4, 64, 64, 64), f"logits形状错误: {logits.shape}"
    
    print("✓ 多模态UNet3D测试通过")


def test_unet3d_tamcam():
    """测试UNet3D + TA-MCAM集成模型"""
    print("测试UNet3D + TA-MCAM集成模型...")
    
    model = UNet3D_TAMCAM(
        num_modalities=4,
        base_channels=32,
        num_levels=3,
        out_channels=4,
    )
    
    # 创建测试输入
    modalities = torch.randn(2, 4, 64, 64, 64)  # [B, M, H, W, D]
    availability_mask = torch.ones(2, 4)
    
    # 测试完整前向传播
    output, logits, region_weights = model(
        modalities,
        availability_mask,
        return_logits=True,
        return_region_weights=True,
    )
    
    assert output.shape == (2, 4, 64, 64, 64), f"输出形状错误: {output.shape}"
    assert logits.shape == (2, 4, 64, 64, 64), f"logits形状错误: {logits.shape}"
    assert region_weights.shape == (2, 3), f"区域权重形状错误: {region_weights.shape}"
    
    # 测试模态缺失情况
    availability_mask_missing = torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1]])
    output_missing = model(modalities, availability_mask_missing)
    assert output_missing.shape == (2, 4, 64, 64, 64), "模态缺失时输出形状错误"
    
    print("✓ UNet3D + TA-MCAM集成模型测试通过")


def test_model_info():
    """测试模型信息获取"""
    print("测试模型信息获取...")
    
    model = UNet3D_TAMCAM(
        num_modalities=4,
        base_channels=64,
        num_levels=4,
        out_channels=4,
    )
    
    info = model.get_model_info()
    assert 'encoder_output_channels' in info
    assert info['encoder_output_channels'] == 64 * (2 ** 3)  # 512
    
    print("✓ 模型信息获取测试通过")


if __name__ == '__main__':
    print("=" * 50)
    print("开始UNet3D + TA-MCAM集成模型测试")
    print("=" * 50)
    
    try:
        test_multimodal_unet3d()
        test_unet3d_tamcam()
        test_model_info()
        
        print("=" * 50)
        print("所有测试通过！")
        print("=" * 50)
    except Exception as e:
        print(f"测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


