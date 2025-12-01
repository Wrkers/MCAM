"""
模型测试脚本

用于测试TA-MCAM模块的基本功能
"""

import torch
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TAMCAM, DynamicRouter, WTCompensator, TCCompensator, ETCompensator, WeightedFusion
from models.baselines import RFNet_TAMCAM


def test_dynamic_router():
    """测试动态路由控制器"""
    print("测试动态路由控制器...")
    
    router = DynamicRouter(
        in_channels=64,
        num_modalities=4,
        num_regions=3,
    )
    
    # 创建测试输入
    features = torch.randn(2, 4, 64, 32, 32, 32)  # [B, M, C, H, W, D]
    availability_mask = torch.ones(2, 4)  # [B, M]
    
    # 前向传播
    region_weights = router(features, availability_mask)
    
    assert region_weights.shape == (2, 3), f"区域权重形状错误: {region_weights.shape}"
    assert torch.allclose(region_weights.sum(dim=1), torch.ones(2)), "区域权重未归一化"
    
    print("✓ 动态路由控制器测试通过")


def test_region_compensator():
    """测试区域补偿器"""
    print("测试区域补偿器...")
    
    compensators = [
        WTCompensator(in_channels=64, num_modalities=4),
        TCCompensator(in_channels=64, num_modalities=4),
        ETCompensator(in_channels=64, num_modalities=4),
    ]
    
    features = torch.randn(2, 4, 64, 32, 32, 32)
    availability_mask = torch.ones(2, 4)
    
    for compensator in compensators:
        output = compensator(features, availability_mask)
        assert output.shape == (2, 64, 32, 32, 32), f"输出形状错误: {output.shape}"
    
    print("✓ 区域补偿器测试通过")


def test_weighted_fusion():
    """测试加权融合层"""
    print("测试加权融合层...")
    
    fusion = WeightedFusion(
        in_channels=64,
        num_regions=3,
        use_residual=True,
    )
    
    region_features = [
        torch.randn(2, 64, 32, 32, 32),
        torch.randn(2, 64, 32, 32, 32),
        torch.randn(2, 64, 32, 32, 32),
    ]
    region_weights = torch.randn(2, 3)
    region_weights = torch.softmax(region_weights, dim=1)
    original_features = torch.randn(2, 64, 32, 32, 32)
    
    output = fusion(region_features, region_weights, original_features)
    assert output.shape == (2, 64, 32, 32, 32), f"输出形状错误: {output.shape}"
    
    print("✓ 加权融合层测试通过")


def test_tamcam():
    """测试完整的TA-MCAM模块"""
    print("测试TA-MCAM模块...")
    
    tamcam = TAMCAM(
        in_channels=64,
        num_modalities=4,
        num_regions=3,
    )
    
    features = torch.randn(2, 4, 64, 32, 32, 32)
    availability_mask = torch.ones(2, 4)
    
    enhanced_features, region_weights = tamcam(features, availability_mask)
    
    assert enhanced_features.shape == (2, 64, 32, 32, 32), f"增强特征形状错误: {enhanced_features.shape}"
    assert region_weights.shape == (2, 3), f"区域权重形状错误: {region_weights.shape}"
    
    print("✓ TA-MCAM模块测试通过")


def test_missing_modalities():
    """测试模态缺失情况"""
    print("测试模态缺失情况...")
    
    tamcam = TAMCAM(
        in_channels=64,
        num_modalities=4,
        num_regions=3,
    )
    
    features = torch.randn(2, 4, 64, 32, 32, 32)
    
    # 测试不同模态缺失情况
    test_cases = [
        torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]]),  # 所有模态可用
        torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1]]),  # 部分模态缺失
        torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]]),  # 单个模态可用
    ]
    
    for availability_mask in test_cases:
        enhanced_features, region_weights = tamcam(features, availability_mask)
        assert enhanced_features.shape == (2, 64, 32, 32, 32), "模态缺失时输出形状错误"
    
    print("✓ 模态缺失测试通过")


def test_rfnet_tamcam():
    """测试RFNet + TA-MCAM集成模型"""
    print("测试RFNet + TA-MCAM集成模型...")
    
    model = RFNet_TAMCAM(
        num_cls=4,
    )
    
    # 创建测试输入
    modalities = torch.randn(2, 4, 64, 64, 64)  # [B, M, H, W, D]
    availability_mask = torch.ones(2, 4)  # [B, M]
    
    # 测试完整前向传播
    output, logits, region_weights = model(
        modalities,
        availability_mask,
        return_logits=True,
        return_region_weights=True,
    )
    
    assert output.shape == (2, 4, 64, 64, 64), f"输出形状错误: {output.shape}"
    assert logits.shape == (2, 4, 64, 64, 64), f"logits形状错误: {logits.shape}"
    assert isinstance(region_weights, dict), "区域权重返回类型应为dict"
    assert set(region_weights.keys()) == {'x3', 'x4'}, f"区域权重层级错误: {region_weights.keys()}"
    for level, weights in region_weights.items():
        assert weights.shape == (2, 3), f"{level} 区域权重形状错误: {weights.shape}"
    
    # 测试模态缺失情况
    availability_mask_missing = torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1]])
    output_missing = model(modalities, availability_mask_missing)
    assert output_missing.shape == (2, 4, 64, 64, 64), "模态缺失时输出形状错误"
    
    print("✓ RFNet + TA-MCAM集成模型测试通过")


if __name__ == '__main__':
    print("=" * 50)
    print("开始模型测试")
    print("=" * 50)
    
    try:
        test_dynamic_router()
        test_region_compensator()
        test_weighted_fusion()
        test_tamcam()
        test_missing_modalities()
        test_rfnet_tamcam()
        
        print("=" * 50)
        print("所有测试通过！")
        print("=" * 50)
    except Exception as e:
        print(f"测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

