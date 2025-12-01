"""
数据预处理模块

提供BraTS数据集的预处理功能，包括：
1. 数据归一化
2. 模态可用性掩码生成
3. 数据增强
4. 模态缺失模拟（用于训练）
"""

import numpy as np
import torch
from typing import Tuple, Optional, List
import random


def normalize_volume(volume: np.ndarray, method: str = 'z_score') -> np.ndarray:
    """
    归一化3D体积数据
    
    Args:
        volume: 3D体积数据 [H, W, D]
        method: 归一化方法，'z_score' 或 'min_max'
    
    Returns:
        normalized_volume: 归一化后的体积数据
    """
    if method == 'z_score':
        # Z-score归一化
        mean = volume.mean()
        std = volume.std()
        if std > 0:
            normalized = (volume - mean) / std
        else:
            normalized = volume - mean
    elif method == 'min_max':
        # Min-Max归一化到[0, 1]
        min_val = volume.min()
        max_val = volume.max()
        if max_val > min_val:
            normalized = (volume - min_val) / (max_val - min_val)
        else:
            normalized = volume - min_val
    else:
        raise ValueError(f"不支持的归一化方法: {method}。支持的方法: ['z_score', 'min_max']")
    
    return normalized.astype(np.float32)


def preprocess_brats_data(
    data_dict: dict,
    normalize: bool = True,
    normalize_method: str = 'z_score',
) -> dict:
    """
    预处理BraTS数据
    
    Args:
        data_dict: 包含模态数据的字典，键为模态名称（'flair', 't1ce', 't1', 't2'）
                  每个值为3D numpy数组 [H, W, D]
        normalize: 是否进行归一化
        normalize_method: 归一化方法
    
    Returns:
        processed_data: 预处理后的数据字典，格式相同
    """
    processed_data = {}
    
    for modal_name, volume in data_dict.items():
        if volume is None:
            processed_data[modal_name] = None
            continue
        
        # 转换为float32
        volume = volume.astype(np.float32)
        
        # 归一化
        if normalize:
            volume = normalize_volume(volume, method=normalize_method)
        
        processed_data[modal_name] = volume
    
    return processed_data


def create_availability_mask(
    num_modalities: int = 4,
    missing_prob: float = 0.0,
    missing_modalities: Optional[List[int]] = None,
    batch_size: int = 1,
) -> torch.Tensor:
    """
    创建模态可用性掩码
    
    Args:
        num_modalities: 模态数量，默认为4（FLAIR, T1ce, T1, T2）
        missing_prob: 每个模态缺失的概率，用于随机生成（0.0-1.0）
        missing_modalities: 指定缺失的模态索引列表（如果提供，将覆盖missing_prob）
        batch_size: batch大小
    
    Returns:
        availability_mask: 可用性掩码 [batch_size, num_modalities]
                         1表示可用，0表示缺失
    """
    if missing_modalities is not None:
        # 使用指定的缺失模态
        mask = torch.ones(batch_size, num_modalities)
        for batch_idx in range(batch_size):
            for modal_idx in missing_modalities:
                mask[batch_idx, modal_idx] = 0
    else:
        # 随机生成
        mask = torch.ones(batch_size, num_modalities)
        for batch_idx in range(batch_size):
            for modal_idx in range(num_modalities):
                if random.random() < missing_prob:
                    mask[batch_idx, modal_idx] = 0
        
        # 确保至少有一个模态可用
        for batch_idx in range(batch_size):
            if mask[batch_idx].sum() == 0:
                # 如果所有模态都缺失，随机选择一个模态设为可用
                available_modal = random.randint(0, num_modalities - 1)
                mask[batch_idx, available_modal] = 1
    
    return mask


def simulate_missing_modalities(
    data_dict: dict,
    availability_mask: torch.Tensor,
) -> dict:
    """
    根据可用性掩码模拟模态缺失
    
    Args:
        data_dict: 包含模态数据的字典
        availability_mask: 可用性掩码 [B, M]
    
    Returns:
        masked_data: 应用掩码后的数据字典
    """
    masked_data = {}
    modal_names = ['flair', 't1ce', 't1', 't2']
    
    B = availability_mask.shape[0]
    
    for batch_idx in range(B):
        batch_data = {}
        for modal_idx, modal_name in enumerate(modal_names):
            if modal_name in data_dict and data_dict[modal_name] is not None:
                if availability_mask[batch_idx, modal_idx] > 0:
                    # 模态可用
                    batch_data[modal_name] = data_dict[modal_name]
                else:
                    # 模态缺失，设为None或零数组
                    batch_data[modal_name] = None
            else:
                batch_data[modal_name] = None
        
        if batch_idx == 0:
            masked_data = batch_data
        else:
            # 对于多batch情况，需要堆叠
            # 这里简化处理，只返回第一个batch
            pass
    
    return masked_data


def crop_or_pad(
    volume: np.ndarray,
    target_shape: Tuple[int, int, int],
    mode: str = 'center',
) -> np.ndarray:
    """
    裁剪或填充体积到目标形状
    
    Args:
        volume: 输入体积 [H, W, D]
        target_shape: 目标形状 (H, W, D)
        mode: 裁剪/填充模式，'center' 或 'random'
    
    Returns:
        processed_volume: 处理后的体积
    """
    H, W, D = volume.shape
    target_H, target_W, target_D = target_shape
    
    # 计算需要裁剪或填充的尺寸
    pad_H = max(0, target_H - H)
    pad_W = max(0, target_W - W)
    pad_D = max(0, target_D - D)
    
    crop_H = max(0, H - target_H)
    crop_W = max(0, W - target_W)
    crop_D = max(0, D - target_D)
    
    # 填充
    if pad_H > 0 or pad_W > 0 or pad_D > 0:
        pad_before = (
            pad_H // 2,
            pad_W // 2,
            pad_D // 2,
        )
        pad_after = (
            pad_H - pad_H // 2,
            pad_W - pad_W // 2,
            pad_D - pad_D // 2,
        )
        volume = np.pad(
            volume,
            ((pad_before[0], pad_after[0]),
             (pad_before[1], pad_after[1]),
             (pad_before[2], pad_after[2])),
            mode='constant',
            constant_values=0,
        )
    
    # 裁剪
    if crop_H > 0 or crop_W > 0 or crop_D > 0:
        if mode == 'center':
            start_H = crop_H // 2
            start_W = crop_W // 2
            start_D = crop_D // 2
        else:  # random
            start_H = random.randint(0, crop_H) if crop_H > 0 else 0
            start_W = random.randint(0, crop_W) if crop_W > 0 else 0
            start_D = random.randint(0, crop_D) if crop_D > 0 else 0
        
        volume = volume[
            start_H:start_H + target_H,
            start_W:start_W + target_W,
            start_D:start_D + target_D,
        ]
    
    return volume

