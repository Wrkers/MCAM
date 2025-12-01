"""
评估指标模块

提供脑肿瘤分割任务的评估指标，包括：
1. Dice系数
2. Hausdorff距离
3. 敏感性、特异性等
"""

import numpy as np
import torch
from scipy import ndimage
from typing import Dict, List, Tuple, Optional


def calculate_dice(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 4,
    ignore_background: bool = True,
) -> Dict[str, float]:
    """
    计算Dice系数
    
    Args:
        pred: 预测结果 [H, W, D]，值为类别索引
        target: 真实标签 [H, W, D]，值为类别索引
        num_classes: 类别数量
        ignore_background: 是否忽略背景类（类别0）
    
    Returns:
        dice_scores: 包含各类别Dice系数的字典
    """
    dice_scores = {}
    
    start_class = 1 if ignore_background else 0
    
    for cls in range(start_class, num_classes):
        pred_cls = (pred == cls).astype(np.float32)
        target_cls = (target == cls).astype(np.float32)
        
        intersection = np.sum(pred_cls * target_cls)
        union = np.sum(pred_cls) + np.sum(target_cls)
        
        if union > 0:
            dice = 2.0 * intersection / union
        else:
            dice = 1.0 if intersection == 0 else 0.0
        
        class_name = ['Background', 'WT', 'TC', 'ET'][cls] if cls < 4 else f'Class_{cls}'
        dice_scores[f'Dice_{class_name}'] = dice
    
    # 计算平均Dice
    dice_scores['Dice_Mean'] = np.mean(list(dice_scores.values()))
    
    return dice_scores


def calculate_hausdorff_distance(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    percentile: float = 95.0,
) -> Dict[str, float]:
    """
    计算Hausdorff距离
    
    Args:
        pred: 预测结果 [H, W, D]
        target: 真实标签 [H, W, D]
        spacing: 体素间距 (z, y, x)
        percentile: 使用百分位数而不是最大值（更稳定）
    
    Returns:
        hausdorff_scores: 包含各类别Hausdorff距离的字典
    """
    hausdorff_scores = {}
    
    # 计算WT, TC, ET的Hausdorff距离
    regions = {
        'WT': (pred > 0, target > 0),
        'TC': ((pred == 1) | (pred == 3), (target == 1) | (target == 3)),
        'ET': (pred == 3, target == 3),
    }
    
    for region_name, (pred_mask, target_mask) in regions.items():
        if not np.any(pred_mask) or not np.any(target_mask):
            hausdorff_scores[f'HD95_{region_name}'] = float('inf')
            continue
        
        # 计算边界点
        pred_surface = pred_mask.astype(np.uint8) - ndimage.binary_erosion(pred_mask).astype(np.uint8)
        target_surface = target_mask.astype(np.uint8) - ndimage.binary_erosion(target_mask).astype(np.uint8)
        
        pred_surface_coords = np.argwhere(pred_surface > 0)
        target_surface_coords = np.argwhere(target_surface > 0)
        
        if len(pred_surface_coords) == 0 or len(target_surface_coords) == 0:
            hausdorff_scores[f'HD95_{region_name}'] = float('inf')
            continue
        
        # 应用体素间距
        pred_surface_coords = pred_surface_coords * np.array(spacing)
        target_surface_coords = target_surface_coords * np.array(spacing)
        
        # 计算距离
        distances_pred_to_target = []
        for pred_point in pred_surface_coords:
            dists = np.sqrt(np.sum((target_surface_coords - pred_point) ** 2, axis=1))
            distances_pred_to_target.append(np.min(dists))
        
        distances_target_to_pred = []
        for target_point in target_surface_coords:
            dists = np.sqrt(np.sum((pred_surface_coords - target_point) ** 2, axis=1))
            distances_target_to_pred.append(np.min(dists))
        
        # 使用百分位数
        hd = np.percentile(
            distances_pred_to_target + distances_target_to_pred,
            percentile,
        )
        
        hausdorff_scores[f'HD95_{region_name}'] = float(hd)
    
    return hausdorff_scores


def calculate_recall(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 4,
    ignore_background: bool = True,
) -> Dict[str, float]:
    """
    计算Recall（敏感性）
    
    Args:
        pred: 预测结果 [H, W, D]
        target: 真实标签 [H, W, D]
        num_classes: 类别数量
        ignore_background: 是否忽略背景类
    
    Returns:
        recall_scores: 包含各类别Recall的字典
    """
    recall_scores = {}
    
    start_class = 1 if ignore_background else 0
    
    for cls in range(start_class, num_classes):
        pred_cls = (pred == cls).astype(np.float32)
        target_cls = (target == cls).astype(np.float32)
        
        tp = np.sum(pred_cls * target_cls)  # True Positive
        fn = np.sum((1 - pred_cls) * target_cls)  # False Negative
        
        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 1.0 if tp == 0 else 0.0
        
        class_name = ['Background', 'WT', 'TC', 'ET'][cls] if cls < 4 else f'Class_{cls}'
        recall_scores[f'Recall_{class_name}'] = recall
    
    # 计算平均Recall
    recall_scores['Recall_Mean'] = np.mean(list(recall_scores.values()))
    
    return recall_scores


def calculate_average_surface_distance(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """
    计算平均表面距离 (Average Surface Distance, ASD)
    
    Args:
        pred: 预测结果 [H, W, D]
        target: 真实标签 [H, W, D]
        spacing: 体素间距 (z, y, x)
    
    Returns:
        asd_scores: 包含各类别ASD的字典
    """
    asd_scores = {}
    
    # 计算WT, TC, ET的ASD
    regions = {
        'WT': (pred > 0, target > 0),
        'TC': ((pred == 1) | (pred == 3), (target == 1) | (target == 3)),
        'ET': (pred == 3, target == 3),
    }
    
    for region_name, (pred_mask, target_mask) in regions.items():
        if not np.any(pred_mask) or not np.any(target_mask):
            asd_scores[f'ASD_{region_name}'] = float('inf')
            continue
        
        # 计算边界点
        pred_surface = pred_mask.astype(np.uint8) - ndimage.binary_erosion(pred_mask).astype(np.uint8)
        target_surface = target_mask.astype(np.uint8) - ndimage.binary_erosion(target_mask).astype(np.uint8)
        
        pred_surface_coords = np.argwhere(pred_surface > 0)
        target_surface_coords = np.argwhere(target_surface > 0)
        
        if len(pred_surface_coords) == 0 or len(target_surface_coords) == 0:
            asd_scores[f'ASD_{region_name}'] = float('inf')
            continue
        
        # 应用体素间距
        pred_surface_coords = pred_surface_coords * np.array(spacing)
        target_surface_coords = target_surface_coords * np.array(spacing)
        
        # 计算从预测表面到目标表面的平均距离
        distances_pred_to_target = []
        for pred_point in pred_surface_coords:
            dists = np.sqrt(np.sum((target_surface_coords - pred_point) ** 2, axis=1))
            distances_pred_to_target.append(np.min(dists))
        
        # 计算从目标表面到预测表面的平均距离
        distances_target_to_pred = []
        for target_point in target_surface_coords:
            dists = np.sqrt(np.sum((pred_surface_coords - target_point) ** 2, axis=1))
            distances_target_to_pred.append(np.min(dists))
        
        # 计算平均表面距离
        asd = (np.mean(distances_pred_to_target) + np.mean(distances_target_to_pred)) / 2.0
        
        asd_scores[f'ASD_{region_name}'] = float(asd)
    
    return asd_scores


def calculate_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, float]:
    """
    计算所有评估指标
    
    Args:
        pred: 预测结果 [H, W, D]
        target: 真实标签 [H, W, D]
        spacing: 体素间距，用于Hausdorff距离和ASD计算
    
    Returns:
        metrics: 包含所有指标的字典
    """
    metrics = {}
    
    # Dice系数
    dice_scores = calculate_dice(pred, target)
    metrics.update(dice_scores)
    
    # Recall
    recall_scores = calculate_recall(pred, target)
    metrics.update(recall_scores)
    
    # Hausdorff距离
    if spacing is not None:
        hd_scores = calculate_hausdorff_distance(pred, target, spacing)
        metrics.update(hd_scores)
    
    # 平均表面距离 (ASD)
    if spacing is not None:
        asd_scores = calculate_average_surface_distance(pred, target, spacing)
        metrics.update(asd_scores)
    
    return metrics

