"""
数据加载器模块

提供BraTS数据集的数据加载功能，支持：
1. 多模态数据加载
2. 模态缺失处理
3. 数据增强
4. 批量加载
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Callable
import random

from .preprocess import (
    preprocess_brats_data,
    create_availability_mask,
    crop_or_pad,
)


class BraTSDataset(Dataset):
    """
    BraTS数据集加载器
    
    支持加载FLAIR、T1ce、T1、T2四个模态的数据，并可以模拟模态缺失。
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        modalities: List[str] = ['flair', 't1ce', 't1', 't2'],
        normalize: bool = True,
        normalize_method: str = 'z_score',
        augment: bool = False,
        target_shape: Optional[Tuple[int, int, int]] = None,
        missing_prob: float = 0.0,
        missing_modalities: Optional[List[int]] = None,
    ):
        """
        初始化数据集
        
        Args:
            data_root: 数据根目录
            split: 数据集分割，'train' 或 'val' 或 'test'
            modalities: 模态列表
            normalize: 是否归一化
            normalize_method: 归一化方法
            augment: 是否进行数据增强
            target_shape: 目标形状 (H, W, D)，如果提供将进行裁剪/填充
            missing_prob: 模态缺失概率（用于训练时模拟缺失）
            missing_modalities: 指定缺失的模态索引列表
        """
        self.data_root = data_root
        self.split = split
        self.modalities = modalities
        self.normalize = normalize
        self.normalize_method = normalize_method
        self.augment = augment
        self.target_shape = target_shape
        self.missing_prob = missing_prob
        self.missing_modalities = missing_modalities
        
        # 加载数据列表
        self.data_list = self._load_data_list()
        
        print(f"加载 {split} 数据集: {len(self.data_list)} 个样本")
    
    def _load_data_list(self) -> List[str]:
        """
        加载数据列表
        
        Returns:
            data_list: 数据样本ID列表
        """
        # 这里假设数据目录结构为：
        # data_root/
        #   train/
        #     case_001/
        #       flair.nii.gz
        #       t1ce.nii.gz
        #       t1.nii.gz
        #       t2.nii.gz
        #       seg.nii.gz
        #     ...
        
        split_dir = os.path.join(self.data_root, self.split)
        if not os.path.exists(split_dir):
            # 如果目录不存在，返回空列表（用于测试）
            print(f"警告: 数据目录不存在: {split_dir}")
            return []
        
        # 获取所有case目录
        data_list = []
        for item in os.listdir(split_dir):
            case_dir = os.path.join(split_dir, item)
            if os.path.isdir(case_dir):
                # 检查是否包含所有必需的模态文件
                has_all_modals = True
                for modal in self.modalities:
                    modal_file = os.path.join(case_dir, f"{modal}.nii.gz")
                    if not os.path.exists(modal_file):
                        has_all_modals = False
                        break
                
                if has_all_modals:
                    data_list.append(item)
        
        return sorted(data_list)
    
    def _load_nifti(self, file_path: str):
        """
        加载NIfTI文件
        
        Args:
            file_path: NIfTI文件路径
        
        Returns:
            volume: 3D体积数据
            spacing: 体素间距 (z, y, x) 或 None
            affine: 仿射变换矩阵 或 None
        """
        try:
            # 这里使用nibabel库加载NIfTI文件
            # 如果没有安装，可以返回零数组作为占位符
            import nibabel as nib
            nii = nib.load(file_path)
            volume = nii.get_fdata()
            
            # 获取体素间距
            # NIfTI文件的header中包含体素尺寸信息
            header = nii.header
            spacing = tuple(header['pixdim'][1:4])  # 获取x, y, z方向的体素尺寸
            
            # 获取仿射变换矩阵
            affine = nii.affine
            
            return volume.astype(np.float32), spacing, affine
        except ImportError:
            print("警告: nibabel未安装，无法加载NIfTI文件。请安装: pip install nibabel")
            # 返回零数组作为占位符
            if self.target_shape:
                volume = np.zeros(self.target_shape, dtype=np.float32)
            else:
                volume = np.zeros((128, 128, 128), dtype=np.float32)
            return volume, (1.0, 1.0, 1.0), None
        except Exception as e:
            print(f"加载文件错误 {file_path}: {str(e)}")
            if self.target_shape:
                volume = np.zeros(self.target_shape, dtype=np.float32)
            else:
                volume = np.zeros((128, 128, 128), dtype=np.float32)
            return volume, (1.0, 1.0, 1.0), None
    
    def __len__(self) -> int:
        return len(self.data_list)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取数据样本
        
        Args:
            idx: 样本索引
        
        Returns:
            sample: 包含以下键的字典：
                - 'modalities': 多模态数据 [M, H, W, D]
                - 'segmentation': 分割标签 [H, W, D]（如果可用）
                - 'availability_mask': 可用性掩码 [M]
                - 'case_id': case ID字符串
                - 'spacing': 体素间距 (z, y, x)（如果可用）
                - 'affine': 仿射变换矩阵（如果可用）
        """
        case_id = self.data_list[idx]
        case_dir = os.path.join(self.data_root, self.split, case_id)
        
        # 加载模态数据
        modalities_dict = {}
        spacing = None
        affine = None
        
        for modal in self.modalities:
            modal_file = os.path.join(case_dir, f"{modal}.nii.gz")
            if os.path.exists(modal_file):
                volume, modal_spacing, modal_affine = self._load_nifti(modal_file)
                modalities_dict[modal] = volume
                # 使用第一个可用模态的spacing和affine
                if spacing is None:
                    spacing = modal_spacing
                if affine is None:
                    affine = modal_affine
            else:
                modalities_dict[modal] = None
        
        # 加载分割标签（如果存在）
        seg_file = os.path.join(case_dir, "seg.nii.gz")
        segmentation = None
        if os.path.exists(seg_file):
            seg_volume, seg_spacing, seg_affine = self._load_nifti(seg_file)
            segmentation = seg_volume
            # 如果分割标签有spacing信息，优先使用
            if seg_spacing is not None and seg_spacing != (1.0, 1.0, 1.0):
                spacing = seg_spacing
            if seg_affine is not None:
                affine = seg_affine
        
        # 预处理
        modalities_dict = preprocess_brats_data(
            modalities_dict,
            normalize=self.normalize,
            normalize_method=self.normalize_method,
        )
        
        # 裁剪/填充到目标形状
        if self.target_shape:
            for modal in self.modalities:
                if modalities_dict[modal] is not None:
                    modalities_dict[modal] = crop_or_pad(
                        modalities_dict[modal],
                        self.target_shape,
                        mode='random' if self.augment else 'center',
                    )
            if segmentation is not None:
                segmentation = crop_or_pad(
                    segmentation,
                    self.target_shape,
                    mode='random' if self.augment else 'center',
                )
        
        # 数据增强（如果启用）
        if self.augment and self.split == 'train':
            modalities_dict, segmentation = self._augment(modalities_dict, segmentation)
        
        # 转换为torch tensor
        modalities_list = []
        availability_list = []
        for modal in self.modalities:
            if modalities_dict[modal] is not None:
                # 转换为tensor，形状为 [H, W, D]
                modal_tensor = torch.from_numpy(modalities_dict[modal])
                modalities_list.append(modal_tensor)
                availability_list.append(1)
            else:
                # 如果模态缺失，使用零数组
                if self.target_shape:
                    zero_vol = np.zeros(self.target_shape, dtype=np.float32)
                else:
                    # 使用第一个可用模态的形状
                    if modalities_list:
                        zero_vol = np.zeros_like(modalities_list[0].numpy())
                    else:
                        zero_vol = np.zeros((128, 128, 128), dtype=np.float32)
                modalities_list.append(torch.from_numpy(zero_vol))
                availability_list.append(0)
        
        # 堆叠模态 [M, H, W, D]
        modalities_tensor = torch.stack(modalities_list, dim=0)  # [M, H, W, D]
        
        # 生成可用性掩码
        if self.split == 'train' and (self.missing_prob > 0 or self.missing_modalities is not None):
            # 训练时模拟模态缺失，先生成 [1, M] 再压缩为 [M]
            availability_mask = create_availability_mask(
                num_modalities=len(self.modalities),
                missing_prob=self.missing_prob,
                missing_modalities=self.missing_modalities,
                batch_size=1,
            )[0]  # [M]
        else:
            # 验证/测试时使用实际可用性
            availability_mask = torch.tensor(availability_list, dtype=torch.float32)  # [M]
        
        # 应用可用性掩码（将缺失模态置零）
        for m in range(len(self.modalities)):
            if availability_mask[m] == 0:
                modalities_tensor[m] = 0
        
        # 准备输出
        sample = {
            'modalities': modalities_tensor,        # [M, H, W, D] -> DataLoader后为 [B, M, H, W, D]
            'availability_mask': availability_mask, # [M] -> DataLoader后为 [B, M]
            'case_id': case_id,
        }
        
        if segmentation is not None:
            sample['segmentation'] = torch.from_numpy(segmentation).long()
        
        # 添加spacing和affine信息（如果可用）
        if spacing is not None:
            # 将spacing转换为numpy数组以便在DataLoader中正确处理
            if isinstance(spacing, tuple):
                sample['spacing'] = np.array(spacing, dtype=np.float32)
            else:
                sample['spacing'] = spacing
        if affine is not None:
            # affine已经是numpy数组
            sample['affine'] = affine
        
        return sample
    
    def _augment(
        self,
        modalities_dict: Dict[str, np.ndarray],
        segmentation: Optional[np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
        """
        数据增强
        
        Args:
            modalities_dict: 模态数据字典
            segmentation: 分割标签
        
        Returns:
            augmented_modalities: 增强后的模态数据
            augmented_segmentation: 增强后的分割标签
        """
        # 随机翻转
        if random.random() > 0.5:
            axis = random.randint(0, 2)
            for modal in self.modalities:
                if modalities_dict[modal] is not None:
                    modalities_dict[modal] = np.flip(modalities_dict[modal], axis=axis)
            if segmentation is not None:
                segmentation = np.flip(segmentation, axis=axis)
        
        # 随机旋转90度
        if random.random() > 0.5:
            k = random.randint(1, 3)
            for modal in self.modalities:
                if modalities_dict[modal] is not None:
                    modalities_dict[modal] = np.rot90(modalities_dict[modal], k=k, axes=(0, 1))
            if segmentation is not None:
                segmentation = np.rot90(segmentation, k=k, axes=(0, 1))
        
        return modalities_dict, segmentation


def create_dataloader(
    data_root: str,
    split: str = 'train',
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
    sampler=None,
    **dataset_kwargs,
) -> DataLoader:
    """
    创建数据加载器
    
    Args:
        data_root: 数据根目录
        split: 数据集分割
        batch_size: batch大小
        shuffle: 是否打乱（如果提供了sampler，此参数会被忽略）
        num_workers: 工作进程数
        sampler: 采样器（用于分布式训练）
        **dataset_kwargs: 传递给BraTSDataset的其他参数
    
    Returns:
        dataloader: PyTorch DataLoader
    """
    dataset = BraTSDataset(
        data_root=data_root,
        split=split,
        **dataset_kwargs,
    )
    
    # 如果提供了sampler，需要先创建dataset再设置sampler的dataset
    if sampler is not None:
        sampler.dataset = dataset
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler,
    )
    
    return dataloader

