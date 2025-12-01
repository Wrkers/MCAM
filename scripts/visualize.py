"""
可视化脚本

用于可视化测试集的分割结果
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from tqdm import tqdm
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baselines import RFNet_TAMCAM, UNet3D_TAMCAM
from data import create_dataloader
from utils.logger import setup_logger


def find_tumor_slices(segmentation: np.ndarray, num_slices: int = 3) -> list:
    """
    自动找到包含肿瘤的切片
    
    Args:
        segmentation: 分割标签 [H, W, D]
        num_slices: 需要找到的切片数量
    
    Returns:
        slice_indices: 切片索引列表
    """
    # 找到所有包含肿瘤的切片（非背景体素）
    tumor_slices = []
    for d in range(segmentation.shape[2]):
        slice_data = segmentation[:, :, d]
        if np.any(slice_data > 0):  # 包含非背景体素
            tumor_slices.append(d)
    
    if len(tumor_slices) == 0:
        # 如果没有找到肿瘤，返回中间切片
        return [segmentation.shape[2] // 2]
    
    # 均匀选择切片
    if len(tumor_slices) <= num_slices:
        return tumor_slices
    else:
        # 均匀分布选择
        indices = np.linspace(0, len(tumor_slices) - 1, num_slices, dtype=int)
        return [tumor_slices[i] for i in indices]


def save_segmentation_visualization(
    modalities: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    case_id: str,
    output_dir: str,
    slice_idx: int = None,
):
    """
    保存分割结果可视化
    
    Args:
        modalities: 多模态输入 [M, H, W, D]
        pred: 预测结果 [H, W, D]
        target: 真实标签 [H, W, D]
        case_id: case ID
        output_dir: 输出目录
        slice_idx: 要可视化的切片索引（如果为None，选择中间切片）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 选择切片
    if slice_idx is None:
        # 使用预测结果自动选择包含肿瘤的切片
        slice_idx = find_tumor_slices(pred, num_slices=1)[0]
    
    # 定义颜色映射
    # 背景=0 (黑色), WT=1 (红色), TC=2 (绿色), ET=3 (蓝色)
    colors = ['black', 'red', 'green', 'blue']
    cmap = ListedColormap(colors)
    
    # 创建图形
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f'Case: {case_id} - Slice {slice_idx}', fontsize=16)
    
    # 模态名称
    modal_names = ['FLAIR', 'T1ce', 'T1', 'T2']
    
    # 第一行：显示各模态和预测结果
    for i in range(4):
        ax = axes[0, i]
        if i < len(modal_names):
            # 显示模态
            modal_slice = modalities[i, :, :, slice_idx]
            ax.imshow(modal_slice, cmap='gray')
            ax.set_title(f'{modal_names[i]}', fontsize=12)
        else:
            # 显示预测结果
            pred_slice = pred[:, :, slice_idx]
            ax.imshow(pred_slice, cmap=cmap, vmin=0, vmax=3)
            ax.set_title('Prediction', fontsize=12)
        ax.axis('off')
    
    # 第二行：显示各模态和真实标签
    for i in range(4):
        ax = axes[1, i]
        if i < len(modal_names):
            # 显示模态（带预测叠加）
            modal_slice = modalities[i, :, :, slice_idx]
            ax.imshow(modal_slice, cmap='gray', alpha=0.7)
            pred_slice = pred[:, :, slice_idx]
            ax.imshow(pred_slice, cmap=cmap, vmin=0, vmax=3, alpha=0.3)
            ax.set_title(f'{modal_names[i]} + Pred', fontsize=12)
            else:
            # 显示真实标签
            if target is not None:
                target_slice = target[:, :, slice_idx]
                ax.imshow(target_slice, cmap=cmap, vmin=0, vmax=3)
                ax.set_title('Ground Truth', fontsize=12)
            else:
                ax.axis('off')
        ax.axis('off')
    
    # 保存图像
    output_path = os.path.join(output_dir, f'{case_id}_slice_{slice_idx}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def save_3d_segmentation_nifti(
    pred: np.ndarray,
    case_id: str,
    output_dir: str,
    affine: np.ndarray = None,
    spacing: np.ndarray = None,
):
    """
    保存3D分割结果为NIfTI文件
    
    Args:
        pred: 预测结果 [H, W, D]
        case_id: case ID
        output_dir: 输出目录
        affine: 仿射变换矩阵（如果提供）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建NIfTI图像
    if affine is None:
        affine = np.eye(4)
    
    nii_img = nib.Nifti1Image(pred.astype(np.uint8), affine)
    # 如有spacing信息，写入header的zooms
    if spacing is not None:
        spacing_arr = np.asarray(spacing, dtype=float).ravel()
        if spacing_arr.size >= 3:
            zooms = tuple(float(x) for x in spacing_arr[:3])
            header = nii_img.header
            try:
                header.set_zooms(zooms + (1.0,))
            except Exception:
                pass
    
    # 保存
    output_path = os.path.join(output_dir, f'{case_id}_pred.nii.gz')
    nib.save(nii_img, output_path)
    
    return output_path


def visualize_test_results(
    model,
    test_loader,
    device,
    output_dir: str,
    save_nifti: bool = True,
    num_slices: int = 3,
):
    """
    可视化测试结果
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备
        output_dir: 输出目录
        save_nifti: 是否保存NIfTI文件
        num_slices: 每个case保存的切片数量
    """
    model.eval()
    
    vis_dir = os.path.join(output_dir, 'visualizations')
    nifti_dir = os.path.join(output_dir, 'nifti_predictions')
    
    os.makedirs(vis_dir, exist_ok=True)
    if save_nifti:
        os.makedirs(nifti_dir, exist_ok=True)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc='Visualizing')):
            modalities = batch['modalities'].to(device)
            availability_mask = batch['availability_mask'].to(device)
            segmentation = batch.get('segmentation', None)
            case_ids = batch['case_id']
            spacing = batch.get('spacing', None)
            affine = batch.get('affine', None)
            
            # 前向传播
            output = model(modalities, availability_mask, return_logits=False)
            
            # 转换为numpy
            pred = torch.argmax(output, dim=1).cpu().numpy()  # [B, H, W, D]
            modalities_np = modalities.cpu().numpy()  # [B, M, H, W, D]
            
            for b in range(pred.shape[0]):
                case_id = case_ids[b] if isinstance(case_ids, list) else case_ids[b]
                pred_b = pred[b]
                modalities_b = modalities_np[b]
                
                # 获取spacing和affine（如果可用）
                case_spacing = spacing[b] if spacing is not None else None
                case_affine = affine[b] if affine is not None else None
                
                # 自动选择包含肿瘤的切片
                if segmentation is not None:
                    # 使用真实标签选择切片
                    target_b = segmentation[b].numpy()
                    slice_indices = find_tumor_slices(target_b, num_slices=num_slices)
                else:
                    # 使用预测结果选择切片
                    slice_indices = find_tumor_slices(pred_b, num_slices=num_slices)
                
                # 可视化每个切片
                target_b = segmentation[b].numpy() if segmentation is not None else None
                for slice_idx in slice_indices:
                    save_segmentation_visualization(
                        modalities_b,
                        pred_b,
                        target_b,
                        case_id,
                        vis_dir,
                        slice_idx=int(slice_idx),
                    )
                
                # 保存NIfTI文件
                if save_nifti:
                    save_3d_segmentation_nifti(
                        pred_b,
                        case_id,
                        nifti_dir,
                        affine=case_affine,
                        spacing=case_spacing,
                    )
    
    print(f"可视化结果已保存到: {vis_dir}")
    if save_nifti:
        print(f"NIfTI预测结果已保存到: {nifti_dir}")


def main():
    parser = argparse.ArgumentParser(description='可视化测试集分割结果')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--output_dir', type=str, default='./test_results', help='输出目录')
    parser.add_argument('--save_nifti', action='store_true', help='是否保存NIfTI文件')
    parser.add_argument('--num_slices', type=int, default=3, help='每个case保存的切片数量')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logger(log_to_file=False)
    
    logger.info(f"使用设备: {device}")
    logger.info(f"加载检查点: {args.checkpoint}")
    
    # 创建数据加载器
    test_loader = create_dataloader(
        data_root=config['data']['data_root'],
        split='test',
        batch_size=1,
        shuffle=False,
        **config['data'].get('dataset_kwargs', {}),
    )
    
    # 创建模型（根据配置选择RFNet或UNet3D）
    model_type = config['model'].get('type', 'rfnet').lower()
    
    if model_type == 'rfnet':
        model = RFNet_TAMCAM(
            num_cls=config['model']['num_classes'],
            tamcam_config=config['model'].get('tamcam_kwargs', {}),
            insert_position=config['model'].get('insert_position', 'x3_x4'),
        ).to(device)
    elif model_type == 'unet3d':
        model = UNet3D_TAMCAM(
            num_modalities=config['model'].get('num_modalities', 4),
            base_channels=config['model'].get('base_channels', 64),
            num_levels=config['model'].get('num_levels', 4),
            out_channels=config['model']['num_classes'],
            tamcam_config=config['model'].get('tamcam_kwargs', {}),
        ).to(device)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    # 加载检查点
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"加载模型完成，最佳Dice: {checkpoint.get('best_dice', 'N/A')}")
    
    # 可视化
    visualize_test_results(
        model,
        test_loader,
        device,
        args.output_dir,
        save_nifti=args.save_nifti,
        num_slices=args.num_slices,
    )


if __name__ == '__main__':
    main()


