"""
评估脚本

用于评估训练好的模型性能
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baselines import RFNet_TAMCAM, UNet3D_TAMCAM
from data import create_dataloader
from utils.metrics import calculate_metrics
from utils.logger import setup_logger


def evaluate(model, dataloader, device, logger):
    """评估模型"""
    model.eval()
    all_metrics = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Evaluating')
        for batch in pbar:
            modalities = batch['modalities'].to(device)
            availability_mask = batch['availability_mask'].to(device)
            segmentation = batch['segmentation'].to(device)
            case_ids = batch['case_id']
            
            # 前向传播
            output = model(modalities, availability_mask, return_logits=False)
            
            # 计算指标
            pred = torch.argmax(output, dim=1).cpu().numpy()
            target = segmentation.cpu().numpy()
            
            # 获取体素间距（从数据中读取）
            spacing_batch = batch.get('spacing', None)
            
            for b in range(pred.shape[0]):
                # 获取该样本的spacing
                if spacing_batch is not None:
                    spacing = spacing_batch[b] if isinstance(spacing_batch, (list, tuple)) else spacing_batch
                    # 确保spacing是tuple格式
                    if isinstance(spacing, torch.Tensor):
                        spacing = tuple(spacing.cpu().numpy())
                    elif isinstance(spacing, np.ndarray):
                        spacing = tuple(spacing)
                else:
                    spacing = (1.0, 1.0, 1.0)  # 默认间距
                
                metrics = calculate_metrics(pred[b], target[b], spacing=spacing)
                metrics['case_id'] = case_ids[b] if isinstance(case_ids, list) else case_ids[b]
                all_metrics.append(metrics)
    
    # 计算平均指标
    avg_metrics = {}
    if all_metrics:
        metric_keys = [k for k in all_metrics[0].keys() if k != 'case_id']
        for key in metric_keys:
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
            logger.info(f"{key}: {avg_metrics[key]:.4f}")
    
    return avg_metrics, all_metrics


def main():
    parser = argparse.ArgumentParser(description='评估TA-MCAM模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--split', type=str, default='test', help='评估数据集分割')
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
        split=args.split,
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
    
    # 评估
    avg_metrics, all_metrics = evaluate(model, test_loader, device, logger)
    
    logger.info("=" * 50)
    logger.info("评估结果汇总:")
    for key, value in avg_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    logger.info("=" * 50)


if __name__ == '__main__':
    main()

