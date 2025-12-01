"""
训练脚本

用于训练TA-MCAM增强的分割模型
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baselines import RFNet_TAMCAM, UNet3D_TAMCAM
from data import BraTSDataset, create_dataloader
from utils.metrics import calculate_metrics
from utils.logger import setup_logger


class DiceLoss(nn.Module):
    """Dice损失函数"""
    
    def __init__(self, num_classes=4, ignore_background=True, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_background = ignore_background
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: 预测logits [B, C, H, W, D]
            target: 真实标签 [B, H, W, D]
        """
        pred_softmax = torch.softmax(pred, dim=1)
        
        loss = 0.0
        start_class = 1 if self.ignore_background else 0
        
        for cls in range(start_class, self.num_classes):
            pred_cls = pred_softmax[:, cls]
            target_cls = (target == cls).float()
            
            intersection = (pred_cls * target_cls).sum()
            union = pred_cls.sum() + target_cls.sum()
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            loss += 1.0 - dice
        
        return loss / (self.num_classes - start_class)


class CombinedLoss(nn.Module):
    """组合损失函数：Dice Loss + CrossEntropy Loss"""
    
    def __init__(self, num_classes=4, ignore_background=True, dice_weight=0.5, ce_weight=0.5, smooth=1e-5):
        super(CombinedLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_background = ignore_background
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.smooth = smooth
        
        self.dice_loss = DiceLoss(num_classes, ignore_background, smooth)
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=0 if ignore_background else None)
    
    def forward(self, pred, target):
        """
        Args:
            pred: 预测logits [B, C, H, W, D]
            target: 真实标签 [B, H, W, D]
        """
        dice_loss = self.dice_loss(pred, target)
        ce_loss = self.ce_loss(pred, target)
        
        total_loss = self.dice_weight * dice_loss + self.ce_weight * ce_loss
        
        return total_loss, {'dice_loss': dice_loss.item(), 'ce_loss': ce_loss.item()}


def train_epoch(model, dataloader, criterion, optimizer, device, logger, scaler=None, use_amp=False, is_distributed=False):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    total_dice_loss = 0.0
    total_ce_loss = 0.0
    num_batches = 0
    
    # 只在主进程显示进度条
    if is_distributed:
        pbar = tqdm(dataloader, desc='Training') if dist.get_rank() == 0 else dataloader
    else:
        pbar = tqdm(dataloader, desc='Training')
    
    for batch_idx, batch in enumerate(pbar):
        # 获取数据
        modalities = batch['modalities'].to(device)  # [B, M, H, W, D]
        availability_mask = batch['availability_mask'].to(device)  # [B, M]
        segmentation = batch['segmentation'].to(device)  # [B, H, W, D]
        
        # 前向传播
        optimizer.zero_grad()
        
        # 混合精度训练
        if use_amp and scaler is not None:
            with autocast():
                # 模型前向传播
                output, logits = model(modalities, availability_mask, return_logits=True)
                
                # 计算损失
                loss, loss_dict = criterion(logits, segmentation)
            
            # 反向传播（混合精度）
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            # 标准训练
            output, logits = model(modalities, availability_mask, return_logits=True)
            loss, loss_dict = criterion(logits, segmentation)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        total_loss += loss.item()
        total_dice_loss += loss_dict.get('dice_loss', 0.0)
        total_ce_loss += loss_dict.get('ce_loss', 0.0)
        num_batches += 1
        
        # 更新进度条（只在主进程）
        if not is_distributed or dist.get_rank() == 0:
            pbar.set_postfix({
                'loss': loss.item(),
                'dice': loss_dict.get('dice_loss', 0.0),
                'ce': loss_dict.get('ce_loss', 0.0),
            })
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_dice_loss = total_dice_loss / num_batches if num_batches > 0 else 0.0
    avg_ce_loss = total_ce_loss / num_batches if num_batches > 0 else 0.0
    
    return avg_loss, {'dice_loss': avg_dice_loss, 'ce_loss': avg_ce_loss}


def validate(model, dataloader, criterion, device, logger, use_amp=False, is_distributed=False):
    """验证"""
    model.eval()
    total_loss = 0.0
    all_metrics = []
    num_batches = 0
    
    with torch.no_grad():
        if is_distributed:
            pbar = tqdm(dataloader, desc='Validating') if dist.get_rank() == 0 else dataloader
        else:
            pbar = tqdm(dataloader, desc='Validating')
        
        for batch in pbar:
            modalities = batch['modalities'].to(device)
            availability_mask = batch['availability_mask'].to(device)
            segmentation = batch['segmentation'].to(device)
            
            # 前向传播
            if use_amp:
                with autocast():
                    output, logits = model(modalities, availability_mask, return_logits=True)
                    loss, _ = criterion(logits, segmentation)
            else:
                output, logits = model(modalities, availability_mask, return_logits=True)
                loss, _ = criterion(logits, segmentation)
            
            total_loss += loss.item()
            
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
                all_metrics.append(metrics)
            
            num_batches += 1
            if not is_distributed or dist.get_rank() == 0:
                pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # 计算平均指标
    avg_metrics = {}
    if all_metrics:
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
    
    # 分布式训练时，需要同步指标
    if is_distributed:
        # 收集所有进程的指标
        gathered_metrics = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_metrics, avg_metrics)
        
        # 在主进程计算平均
        if dist.get_rank() == 0:
            # 合并所有进程的指标
            combined_metrics = {}
            for key in avg_metrics.keys():
                values = [m[key] for m in gathered_metrics if key in m]
                if values:
                    combined_metrics[key] = np.mean(values)
            avg_metrics = combined_metrics
    
    return avg_loss, avg_metrics


def main():
    parser = argparse.ArgumentParser(description='训练TA-MCAM模型')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 设置设备 & 分布式环境
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logger(
        log_dir=config.get('log_dir', './logs'),
        log_to_file=True,
    )
    
    distributed_requested = config.get('training', {}).get('distributed', False)
    is_distributed = False
    world_size = 1
    global_rank = 0
    local_rank = 0
    
    if distributed_requested:
        env_keys = ('RANK', 'WORLD_SIZE')
        if all(k in os.environ for k in env_keys):
            global_rank = int(os.environ['RANK'])
            world_size = int(os.environ['WORLD_SIZE'])
            local_rank = int(os.environ.get('LOCAL_RANK', 0))
            backend = 'nccl' if torch.cuda.is_available() else 'gloo'
            dist.init_process_group(backend=backend, rank=global_rank, world_size=world_size)
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                device = torch.device('cuda', local_rank)
            is_distributed = True
            logger.info(f"已初始化分布式训练: rank={global_rank}, world_size={world_size}, local_rank={local_rank}")
        else:
            logger.warning("已启用 distributed 配置，但未检测到 RANK/WORLD_SIZE 环境变量，回退到单机模式")
    
    logger.info(f"使用设备: {device}")
    logger.info(f"配置: {config}")
    
    # 创建数据加载器
    train_dataset_kwargs = config['data'].get('dataset_kwargs', {})
    val_dataset_kwargs = config['data'].get('dataset_kwargs', {}).copy()
    
    num_workers = config['training'].get('num_workers', 4)
    if is_distributed:
        train_dataset = BraTSDataset(
            data_root=config['data']['data_root'],
            split='train',
            **train_dataset_kwargs,
        )
        val_dataset = BraTSDataset(
            data_root=config['data']['data_root'],
            split='val',
            **val_dataset_kwargs,
        )
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=global_rank,
            shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=global_rank,
            shuffle=False,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = create_dataloader(
            data_root=config['data']['data_root'],
            split='train',
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=num_workers,
            **train_dataset_kwargs,
        )
        val_loader = create_dataloader(
            data_root=config['data']['data_root'],
            split='val',
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=num_workers,
            **val_dataset_kwargs,
        )
    
    # 创建模型（根据配置选择RFNet或UNet3D）
    model_type = config['model'].get('type', 'rfnet').lower()
    
    if model_type == 'rfnet':
        # 使用RFNet + TA-MCAM（主要基线模型）
        model = RFNet_TAMCAM(
            num_cls=config['model']['num_classes'],
            tamcam_config=config['model'].get('tamcam_kwargs', {}),
            insert_position=config['model'].get('insert_position', 'x3_x4'),
        ).to(device)
    elif model_type == 'unet3d':
        # 使用UNet3D + TA-MCAM（用于前期验证）
        model = UNet3D_TAMCAM(
            num_modalities=config['model'].get('num_modalities', 4),
            base_channels=config['model'].get('base_channels', 64),
            num_levels=config['model'].get('num_levels', 4),
            out_channels=config['model']['num_classes'],
            tamcam_config=config['model'].get('tamcam_kwargs', {}),
        ).to(device)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}。支持的类型: ['rfnet', 'unet3d']")
    
    # 分布式训练包装
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        model_for_info = model.module
    else:
        model_for_info = model
    
    # 打印模型信息（只在主进程）
    if not is_distributed or local_rank == 0:
        model_info = model_for_info.get_model_info()
        logger.info(f"模型信息: {model_info}")
        
        # 计算模型参数量
        total_params = sum(p.numel() for p in model_for_info.parameters())
        trainable_params = sum(p.numel() for p in model_for_info.parameters() if p.requires_grad)
        logger.info(f"总参数量: {total_params:,}")
        logger.info(f"可训练参数量: {trainable_params:,}")
    
    # 创建损失函数和优化器
    loss_config = config['training'].get('loss', {})
    criterion = CombinedLoss(
        num_classes=config['model']['num_classes'],
        dice_weight=loss_config.get('dice_weight', 0.5),
        ce_weight=loss_config.get('ce_weight', 0.5),
        ignore_background=loss_config.get('ignore_background', True),
    )
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training'].get('weight_decay', 1e-4),
    )
    
    # 混合精度训练
    use_amp = config.get('training', {}).get('use_amp', False)
    scaler = GradScaler() if use_amp else None
    if not is_distributed or local_rank == 0:
        if use_amp:
            logger.info("启用混合精度训练 (AMP)")
    
    # 学习率调度器（可选）
    scheduler = None
    if 'scheduler' in config['training']:
        scheduler_config = config['training']['scheduler']
        if scheduler_config.get('type') == 'StepLR':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1),
            )
        elif scheduler_config.get('type') == 'CosineAnnealingLR':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config['training']['num_epochs'],
            )
    
    # 恢复训练（如果指定）
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        if is_distributed:
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if scaler is not None and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch']
        if not is_distributed or local_rank == 0:
            logger.info(f"从epoch {start_epoch}恢复训练")
    
    # 训练循环
    num_epochs = config['training']['num_epochs']
    best_dice = 0.0
    
    for epoch in range(start_epoch, num_epochs):
        if not is_distributed or local_rank == 0:
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
        
        # 分布式训练时，需要设置epoch
        if is_distributed:
            train_loader.sampler.set_epoch(epoch)
        
        # 训练
        train_loss, train_loss_dict = train_epoch(
            model, train_loader, criterion, optimizer, device, logger,
            scaler=scaler, use_amp=use_amp, is_distributed=is_distributed
        )
        if not is_distributed or local_rank == 0:
            logger.info(f"训练损失: {train_loss:.4f} (Dice: {train_loss_dict['dice_loss']:.4f}, CE: {train_loss_dict['ce_loss']:.4f})")
        
        # 验证
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, logger,
            use_amp=use_amp, is_distributed=is_distributed
        )
        if not is_distributed or local_rank == 0:
            logger.info(f"验证损失: {val_loss:.4f}")
            logger.info(f"验证指标: {val_metrics}")
        
        # 更新学习率
        if scheduler is not None:
            scheduler.step()
            if not is_distributed or local_rank == 0:
                current_lr = scheduler.get_last_lr()[0]
                logger.info(f"当前学习率: {current_lr:.6f}")
        
        # 保存最佳模型（只在主进程）
        if not is_distributed or local_rank == 0:
            dice_mean = val_metrics.get('Dice_Mean', 0.0)
            if dice_mean > best_dice:
                best_dice = dice_mean
                model_state = model.module.state_dict() if is_distributed else model.state_dict()
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                    'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
                    'best_dice': best_dice,
                    'config': config,
                }
                save_path = os.path.join(
                    config.get('checkpoint_dir', './checkpoints'),
                    f'best_model_epoch_{epoch+1}.pth',
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(checkpoint, save_path)
                logger.info(f"保存最佳模型: {save_path} (Dice: {best_dice:.4f})")
            
            # 定期保存检查点
            if (epoch + 1) % config['training'].get('save_interval', 10) == 0:
                model_state = model.module.state_dict() if is_distributed else model.state_dict()
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                    'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
                    'best_dice': best_dice,
                    'config': config,
                }
                save_path = os.path.join(
                    config.get('checkpoint_dir', './checkpoints'),
                    f'checkpoint_epoch_{epoch+1}.pth',
                )
                torch.save(checkpoint, save_path)
                logger.info(f"保存检查点: {save_path}")

    if is_distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

