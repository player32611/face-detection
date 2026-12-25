
import os
import random
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from configs.config_loader import load_config
from datasets.loader import build_dataloader

from models.detector import FaceDetector
from models.points import PointGenerator
from models.assigner import TargetAssigner
from models.loss import DetectionLoss

from training.target_builder import TrainingTargetBuilder
from training.logger import create_logger

def set_seed(seed: int):
    """固定随机种子，便于复现实验。"""
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def move_batch_to_device(batch: Dict, device):
    """
    将需要参与模型计算的数据移动到设备。

    boxes 保持为 list，因为每张图片的人脸数量不同。
    """
    batch["images"] = batch["images"].to(
        device,
        non_blocking=True,
    )

    batch["boxes"] = [
        boxes.to(device, non_blocking=True)
        for boxes in batch["boxes"]
    ]

    return batch



def build_target_builder(config):
    """创建点生成器和训练目标分配器。"""

    point_generator = PointGenerator(
        strides=config.strides,
        offset=0.5,
    )

    target_assigner = TargetAssigner(
        strides=config.strides,
        regression_ranges=(
            (-1, 64),
            (64, 128),
            (128, float("inf")),
        ),
        level_names=("p3", "p4", "p5"),
    )

    return TrainingTargetBuilder(
        point_generator=point_generator,
        target_assigner=target_assigner,
    )

def build_model(config, device):
    """根据 YAML 配置创建检测模型。"""

    model = FaceDetector(
        num_classes=config.num_classes,
        backbone_channels=config.backbone_channels,
        fpn_channels=config.fpn_channels,
        tower_depth=config.tower_depth,
        blocks_per_stage=config.blocks_per_stage,
    )

    return model.to(device)

def build_optimizer(model, config):
    """创建 AdamW 优化器。"""

    return AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )


def compute_loss(criterion, predictions, targets):
    return criterion(predictions, targets)

def train_one_epoch(
    model,
    loader,
    target_builder,
    criterion,
    optimizer,
    scaler,
    device,
    config,
    epoch,
    logger,
):
    """执行一个训练 epoch。"""

    model.train()

    total_loss_sum = 0.0
    cls_loss_sum = 0.0
    bbox_loss_sum = 0.0
    centerness_loss_sum = 0.0

    total_positive = 0
    num_batches = len(loader)

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        images = batch["images"]

        # 是否启用 CUDA AMP
        amp_enabled = (
            config.use_amp
            and device.type == "cuda"
        )

        with torch.cuda.amp.autocast(
            enabled=amp_enabled
        ):
            # 1. 前向传播
            output = model(images)
            predictions = output["predictions"]

            # 2. 生成训练目标
            targets = target_builder(
                predictions=predictions,
                gt_boxes=batch["boxes"],
                gt_attributes=batch["attributes"],
            )

            # 3. 计算损失
            loss_dict = compute_loss(
                criterion=criterion,
                predictions=predictions,
                targets=targets,
            )

            loss = loss_dict["total_loss"]

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)

            raise RuntimeError(
                f"检测到非有限损失：epoch={epoch}, "
                f"step={step}, loss={loss.item()}"
            )

        # 4. 梯度累积
        current_group_size = min(
            config.accumulation_steps,
            num_batches - (
                    step // config.accumulation_steps
            ) * config.accumulation_steps,
        )

        loss_for_backward = loss / current_group_size
        scaler.scale(loss_for_backward).backward()

        # 最后一个 batch 也需要更新参数
        should_update = (
            (step + 1) % config.accumulation_steps == 0
            or (step + 1) == num_batches
        )

        if should_update:
            # 先反缩放，再执行梯度裁剪
            scaler.unscale_(optimizer)

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.max_grad_norm,
            )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        # 5. 统计日志
        total_loss_sum += loss.detach().item()
        cls_loss_sum += loss_dict["cls_loss"].detach().item()
        bbox_loss_sum += loss_dict["bbox_loss"].detach().item()
        centerness_loss_sum += (
            loss_dict["centerness_loss"].detach().item()
        )

        num_positive = loss_dict["num_positive"]

        if isinstance(num_positive, torch.Tensor):
            num_positive = num_positive.detach().item()

        total_positive += int(num_positive)

        if (
            (step + 1) % config.log_interval == 0
            or (step + 1) == num_batches
        ):
            logger.info(
                f"Epoch [{epoch}] "
                f"Step [{step + 1}/{num_batches}] "
                f"Loss: {loss.item():.4f} "
                f"Cls: {loss_dict['cls_loss'].item():.4f} "
                f"BBox: {loss_dict['bbox_loss'].item():.4f} "
                f"Center: {loss_dict['centerness_loss'].item():.4f} "
                f"Positive: {num_positive}"
            )

    if num_batches == 0:
        raise RuntimeError("训练 DataLoader 没有数据")

    return {
        "total_loss": total_loss_sum / num_batches,
        "cls_loss": cls_loss_sum / num_batches,
        "bbox_loss": bbox_loss_sum / num_batches,
        "centerness_loss": (
            centerness_loss_sum / num_batches
        ),
        "num_positive": total_positive,
    }


@torch.no_grad()
def validate(
    model,
    loader,
    target_builder,
    criterion,
    device,
    config,
):
    """执行验证，不更新模型参数。"""

    model.eval()

    total_loss_sum = 0.0
    cls_loss_sum = 0.0
    bbox_loss_sum = 0.0
    centerness_loss_sum = 0.0

    total_positive = 0
    num_batches = len(loader)

    amp_enabled = (
        config.use_amp
        and device.type == "cuda"
    )

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        images = batch["images"]

        with torch.cuda.amp.autocast(
            enabled=amp_enabled
        ):
            output = model(images)

            predictions = output["predictions"]

            targets = target_builder(
                predictions=predictions,
                gt_boxes=batch["boxes"],
                gt_attributes=batch["attributes"],
            )

            loss_dict = compute_loss(
                criterion=criterion,
                predictions=predictions,
                targets=targets,
            )

        total_loss_sum += loss_dict["total_loss"].item()
        cls_loss_sum += loss_dict["cls_loss"].item()
        bbox_loss_sum += loss_dict["bbox_loss"].item()
        centerness_loss_sum += (
            loss_dict["centerness_loss"].item()
        )

        num_positive = loss_dict["num_positive"]

        if isinstance(num_positive, torch.Tensor):
            num_positive = num_positive.item()

        total_positive += int(num_positive)

    if num_batches == 0:
        raise RuntimeError("验证 DataLoader 没有数据")

    return {
        "total_loss": total_loss_sum / num_batches,
        "cls_loss": cls_loss_sum / num_batches,
        "bbox_loss": bbox_loss_sum / num_batches,
        "centerness_loss": (
            centerness_loss_sum / num_batches
        ),
        "num_positive": total_positive,
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_val_loss,
):
    """保存训练状态，支持后续恢复。"""

    os.makedirs(
        os.path.dirname(path) or ".",
        exist_ok=True,
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
        },
        path,
    )



def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
):
    """恢复模型和完整训练状态。"""

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint 不存在: {path}")

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    required_keys = [
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "best_val_loss",
    ]

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(f"Checkpoint 缺少必要字段: {key}")

    # 恢复模型
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    # 恢复优化器
    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    # 恢复学习率调度器
    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    # 恢复混合精度状态
    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_loss = float(checkpoint["best_val_loss"])

    print(f"Checkpoint 恢复成功: {path}")
    print(f"上次完成 Epoch: {start_epoch - 1}")
    print(f"下次开始 Epoch: {start_epoch}")
    print(f"历史最佳验证损失: {best_val_loss:.6f}")

    return start_epoch, best_val_loss



def main():
    config = load_config()

    set_seed(config.seed)

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    logger = create_logger(config.log_dir)

    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"配置要求使用 {config.device}，但当前 CUDA 不可用。"
        )

    device = torch.device(config.device)

    logger.info(f"训练设备: {device}")

    if device.type == "cuda":
        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    # 1. 创建 DataLoader
    train_loader = build_dataloader(
        annotation_file=config.train_annotation,
        image_root=config.train_image_root,
        batch_size=config.batch_size,
        image_size=config.image_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        augment=True,
    )

    val_loader = build_dataloader(
        annotation_file=config.val_annotation,
        image_root=config.val_image_root,
        batch_size=config.batch_size,
        image_size=config.image_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        augment=False,
    )

    logger.info(
        f"训练集图片数: {len(train_loader.dataset)}"
    )

    logger.info(
        f"验证集图片数: {len(val_loader.dataset)}"
    )

    # 2. 初始化模型、目标构建器、损失函数
    model = build_model(config, device)

    target_builder = build_target_builder(config)

    criterion = DetectionLoss(
        strides=config.strides,
    )

    optimizer = build_optimizer(model, config)

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.scheduler_epochs,
        eta_min=config.min_lr,
    )

    amp_enabled = (
        config.use_amp
        and device.type == "cuda"
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=amp_enabled
    )

    # 3. 可选：恢复训练
    start_epoch = 1
    best_val_loss = float("inf")

    if config.resume:
        start_epoch, best_val_loss = load_checkpoint(
            path=config.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )

        logger.info(
            f"恢复训练：从 Epoch {start_epoch} 开始"
        )

    # 4. 训练主循环
    for epoch in range(
        start_epoch,
        config.epochs + 1,
    ):
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info("=" * 60)
        logger.info(
            f"Epoch {epoch}/{config.epochs} "
            f"Learning Rate: {current_lr:.8f}"
        )

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            target_builder=target_builder,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            config=config,
            epoch=epoch,
            logger=logger,
        )

        val_metrics = validate(
            model=model,
            loader=val_loader,
            target_builder=target_builder,
            criterion=criterion,
            device=device,
            config=config,
        )

        scheduler.step()

        logger.info(
            f"Epoch {epoch} 训练结果："
            f"Loss={train_metrics['total_loss']:.4f}, "
            f"Cls={train_metrics['cls_loss']:.4f}, "
            f"BBox={train_metrics['bbox_loss']:.4f}, "
            f"Center={train_metrics['centerness_loss']:.4f}"
        )

        logger.info(
            f"Epoch {epoch} 验证结果："
            f"Loss={val_metrics['total_loss']:.4f}, "
            f"Cls={val_metrics['cls_loss']:.4f}, "
            f"BBox={val_metrics['bbox_loss']:.4f}, "
            f"Center={val_metrics['centerness_loss']:.4f}"
        )

        # 验证损失更低时，保存最佳模型
        if val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]

            save_checkpoint(
                path=os.path.join(
                    config.checkpoint_dir,
                    "best.pth",
                ),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_loss=best_val_loss,
            )

            logger.info(
                f"发现最佳模型，验证损失: "
                f"{best_val_loss:.4f}"
            )

        # 更新 latest 中记录的最佳验证损失
        save_checkpoint(
            path=os.path.join(
                config.checkpoint_dir,
                "latest.pth",
            ),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_loss=best_val_loss,
        )

    logger.info("训练完成！")


if __name__ == "__main__":
    main()
