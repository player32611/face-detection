# 计算模型的训练损失

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DetectionLoss(nn.Module):
    """
    FCOS 风格的人脸检测损失函数。

    包含：
        1. 分类损失：Focal Loss
        2. 边界框回归损失：GIoU Loss
        3. 中心度损失：BCEWithLogitsLoss

    输入 predictions:
        {
            "p3": {
                "cls_logits": [B, num_classes, H, W],
                "bbox_reg": [B, 4, H, W],
                "centerness_logits": [B, 1, H, W],
            },
            ...
        }

    输入 targets:
        {
            "p3": {
                "cls_targets": [N, 1] 或 [B, N, 1],
                "bbox_targets": [N, 4] 或 [B, N, 4],
                "centerness_targets": [N, 1] 或 [B, N, 1],
                "matched_gt_indices": [N] 或 [B, N],
            },
            ...
        }

    注意：
        bbox_targets 使用输入图像像素单位。
        bbox_reg 使用特征图网格单位。

        计算回归损失前，会将 bbox_targets 除以对应 stride。
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        level_names: Sequence[str] = ("p3", "p4", "p5"),
        cls_weight: float = 1.0,
        bbox_weight: float = 1.0,
        centerness_weight: float = 1.0,
        eps: float = 1e-6,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
    ):
        super().__init__()

        if len(strides) == 0:
            raise ValueError("strides 不能为空")

        if len(strides) != len(level_names):
            raise ValueError(
                "strides 和 level_names 数量必须一致"
            )

        if any(
            not isinstance(stride, int) or stride <= 0
            for stride in strides
        ):
            raise ValueError("所有 stride 必须是正整数")

        if min(cls_weight, bbox_weight, centerness_weight) < 0:
            raise ValueError("损失权重不能为负数")

        if eps <= 0:
            raise ValueError("eps 必须大于 0")

        self.strides = tuple(strides)
        self.level_names = tuple(level_names)

        self.cls_weight = cls_weight
        self.bbox_weight = bbox_weight
        self.centerness_weight = centerness_weight

        self.eps = eps

        if focal_gamma < 0:
            raise ValueError("focal_gamma 不能为负数")

        if not 0.0 <= focal_alpha <= 1.0:
            raise ValueError("focal_alpha 必须在 [0, 1] 范围内")

        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha)

    @staticmethod
    def flatten_prediction(
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        """
        将预测张量从 [B, C, H, W] 转换为 [B, H*W, C]。
        """

        if prediction.ndim != 4:
            raise ValueError(
                f"预测张量必须是四维，"
                f"当前形状为 {tuple(prediction.shape)}"
            )

        return prediction.permute(
            0, 2, 3, 1
        ).reshape(
            prediction.shape[0],
            -1,
            prediction.shape[1],
        )

    @staticmethod
    def normalize_target_batch(
        target: torch.Tensor,
        batch_size: int,
        expected_channels: int,
        name: str,
    ) -> torch.Tensor:
        """
        统一目标张量的批次维度。

        单张图片：
            [N, C] -> [1, N, C]

        批量图片：
            [B, N, C] -> 保持不变
        """

        if not isinstance(target, torch.Tensor):
            raise TypeError(f"{name} 必须是 Tensor")

        if target.ndim == 2:
            target = target.unsqueeze(0)

        if target.ndim != 3:
            raise ValueError(
                f"{name} 必须是 [N, C] 或 [B, N, C]，"
                f"当前形状为 {tuple(target.shape)}"
            )

        if target.shape[0] != batch_size:
            raise ValueError(
                f"{name} 的 batch size 不匹配："
                f"期望 {batch_size}，实际 {target.shape[0]}"
            )

        if target.shape[-1] != expected_channels:
            raise ValueError(
                f"{name} 最后一维应为 {expected_channels}，"
                f"实际为 {target.shape[-1]}"
            )

        return target

    def sigmoid_focal_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sigmoid Focal Loss。

        对 [0, 1] 分类目标计算 focal 加权后的二元交叉熵，
        返回所有元素损失之和（后续统一按正样本数归一化）。
        """
        p = torch.sigmoid(logits)

        ce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        p_t = p * targets + (1.0 - p) * (1.0 - targets)

        focal_weight = (1.0 - p_t) ** self.focal_gamma

        alpha_t = (
            self.focal_alpha * targets
            + (1.0 - self.focal_alpha) * (1.0 - targets)
        )

        return (alpha_t * focal_weight * ce).sum()

    def compute_giou_loss(
        self,
        pred_ltrb: torch.Tensor,
        target_ltrb: torch.Tensor,
        centerness_targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算中心度加权的 GIoU Loss。

        Args:
            pred_ltrb:
                [N, 4]，特征图网格单位。

            target_ltrb:
                [N, 4]，特征图网格单位。

            centerness_targets:
                [N]，中心度目标。

        Returns:
            标量 GIoU Loss。
        """

        if pred_ltrb.numel() == 0:
            return pred_ltrb.sum()

        pred_left = pred_ltrb[:, 0]
        pred_top = pred_ltrb[:, 1]
        pred_right = pred_ltrb[:, 2]
        pred_bottom = pred_ltrb[:, 3]

        target_left = target_ltrb[:, 0]
        target_top = target_ltrb[:, 1]
        target_right = target_ltrb[:, 2]
        target_bottom = target_ltrb[:, 3]

        # 预测框与真实框的交集宽度和高度
        intersection_width = (
            torch.minimum(pred_left, target_left)
            +
            torch.minimum(pred_right, target_right)
        )

        intersection_height = (
            torch.minimum(pred_top, target_top)
            +
            torch.minimum(pred_bottom, target_bottom)
        )

        intersection = (
            intersection_width * intersection_height
        )

        # 预测框面积
        pred_area = (
            (pred_left + pred_right)
            *
            (pred_top + pred_bottom)
        )

        # 真实框面积
        target_area = (
            (target_left + target_right)
            *
            (target_top + target_bottom)
        )

        union = (
            pred_area + target_area - intersection
        )

        iou = intersection / union.clamp(min=self.eps)

        iou = iou.clamp(min=0.0, max=1.0)

        # 最小外接框面积（两框共享同一网格中心，可直接由 LTRB 计算）
        enclosing_width = (
            torch.maximum(pred_left, target_left)
            + torch.maximum(pred_right, target_right)
        )

        enclosing_height = (
            torch.maximum(pred_top, target_top)
            + torch.maximum(pred_bottom, target_bottom)
        )

        enclosing_area = enclosing_width * enclosing_height

        giou = iou - (
            enclosing_area - union
        ) / enclosing_area.clamp(min=self.eps)

        giou = giou.clamp(min=-1.0, max=1.0)

        giou_loss = 1.0 - giou

        # 中心度加权
        weight_sum = centerness_targets.sum().clamp(
            min=self.eps
        )

        loss = (
            giou_loss * centerness_targets
        ).sum() / weight_sum

        return loss

    def forward(
        self,
        predictions: Dict[str, dict],
        targets: Dict[str, dict],
    ) -> dict:
        """
        计算完整检测损失。

        Args:
            predictions:
                DetectionHead 的原始预测结果。

            targets:
                TargetAssigner 生成的监督目标。

        Returns:
            {
                "cls_loss": 标量,
                "bbox_loss": 标量,
                "centerness_loss": 标量,
                "total_loss": 标量,
                "num_positive": 正样本数量,
            }
        """

        if not isinstance(predictions, dict):
            raise TypeError("predictions 必须是字典")

        if not isinstance(targets, dict):
            raise TypeError("targets 必须是字典")

        expected_names = set(self.level_names)

        if (
            set(predictions.keys()) != expected_names
            or set(targets.keys()) != expected_names
        ):
            raise ValueError(
                f"predictions 和 targets 必须包含 "
                f"{self.level_names}"
            )

        cls_loss_sum = None
        bbox_loss_sum = None
        bbox_weight_sum = None
        centerness_loss_sum = None

        total_positive = 0

        for level_name, stride in zip(
            self.level_names,
            self.strides,
        ):
            prediction = predictions[level_name]
            target = targets[level_name]

            required_prediction_keys = {
                "cls_logits",
                "bbox_reg",
                "centerness_logits",
            }

            required_target_keys = {
                "cls_targets",
                "bbox_targets",
                "centerness_targets",
            }

            if not required_prediction_keys.issubset(
                prediction.keys()
            ):
                raise ValueError(
                    f"{level_name} 缺少必要的预测字段"
                )

            if not required_target_keys.issubset(
                target.keys()
            ):
                raise ValueError(
                    f"{level_name} 缺少必要的目标字段"
                )

            # --------------------------------------------------
            # 1. 展平模型预测
            # --------------------------------------------------

            cls_logits = self.flatten_prediction(
                prediction["cls_logits"]
            )

            bbox_reg = self.flatten_prediction(
                prediction["bbox_reg"]
            )

            centerness_logits = self.flatten_prediction(
                prediction["centerness_logits"]
            )

            batch_size = cls_logits.shape[0]

            # --------------------------------------------------
            # 2. 统一标签张量的批次维度
            # --------------------------------------------------

            cls_targets = self.normalize_target_batch(
                target["cls_targets"],
                batch_size,
                cls_logits.shape[-1],
                f"{level_name}.cls_targets",
            )

            bbox_targets = self.normalize_target_batch(
                target["bbox_targets"],
                batch_size,
                4,
                f"{level_name}.bbox_targets",
            )

            centerness_targets = self.normalize_target_batch(
                target["centerness_targets"],
                batch_size,
                1,
                f"{level_name}.centerness_targets",
            )

            if (
                cls_targets.shape[1] != cls_logits.shape[1]
                or bbox_targets.shape[1] != bbox_reg.shape[1]
                or centerness_targets.shape[1]
                != centerness_logits.shape[1]
            ):
                raise ValueError(
                    f"{level_name} 预测数量与目标数量不匹配"
                )

            target_tensors = (
                cls_targets,
                bbox_targets,
                centerness_targets,
            )

            # --------------------------------------------------
            # 2.1 读取 Ignore Region 掩码
            # --------------------------------------------------

            if "ignore_mask" in target:
                ignore_mask = target["ignore_mask"]

                if not isinstance(ignore_mask, torch.Tensor):
                    raise TypeError(
                        f"{level_name}.ignore_mask 必须是 Tensor"
                    )

                # 兼容 [N]、[B, N] 和 [B, N, 1]
                if ignore_mask.ndim == 1:
                    ignore_mask = ignore_mask.unsqueeze(0)

                elif ignore_mask.ndim == 3:
                    if ignore_mask.shape[-1] != 1:
                        raise ValueError(
                            f"{level_name}.ignore_mask 最后一维必须为 1"
                        )
                    ignore_mask = ignore_mask.squeeze(-1)

                if ignore_mask.ndim != 2:
                    raise ValueError(
                        f"{level_name}.ignore_mask 必须是 [B, N] 或 [B, N, 1]"
                    )

                if ignore_mask.shape != cls_targets.shape[:2]:
                    raise ValueError(
                        f"{level_name}.ignore_mask 形状不匹配："
                        f"期望 {tuple(cls_targets.shape[:2])}，"
                        f"实际 {tuple(ignore_mask.shape)}"
                    )

                if ignore_mask.dtype != torch.bool:
                    raise TypeError(
                        f"{level_name}.ignore_mask 必须使用 torch.bool"
                    )

                if ignore_mask.device != cls_logits.device:
                    raise ValueError(
                        f"{level_name}.ignore_mask 与预测必须位于同一设备"
                    )

            else:
                # 兼容旧测试和旧版目标格式
                ignore_mask = torch.zeros(
                    cls_targets.shape[:2],
                    dtype=torch.bool,
                    device=cls_logits.device,
                )

            prediction_tensors = (
                cls_logits,
                bbox_reg,
                centerness_logits,
            )

            for pred_tensor, target_tensor in zip(
                prediction_tensors,
                target_tensors,
            ):
                if pred_tensor.device != target_tensor.device:
                    raise ValueError(
                        f"{level_name} 预测和目标必须位于同一设备"
                    )

            if not all(
                torch.isfinite(tensor).all()
                for tensor in (
                    cls_targets,
                    bbox_targets,
                    centerness_targets,
                )
            ):
                raise ValueError(
                    f"{level_name} 训练目标包含 NaN 或 Inf"
                )

            # --------------------------------------------------
            # 3. 分类损失
            # --------------------------------------------------

            cls_targets = cls_targets.to(
                dtype=cls_logits.dtype
            )

            if (
                (cls_targets < 0).any()
                or (cls_targets > 1).any()
            ):
                raise ValueError(
                    f"{level_name} 分类目标必须在 [0, 1] 范围内"
                )

            # --------------------------------------------------
            # 3. 分类损失：排除 Ignore Region
            # --------------------------------------------------

            positive_mask = cls_targets[..., 0] > 0.5

            # 正常 GT 正样本优先，不能同时属于 Ignore Region
            if (positive_mask & ignore_mask).any():
                raise ValueError(
                    f"{level_name} 存在同时属于正样本和 Ignore Region 的位置"
                )

            # [B, N] -> [B, N, 1]
            valid_cls_mask = ~ignore_mask

            # 支持多类别分类预测
            valid_cls_mask = valid_cls_mask.unsqueeze(-1).expand_as(
                cls_logits
            )

            if valid_cls_mask.any():
                cls_loss = self.sigmoid_focal_loss(
                    cls_logits[valid_cls_mask],
                    cls_targets[valid_cls_mask],
                )
            else:
                # 全部点都被忽略时，保留计算图，确保可以 backward()
                cls_loss = cls_logits.sum() * 0.0

            if cls_loss_sum is None:
                cls_loss_sum = cls_loss
            else:
                cls_loss_sum = cls_loss_sum + cls_loss

            # --------------------------------------------------
            # 4. 提取正样本
            # --------------------------------------------------

            positive_count = int(
                positive_mask.sum().item()
            )

            total_positive += positive_count

            if positive_count == 0:
                continue

            # --------------------------------------------------
            # 5. 回归损失
            # --------------------------------------------------

            pred_positive = bbox_reg[positive_mask]

            # 标签由图像像素单位转换为特征图单位
            target_positive = (
                bbox_targets[positive_mask].to(
                    dtype=bbox_reg.dtype
                ) / stride
            )

            center_positive = centerness_targets[
                positive_mask
            ].to(
                dtype=bbox_reg.dtype
            )[:, 0]

            if (
                (target_positive <= 0).any()
                or (center_positive < 0).any()
                or (center_positive > 1).any()
            ):
                raise ValueError(
                    f"{level_name} 正样本回归或中心度目标无效"
                )

            level_bbox_loss = self.compute_giou_loss(
                pred_positive,
                target_positive,
                center_positive,
            )

            # 先还原该层加权损失的分子
            level_weight_sum = center_positive.sum()

            level_bbox_numerator = (
                    level_bbox_loss * level_weight_sum
            )

            if bbox_loss_sum is None:
                bbox_loss_sum = level_bbox_numerator
                bbox_weight_sum = level_weight_sum
            else:
                bbox_loss_sum = (
                        bbox_loss_sum + level_bbox_numerator
                )
                bbox_weight_sum = (
                        bbox_weight_sum + level_weight_sum
                )

            # --------------------------------------------------
            # 6. 中心度损失
            # --------------------------------------------------

            center_logits_positive = centerness_logits[
                positive_mask
            ][:, 0]

            center_targets_positive = (
                center_positive.to(
                    dtype=center_logits_positive.dtype
                )
            )

            level_centerness_loss = (
                F.binary_cross_entropy_with_logits(
                    center_logits_positive,
                    center_targets_positive,
                    reduction="sum",
                )
            )

            if centerness_loss_sum is None:
                centerness_loss_sum = level_centerness_loss
            else:
                centerness_loss_sum = (
                    centerness_loss_sum
                    + level_centerness_loss
                )

        # ------------------------------------------------------
        # 7. 统一归一化
        # ------------------------------------------------------

        # 使用 P3 分类输出作为设备和数据类型参考
        reference = predictions["p3"]["cls_logits"]

        num_positive = max(total_positive, 1)

        if cls_loss_sum is None:
            cls_loss_sum = reference.sum() * 0.0

        cls_loss = cls_loss_sum / num_positive

        if bbox_loss_sum is None:
            bbox_loss = reference.sum() * 0.0
        else:
            bbox_loss = bbox_loss_sum / bbox_weight_sum.clamp(
                min=self.eps
            )

        if centerness_loss_sum is None:
            centerness_loss = reference.sum() * 0.0
        else:
            centerness_loss = (
                centerness_loss_sum / num_positive
            )

        total_loss = (
            self.cls_weight * cls_loss
            +
            self.bbox_weight * bbox_loss
            +
            self.centerness_weight * centerness_loss
        )

        return {
            "cls_loss": cls_loss,
            "bbox_loss": bbox_loss,
            "centerness_loss": centerness_loss,
            "total_loss": total_loss,
            "num_positive": total_positive,
        }
