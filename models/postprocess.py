# 检测结果后处理模块

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn


class DetectionPostProcessor(nn.Module):
    """
    FCOS 风格的人脸检测后处理模块。

    主要功能：
        1. 将 LTRB 回归结果解码为 XYXY 边界框。
        2. 融合分类概率和中心度概率。
        3. 根据置信度阈值筛选候选框。
        4. 使用 Top-K 限制候选框数量。
        5. 使用 NMS 去除重复检测框。
        6. 将检测框裁剪到原始图像范围。

    输入 predictions:
        {
            "p3": {
                "cls_logits": [B, num_classes, H, W],
                "bbox_reg": [B, 4, H, W],
                "centerness_logits": [B, 1, H, W],
            },
            ...
        }

    输入 image_sizes:
        [(height, width), ...]

    输出:
        [
            {
                "boxes": [N, 4],  # XYXY
                "scores": [N],
                "labels": [N],
            },
            ...
        ]

    注意：
        bbox_reg 使用特征图网格单位。
        解码时会乘以对应 stride。
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        level_names: Sequence[str] = ("p3", "p4", "p5"),
        score_threshold: float = 0.05,
        nms_threshold: float = 0.5,
        pre_nms_topk: int = 1000,
        max_detections: int = 100,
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

        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold 必须在 [0, 1] 范围内")

        if not 0.0 <= nms_threshold <= 1.0:
            raise ValueError("nms_threshold 必须在 [0, 1] 范围内")

        if pre_nms_topk <= 0:
            raise ValueError("pre_nms_topk 必须大于 0")

        if max_detections <= 0:
            raise ValueError("max_detections 必须大于 0")

        self.strides = tuple(strides)
        self.level_names = tuple(level_names)

        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.pre_nms_topk = pre_nms_topk
        self.max_detections = max_detections

    @staticmethod
    def flatten_prediction(
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        """
        将 [B, C, H, W] 转换为 [B, H*W, C]。
        """
        if prediction.ndim != 4:
            raise ValueError(
                f"预测张量必须是四维，当前形状为 {tuple(prediction.shape)}"
            )

        return prediction.permute(
            0, 2, 3, 1
        ).reshape(
            prediction.shape[0],
            -1,
            prediction.shape[1],
        )

    @staticmethod
    def generate_points(
        height: int,
        width: int,
        stride: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: float = 0.5,
    ) -> torch.Tensor:
        """
        生成特征图对应的图像像素坐标。

        返回:
            [H*W, 2]，每行是 (x, y)。
        """
        x = (
            torch.arange(width, device=device, dtype=dtype)
            + offset
        ) * stride

        y = (
            torch.arange(height, device=device, dtype=dtype)
            + offset
        ) * stride

        yy, xx = torch.meshgrid(
            y,
            x,
            indexing="ij",
        )

        return torch.stack(
            (xx.reshape(-1), yy.reshape(-1)),
            dim=-1,
        )

    @staticmethod
    def decode_boxes(
        points: torch.Tensor,
        distances: torch.Tensor,
    ) -> torch.Tensor:
        """
        根据中心点和 LTRB 距离解码 XYXY 边界框。

        points: [N, 2]，像素单位。
        distances: [N, 4]，像素单位。

        返回: [N, 4]，XYXY。
        """
        if points.ndim != 2 or points.shape[-1] != 2:
            raise ValueError("points 必须是 [N, 2]")

        if distances.ndim != 2 or distances.shape[-1] != 4:
            raise ValueError("distances 必须是 [N, 4]")

        if points.shape[0] != distances.shape[0]:
            raise ValueError("points 和 distances 的数量不匹配")

        left = points[:, 0] - distances[:, 0]
        top = points[:, 1] - distances[:, 1]
        right = points[:, 0] + distances[:, 2]
        bottom = points[:, 1] + distances[:, 3]

        return torch.stack(
            (left, top, right, bottom),
            dim=-1,
        )

    @staticmethod
    def clip_boxes(
        boxes: torch.Tensor,
        image_height: int,
        image_width: int,
    ) -> torch.Tensor:
        """
        将边界框裁剪到图像范围内。
        """
        boxes = boxes.clone()

        boxes[:, 0::2] = boxes[:, 0::2].clamp(
            min=0,
            max=image_width,
        )

        boxes[:, 1::2] = boxes[:, 1::2].clamp(
            min=0,
            max=image_height,
        )

        return boxes

    @staticmethod
    def box_iou(
        boxes1: torch.Tensor,
        boxes2: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算两组 XYXY 边界框的 IoU。

        返回:
            [N, M]
        """
        area1 = (
            (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0)
            *
            (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
        )

        area2 = (
            (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0)
            *
            (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
        )

        left_top = torch.maximum(
            boxes1[:, None, :2],
            boxes2[None, :, :2],
        )

        right_bottom = torch.minimum(
            boxes1[:, None, 2:],
            boxes2[None, :, 2:],
        )

        intersection_wh = (
            right_bottom - left_top
        ).clamp(min=0)

        intersection = (
            intersection_wh[..., 0]
            *
            intersection_wh[..., 1]
        )

        union = (
            area1[:, None]
            + area2[None, :]
            - intersection
        )

        return intersection / union.clamp(min=1e-6)

    def nms(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        按类别执行 NMS。

        返回保留框在输入张量中的索引。
        """
        keep = []

        for label in labels.unique():
            class_indices = torch.where(labels == label)[0]

            class_scores = scores[class_indices]
            order = class_scores.argsort(descending=True)

            while order.numel() > 0:
                current = order[0]
                keep.append(class_indices[current])

                if order.numel() == 1:
                    break

                remaining = order[1:]

                ious = self.box_iou(
                    boxes[class_indices[current]].unsqueeze(0),
                    boxes[class_indices[remaining]],
                )[0]

                order = remaining[
                    ious <= self.nms_threshold
                ]

        if len(keep) == 0:
            return torch.empty(
                (0,),
                dtype=torch.long,
                device=boxes.device,
            )

        keep = torch.stack(keep)

        # 所有类别 NMS 完成后，按置信度重新排序
        keep = keep[
            scores[keep].argsort(descending=True)
        ]

        return keep[:self.max_detections]

    def forward(
        self,
        predictions: Dict[str, dict],
        image_sizes: Sequence[Tuple[int, int]],
    ) -> list:
        """
        执行完整后处理。

        Args:
            predictions:
                DetectionHead 输出的多尺度预测。

            image_sizes:
                每张图像的 (height, width)。

        Returns:
            每张图像的 boxes、scores、labels。
        """
        if not isinstance(predictions, dict):
            raise TypeError("predictions 必须是字典")

        if not isinstance(image_sizes, (list, tuple)):
            raise TypeError("image_sizes 必须是 list 或 tuple")

        expected_names = set(self.level_names)

        if set(predictions.keys()) != expected_names:
            raise ValueError(
                f"predictions 必须包含 {self.level_names}"
            )

        if len(image_sizes) == 0:
            raise ValueError("image_sizes 不能为空")

        batch_size = None
        level_data = []

        for level_name, stride in zip(
            self.level_names,
            self.strides,
        ):
            prediction = predictions[level_name]

            required_keys = {
                "cls_logits",
                "bbox_reg",
                "centerness_logits",
            }

            if not required_keys.issubset(prediction.keys()):
                raise ValueError(
                    f"{level_name} 缺少必要的预测字段"
                )

            cls_logits = prediction["cls_logits"]
            bbox_reg = prediction["bbox_reg"]
            centerness_logits = prediction["centerness_logits"]

            cls_flat = self.flatten_prediction(cls_logits)
            bbox_flat = self.flatten_prediction(bbox_reg)
            center_flat = self.flatten_prediction(
                centerness_logits
            )

            current_batch_size = cls_flat.shape[0]

            if batch_size is None:
                batch_size = current_batch_size
            elif batch_size != current_batch_size:
                raise ValueError("不同特征层的 batch size 不一致")

            if cls_flat.shape[1] != bbox_flat.shape[1]:
                raise ValueError(f"{level_name} 分类和回归预测数量不一致")

            if cls_flat.shape[1] != center_flat.shape[1]:
                raise ValueError(f"{level_name} 分类和中心度预测数量不一致")

            if bbox_flat.shape[-1] != 4:
                raise ValueError(f"{level_name} bbox_reg 必须有 4 个通道")

            if center_flat.shape[-1] != 1:
                raise ValueError(
                    f"{level_name} centerness_logits 必须有 1 个通道"
                )

            if not (
                cls_flat.device == bbox_flat.device
                == center_flat.device
            ):
                raise ValueError(f"{level_name} 的预测必须位于同一设备")

            height, width = cls_logits.shape[-2:]

            points = self.generate_points(
                height=height,
                width=width,
                stride=stride,
                device=cls_flat.device,
                dtype=bbox_flat.dtype,
            )

            level_data.append(
                {
                    "cls_logits": cls_flat,
                    "bbox_reg": bbox_flat,
                    "centerness_logits": center_flat,
                    "points": points,
                    "stride": stride,
                }
            )

        if batch_size != len(image_sizes):
            raise ValueError(
                f"batch size 为 {batch_size}，"
                f"但 image_sizes 数量为 {len(image_sizes)}"
            )

        for image_size in image_sizes:
            if (
                not isinstance(image_size, (tuple, list))
                or len(image_size) != 2
            ):
                raise ValueError(
                    "每个 image_size 必须是 (height, width)"
                )

            image_height, image_width = image_size

            if (
                not isinstance(image_height, int)
                or not isinstance(image_width, int)
                or image_height <= 0
                or image_width <= 0
            ):
                raise ValueError("图像高度和宽度必须是正整数")

        results = []

        for batch_index in range(batch_size):
            all_boxes = []
            all_scores = []
            all_labels = []

            for level in level_data:
                cls_logits = level["cls_logits"][batch_index]
                bbox_reg = level["bbox_reg"][batch_index]
                center_logits = level["centerness_logits"][batch_index]
                points = level["points"]
                stride = level["stride"]

                # 分类概率和中心度概率
                cls_scores = cls_logits.sigmoid()
                center_scores = center_logits.sigmoid()

                # FCOS 常用的置信度融合方式
                scores = torch.sqrt(
                    cls_scores * center_scores
                )

                num_classes = scores.shape[-1]

                # 回归距离从特征图单位转换为像素单位
                distances = bbox_reg * stride

                # 解码预测框
                boxes = self.decode_boxes(
                    points,
                    distances,
                )

                # 多类别展开：每个位置可对应多个类别候选框
                candidate_mask = scores > self.score_threshold

                candidate_indices = torch.where(
                    candidate_mask
                )

                point_indices = candidate_indices[0]
                class_indices = candidate_indices[1]

                if point_indices.numel() == 0:
                    continue

                candidate_scores = scores[
                    point_indices,
                    class_indices,
                ]

                candidate_boxes = boxes[point_indices]

                # 限制单层候选框数量
                if candidate_scores.numel() > self.pre_nms_topk:
                    topk_scores, topk_indices = torch.topk(
                        candidate_scores,
                        self.pre_nms_topk,
                    )

                    candidate_scores = topk_scores
                    candidate_boxes = candidate_boxes[topk_indices]
                    class_indices = class_indices[topk_indices]

                image_height, image_width = image_sizes[batch_index]

                candidate_boxes = self.clip_boxes(
                    candidate_boxes,
                    image_height,
                    image_width,
                )

                # 去除裁剪后无效的框
                valid_mask = (
                    (candidate_boxes[:, 2] > candidate_boxes[:, 0])
                    &
                    (candidate_boxes[:, 3] > candidate_boxes[:, 1])
                )

                candidate_boxes = candidate_boxes[valid_mask]
                candidate_scores = candidate_scores[valid_mask]
                class_indices = class_indices[valid_mask]

                if candidate_scores.numel() == 0:
                    continue

                all_boxes.append(candidate_boxes)
                all_scores.append(candidate_scores)
                all_labels.append(class_indices)

            if len(all_boxes) == 0:
                device = level_data[0]["cls_logits"].device
                dtype = level_data[0]["bbox_reg"].dtype

                results.append(
                    {
                        "boxes": torch.empty(
                            (0, 4),
                            device=device,
                            dtype=dtype,
                        ),
                        "scores": torch.empty(
                            (0,),
                            device=device,
                            dtype=dtype,
                        ),
                        "labels": torch.empty(
                            (0,),
                            device=device,
                            dtype=torch.long,
                        ),
                    }
                )

                continue

            boxes = torch.cat(all_boxes, dim=0)
            scores = torch.cat(all_scores, dim=0)
            labels = torch.cat(all_labels, dim=0)

            # 跨特征层统一 Top-K
            if scores.numel() > self.pre_nms_topk:
                topk_scores, topk_indices = torch.topk(
                    scores,
                    self.pre_nms_topk,
                )

                boxes = boxes[topk_indices]
                scores = topk_scores
                labels = labels[topk_indices]

            # 按类别执行 NMS
            keep = self.nms(
                boxes,
                scores,
                labels,
            )

            results.append(
                {
                    "boxes": boxes[keep],
                    "scores": scores[keep],
                    "labels": labels[keep],
                }
            )

        return results