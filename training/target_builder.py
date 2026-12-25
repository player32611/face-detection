
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from models.points import PointGenerator
from models.assigner import TargetAssigner


class TrainingTargetBuilder:
    """
    将一个 batch 的 GT 人脸框转换为 FCOS 训练目标。

    gt_attributes 中第 4 列（索引 3）表示 invalid：
        0：正常人脸，参与正样本分配。
        1：无效人脸，作为 Ignore Region。

    不传 gt_attributes 时，兼容旧接口，默认所有框有效。
    """

    def __init__(
        self,
        point_generator: PointGenerator,
        target_assigner: TargetAssigner,
        level_names: Sequence[str] = ("p3", "p4", "p5"),
    ):
        self.point_generator = point_generator
        self.target_assigner = target_assigner
        self.level_names = tuple(level_names)

    def __call__(
        self,
        predictions: Dict[str, Dict[str, Tensor]],
        gt_boxes: List[Tensor],
        gt_attributes: Optional[List[Tensor]] = None,
    ) -> Dict[str, Dict[str, Tensor]]:

        if not gt_boxes:
            raise ValueError("gt_boxes 不能为空")

        if gt_attributes is not None and len(gt_attributes) != len(gt_boxes):
            raise ValueError(
                "gt_attributes 数量必须与 gt_boxes 数量一致"
            )

        for level in self.level_names:
            if level not in predictions:
                raise KeyError(f"模型预测结果缺少特征层：{level}")

            if "cls_logits" not in predictions[level]:
                raise KeyError(f"{level} 缺少 cls_logits")

        feature_maps = [
            predictions[level]["cls_logits"]
            for level in self.level_names
        ]

        batch_size = feature_maps[0].shape[0]
        device = feature_maps[0].device

        if len(gt_boxes) != batch_size:
            raise ValueError(
                f"预测 batch size={batch_size}，"
                f"但 GT 数量={len(gt_boxes)}"
            )

        for feature in feature_maps:
            if feature.shape[0] != batch_size:
                raise ValueError("各特征层的 batch size 不一致")

        points = self.point_generator(feature_maps)

        target_keys = (
            "cls_targets",
            "bbox_targets",
            "centerness_targets",
            "matched_gt_indices",
            "ignore_mask",
        )

        batch_targets = {
            level: {
                key: []
                for key in target_keys
            }
            for level in self.level_names
        }

        for image_index in range(batch_size):
            boxes = gt_boxes[image_index].to(
                device=device,
                dtype=torch.float32,
            )

            if boxes.ndim != 2 or boxes.shape[-1] != 4:
                raise ValueError(
                    f"第 {image_index} 张图片的 boxes "
                    f"形状应为 [N, 4]，实际为 {boxes.shape}"
                )

            if not torch.isfinite(boxes).all():
                raise ValueError(
                    f"第 {image_index} 张图片的 boxes 包含 NaN 或 Inf"
                )

            if boxes.numel() > 0:
                valid_dimensions = (
                    (boxes[:, 2] > boxes[:, 0])
                    & (boxes[:, 3] > boxes[:, 1])
                )
                if not valid_dimensions.all():
                    raise ValueError(
                        f"第 {image_index} 张图片存在无效 bbox"
                    )

            # 兼容旧调用：未提供属性时，所有框均视为有效。
            if gt_attributes is None:
                attributes = torch.zeros(
                    (boxes.shape[0], 6),
                    dtype=torch.long,
                    device=device,
                )
            else:
                attributes = gt_attributes[image_index]

                if not isinstance(attributes, torch.Tensor):
                    raise TypeError(
                        f"第 {image_index} 张图片的 attributes 必须是 Tensor"
                    )

                if attributes.ndim != 2 or attributes.shape != (
                    boxes.shape[0], 6
                ):
                    raise ValueError(
                        f"第 {image_index} 张图片的 attributes "
                        f"形状应为 [{boxes.shape[0]}, 6]，"
                        f"实际为 {tuple(attributes.shape)}"
                    )

                if attributes.dtype not in (
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                    torch.uint8,
                ):
                    raise TypeError("attributes 必须使用整数类型")

                attributes = attributes.to(device=device)

            invalid_flags = attributes[:, 3]

            if not torch.all(
                (invalid_flags == 0) | (invalid_flags == 1)
            ):
                raise ValueError(
                    f"第 {image_index} 张图片的 invalid 属性必须为 0 或 1"
                )

            valid_mask = invalid_flags == 0
            ignore_mask = invalid_flags == 1

            valid_boxes = boxes[valid_mask]
            ignore_boxes = boxes[ignore_mask]

            single_targets = self.target_assigner(
                points=points,
                gt_boxes=valid_boxes,
                ignore_boxes=ignore_boxes,
            )

            for level in self.level_names:
                level_targets = single_targets[level]

                for key in target_keys:
                    if key not in level_targets:
                        raise KeyError(
                            f"{level} 的分配结果缺少 {key}"
                        )

                    batch_targets[level][key].append(
                        level_targets[key]
                    )

        for level in self.level_names:
            for key, values in batch_targets[level].items():
                batch_targets[level][key] = torch.stack(
                    values,
                    dim=0,
                )

        return batch_targets
