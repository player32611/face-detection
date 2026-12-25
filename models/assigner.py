# 人脸检测标签分配器


from typing import Sequence

import torch
import torch.nn as nn


class TargetAssigner(nn.Module):
    """
    FCOS 风格的 Anchor-Free 标签分配器。

    输入：
        points:
            多尺度网格中心点，坐标格式为 (x, y)。

        gt_boxes:
            当前图像的真实人脸框，格式为 [M, 4]，
            每行为 (x1, y1, x2, y2)。

    输出：
        每个特征层对应的：
            cls_targets
            bbox_targets
            centerness_targets
            matched_gt_indices

    坐标单位：
        输入图像像素。
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        regression_ranges: Sequence[tuple] = (
            (-1, 64),
            (64, 128),
            (128, float("inf")),
        ),
        level_names: Sequence[str] = ("p3", "p4", "p5"),
    ):
        super().__init__()

        if len(strides) == 0:
            raise ValueError("strides 不能为空")

        if len(strides) != len(regression_ranges):
            raise ValueError(
                "strides 和 regression_ranges 数量必须一致"
            )

        if len(strides) != len(level_names):
            raise ValueError(
                "strides 和 level_names 数量必须一致"
            )

        if any(
            not isinstance(s, int) or s <= 0
            for s in strides
        ):
            raise ValueError("所有 stride 必须是正整数")

        for lower, upper in regression_ranges:
            if lower < -1 or upper <= lower:
                raise ValueError(
                    f"非法回归范围：({lower}, {upper})"
                )

        self.strides = tuple(strides)
        self.regression_ranges = tuple(regression_ranges)
        self.level_names = tuple(level_names)

    @staticmethod
    def compute_centerness(
        ltrb: torch.Tensor,
    ) -> torch.Tensor:
        """
        根据 LTRB 距离计算中心度。

        centerness =
            sqrt(
                min(l, r) / max(l, r)
                *
                min(t, b) / max(t, b)
            )

        Args:
            ltrb: [N, 4]

        Returns:
            [N, 1]
        """

        left, top, right, bottom = ltrb.unbind(dim=1)

        lr_min = torch.minimum(left, right)
        lr_max = torch.maximum(left, right)

        tb_min = torch.minimum(top, bottom)
        tb_max = torch.maximum(top, bottom)

        eps = 1e-6

        centerness = torch.sqrt(
            (lr_min / (lr_max + eps))
            *
            (tb_min / (tb_max + eps))
        )

        return centerness.unsqueeze(1)

    def assign_single_level(
            self,
            points: torch.Tensor,
            gt_boxes: torch.Tensor,
            regression_range: tuple,
            ignore_boxes: torch.Tensor = None,
    ) -> dict:
        """
        为单个特征层分配训练目标。

        points: [N, 2]
        gt_boxes: [M, 4]，正常人脸框
        ignore_boxes: [K, 4]，需要忽略的人脸框
        """

        num_points = points.shape[0]
        num_gt = gt_boxes.shape[0]

        device = points.device

        cls_targets = torch.zeros(
            (num_points, 1),
            dtype=torch.float32,
            device=device,
        )

        bbox_targets = torch.zeros(
            (num_points, 4),
            dtype=torch.float32,
            device=device,
        )

        centerness_targets = torch.zeros(
            (num_points, 1),
            dtype=torch.float32,
            device=device,
        )

        matched_gt_indices = torch.full(
            (num_points,),
            -1,
            dtype=torch.long,
            device=device,
        )

        ignore_mask = torch.zeros(
            (num_points,),
            dtype=torch.bool,
            device=device,
        )

        # 1. 首先标记落入 Ignore Region 的点
        if ignore_boxes is not None and ignore_boxes.numel() > 0:
            x = points[:, 0:1]
            y = points[:, 1:2]

            x1 = ignore_boxes[:, 0].unsqueeze(0)
            y1 = ignore_boxes[:, 1].unsqueeze(0)
            x2 = ignore_boxes[:, 2].unsqueeze(0)
            y2 = ignore_boxes[:, 3].unsqueeze(0)

            inside_ignore = (
                    (x >= x1)
                    & (x <= x2)
                    & (y >= y1)
                    & (y <= y2)
            )

            ignore_mask = inside_ignore.any(dim=1)

        # 2. 没有正常 GT 时，仍然保留 Ignore Region
        if num_gt == 0 or num_points == 0:
            return {
                "cls_targets": cls_targets,
                "bbox_targets": bbox_targets,
                "centerness_targets": centerness_targets,
                "matched_gt_indices": matched_gt_indices,
                "ignore_mask": ignore_mask,
            }

        # 3. 计算每个点到所有正常 GT 四条边的距离
        x = points[:, 0:1]
        y = points[:, 1:2]

        x1 = gt_boxes[:, 0].unsqueeze(0)
        y1 = gt_boxes[:, 1].unsqueeze(0)
        x2 = gt_boxes[:, 2].unsqueeze(0)
        y2 = gt_boxes[:, 3].unsqueeze(0)

        left = x - x1
        top = y - y1
        right = x2 - x
        bottom = y2 - y

        ltrb = torch.stack(
            (left, top, right, bottom),
            dim=-1,
        )

        # 4. 判断点是否位于正常 GT 内部
        inside_gt = ltrb.min(dim=-1).values > 0

        # 5. 判断回归距离是否属于当前层级
        max_distance = ltrb.max(dim=-1).values

        lower, upper = regression_range

        in_range = (
                (max_distance > lower)
                & (max_distance <= upper)
        )

        valid_candidates = inside_gt & in_range

        # 6. 多个 GT 重叠时，选择面积最小的框
        areas = (
                (gt_boxes[:, 2] - gt_boxes[:, 0])
                * (gt_boxes[:, 3] - gt_boxes[:, 1])
        )

        areas = areas.unsqueeze(0).expand(
            num_points,
            num_gt,
        ).clone()

        areas[~valid_candidates] = float("inf")

        min_areas, min_indices = areas.min(dim=1)

        positive_mask = torch.isfinite(min_areas)

        # 7. 正常 GT 优先级高于 Ignore Region
        # 正样本位置必须取消 ignore 标记
        ignore_mask[positive_mask] = False

        if not positive_mask.any():
            return {
                "cls_targets": cls_targets,
                "bbox_targets": bbox_targets,
                "centerness_targets": centerness_targets,
                "matched_gt_indices": matched_gt_indices,
                "ignore_mask": ignore_mask,
            }

        # 8. 分类目标
        matched_indices = min_indices[positive_mask]

        cls_targets[positive_mask] = 1.0

        matched_gt_indices[positive_mask] = matched_indices

        # 9. LTRB 回归目标
        positive_ltrb = ltrb[
            positive_mask,
            matched_indices,
        ]

        bbox_targets[positive_mask] = positive_ltrb

        # 10. Centerness 目标
        centerness_targets[positive_mask] = (
            self.compute_centerness(positive_ltrb)
        )

        return {
            "cls_targets": cls_targets,
            "bbox_targets": bbox_targets,
            "centerness_targets": centerness_targets,
            "matched_gt_indices": matched_gt_indices,
            "ignore_mask": ignore_mask,
        }

    def forward(
        self,
        points: dict[str, torch.Tensor],
        gt_boxes: torch.Tensor,
        ignore_boxes: torch.Tensor = None,
    ) -> dict:
        """
        对所有特征层执行标签分配。

        Args:
            points:
                PointGenerator 生成的字典：
                {
                    "p3": [N3, 2],
                    "p4": [N4, 2],
                    "p5": [N5, 2],
                }

            gt_boxes:
                当前图像的人脸标注框 [M, 4]。

        Returns:
            {
                "p3": {...},
                "p4": {...},
                "p5": {...},
            }
        """

        if not isinstance(points, dict):
            raise TypeError("points 必须是字典")

        if not isinstance(gt_boxes, torch.Tensor):
            raise TypeError("gt_boxes 必须是 torch.Tensor")

        if gt_boxes.ndim != 2 or gt_boxes.shape[1] != 4:
            raise ValueError("gt_boxes 必须是 [M, 4]")

        if not torch.is_floating_point(gt_boxes):
            raise TypeError("gt_boxes 必须使用浮点类型")

        if not torch.isfinite(gt_boxes).all():
            raise ValueError("gt_boxes 包含 NaN 或 Inf")

        if gt_boxes.numel() > 0:
            valid_boxes = (
                (gt_boxes[:, 2] > gt_boxes[:, 0])
                & (gt_boxes[:, 3] > gt_boxes[:, 1])
            )

            if not valid_boxes.all():
                raise ValueError(
                    "gt_boxes 存在宽度或高度不大于 0 的无效框"
                )

        if ignore_boxes is None:
            ignore_boxes = torch.empty(
                (0, 4),
                dtype=gt_boxes.dtype,
                device=gt_boxes.device,
            )

        if not isinstance(ignore_boxes, torch.Tensor):
            raise TypeError("ignore_boxes 必须是 torch.Tensor")

        if ignore_boxes.ndim != 2 or ignore_boxes.shape[1] != 4:
            raise ValueError("ignore_boxes 必须是 [K, 4]")

        if not torch.is_floating_point(ignore_boxes):
            raise TypeError("ignore_boxes 必须使用浮点类型")

        if not torch.isfinite(ignore_boxes).all():
            raise ValueError("ignore_boxes 包含 NaN 或 Inf")

        if ignore_boxes.device != gt_boxes.device:
            raise ValueError("ignore_boxes 和 gt_boxes 必须位于同一设备")

        if ignore_boxes.numel() > 0:
            valid_ignore_boxes = (
                    (ignore_boxes[:, 2] > ignore_boxes[:, 0])
                    & (ignore_boxes[:, 3] > ignore_boxes[:, 1])
            )

            if not valid_ignore_boxes.all():
                raise ValueError("ignore_boxes 存在无效边界框")

        expected_names = set(self.level_names)

        if set(points.keys()) != expected_names:
            raise ValueError(
                f"points 的键必须为 {self.level_names}，"
                f"当前为 {tuple(points.keys())}"
            )

        results = {}

        for level_name, regression_range in zip(
            self.level_names,
            self.regression_ranges,
        ):
            level_points = points[level_name]

            if not isinstance(level_points, torch.Tensor):
                raise TypeError(
                    f"{level_name} points 必须是 Tensor"
                )

            if (
                level_points.ndim != 2
                or level_points.shape[1] != 2
            ):
                raise ValueError(
                    f"{level_name} points 必须是 [N, 2]"
                )

            if not torch.is_floating_point(level_points):
                raise TypeError(
                    f"{level_name} points 必须使用浮点类型"
                )

            if not torch.isfinite(level_points).all():
                raise ValueError(
                    f"{level_name} points 包含 NaN 或 Inf"
                )

            if level_points.device != gt_boxes.device:
                raise ValueError(
                    "points 和 gt_boxes 必须位于同一个设备"
                )

            results[level_name] = self.assign_single_level(
                points=level_points,
                gt_boxes=gt_boxes,
                regression_range=regression_range,
                ignore_boxes=ignore_boxes,
            )

        return results
