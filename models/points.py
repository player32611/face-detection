# 网格中心点

from typing import Sequence

import torch
import torch.nn as nn


class PointGenerator(nn.Module):
    """
    FCOS 风格的 Anchor-Free 网格中心点生成器。

    根据多尺度特征图的尺寸和对应 stride，
    生成映射到输入图像坐标系中的网格中心点。

    默认配置：
        P3: stride = 8
        P4: stride = 16
        P5: stride = 32

    每个点的坐标格式为 (x, y)，单位为输入图像像素。
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        offset: float = 0.5,
    ):
        super().__init__()

        if not strides:
            raise ValueError("strides 不能为空")

        if any(
            not isinstance(stride, int) or stride <= 0
            for stride in strides
        ):
            raise ValueError("所有 stride 必须是正整数")

        if not 0.0 <= offset <= 1.0:
            raise ValueError("offset 必须在 [0, 1] 范围内")

        self.strides = tuple(strides)
        self.offset = float(offset)

        self.level_names = tuple(
            f"p{i + 3}" for i in range(len(self.strides))
        )

    def forward(
        self,
        features: Sequence[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        根据特征图生成网格中心点。

        Args:
            features:
                多尺度特征图序列。
                例如：
                    (
                        p3,  # [B, C, 40, 40]
                        p4,  # [B, C, 20, 20]
                        p5,  # [B, C, 10, 10]
                    )

        Returns:
            dict:
                {
                    "p3": Tensor[N3, 2],
                    "p4": Tensor[N4, 2],
                    "p5": Tensor[N5, 2],
                }

                每个点的坐标为 (x, y)，
                使用输入图像像素坐标系。

                坐标张量使用 float32。
        """

        if not isinstance(features, (tuple, list)):
            raise TypeError("features 必须是 tuple 或 list")

        if len(features) != len(self.strides):
            raise ValueError(
                f"特征图数量与 stride 数量不一致："
                f"features={len(features)}, "
                f"strides={len(self.strides)}"
            )

        points = {}

        for level_name, feature, stride in zip(
            self.level_names,
            features,
            self.strides,
        ):
            if not isinstance(feature, torch.Tensor):
                raise TypeError(
                    f"{level_name} 必须是 torch.Tensor"
                )

            if feature.ndim != 4:
                raise ValueError(
                    f"{level_name} 必须是四维特征图 "
                    f"[B, C, H, W]，"
                    f"当前形状为 {tuple(feature.shape)}"
                )

            height, width = feature.shape[-2:]

            if height <= 0 or width <= 0:
                raise ValueError(
                    f"{level_name} 的特征图尺寸必须大于 0"
                )

            device = feature.device

            # 生成特征图行、列索引
            y_range = torch.arange(
                height,
                device=device,
                dtype=torch.float32,
            )

            x_range = torch.arange(
                width,
                device=device,
                dtype=torch.float32,
            )

            # 映射到输入图像坐标系
            y_centers = (y_range + self.offset) * stride
            x_centers = (x_range + self.offset) * stride

            # 生成二维网格
            grid_y, grid_x = torch.meshgrid(
                y_centers,
                x_centers,
                indexing="ij",
            )

            # [H, W, 2] -> [H*W, 2]
            level_points = torch.stack(
                (grid_x, grid_y),
                dim=-1,
            ).reshape(-1, 2)

            points[level_name] = level_points

        return points
