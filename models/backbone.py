# 特征提取主干

import torch
import torch.nn as nn

from .blocks import ConvBNAct, ResidualBlock


class FaceBackbone(nn.Module):
    """
    自定义 CNN Backbone。

    输入：
        [B, 3, H, W]

    输出：
        C3: [B, 128, H/8,  W/8]
        C4: [B, 256, H/16, W/16]
        C5: [B, 256, H/32, W/32]

    适用于后续 FPN 多尺度特征融合。
    """

    def __init__(
        self,
        channels=(32, 64, 128, 256),
        blocks_per_stage=1,
    ):
        super().__init__()

        c1, c2, c3, c4 = channels

        # -------------------------
        # Stem: 初始特征提取
        # 输入: [B, 3, H, W]
        # 输出: [B, c1, H/2, W/2]
        # -------------------------
        self.stem = nn.Sequential(
            ConvBNAct(
                3, c1,
                kernel_size=3,
                stride=2,
            ),
            ConvBNAct(
                c1, c1,
                kernel_size=3,
                stride=1,
            ),
        )

        # -------------------------
        # Stage 2: stride = 4
        # -------------------------
        self.stage2 = nn.Sequential(
            ConvBNAct(
                c1, c2,
                kernel_size=3,
                stride=2,
            ),
            *[
                ResidualBlock(c2)
                for _ in range(blocks_per_stage)
            ],
        )

        # -------------------------
        # Stage 3: stride = 8
        # 输出 C3
        # -------------------------
        self.stage3 = nn.Sequential(
            ConvBNAct(
                c2, c3,
                kernel_size=3,
                stride=2,
            ),
            *[
                ResidualBlock(c3)
                for _ in range(blocks_per_stage)
            ],
        )

        # -------------------------
        # Stage 4: stride = 16
        # 输出 C4
        # -------------------------
        self.stage4 = nn.Sequential(
            ConvBNAct(
                c3, c4,
                kernel_size=3,
                stride=2,
            ),
            *[
                ResidualBlock(c4)
                for _ in range(blocks_per_stage)
            ],
        )

        # -------------------------
        # Stage 5: stride = 32
        # 输出 C5
        # -------------------------
        self.stage5 = nn.Sequential(
            ConvBNAct(
                c4, c4,
                kernel_size=3,
                stride=2,
            ),
            *[
                ResidualBlock(c4)
                for _ in range(blocks_per_stage)
            ],
        )

        # 提供给 FPN 使用的通道数
        self.out_channels = (c3, c4, c4)

    def forward(self, x: torch.Tensor):
        """
        前向传播，返回三个尺度的特征图。

        Returns:
            tuple:
                c3: stride 8
                c4: stride 16
                c5: stride 32
        """

        # 初始特征提取
        x = self.stem(x)

        # stride 4
        x = self.stage2(x)

        # stride 8
        c3 = self.stage3(x)

        # stride 16
        c4 = self.stage4(c3)

        # stride 32
        c5 = self.stage5(c4)

        return c3, c4, c5
