# 特征金字塔网络

import torch.nn as nn
import torch.nn.functional as F


class FeaturePyramidNetwork(nn.Module):
    """
    特征金字塔网络（FPN）。

    输入：
        C3: [B, C3, H/8,  W/8]
        C4: [B, C4, H/16, W/16]
        C5: [B, C5, H/32, W/32]

    输出：
        P3: [B, out_channels, H/8,  W/8]
        P4: [B, out_channels, H/16, W/16]
        P5: [B, out_channels, H/32, W/32]

    使用自顶向下路径和横向连接融合多尺度特征。
    """

    def __init__(
        self,
        in_channels=(128, 256, 256),
        out_channels=128,
    ):
        super().__init__()

        c3_channels, c4_channels, c5_channels = in_channels

        self.out_channels = out_channels

        # 横向连接：统一三个特征层的通道数
        self.lateral_conv3 = nn.Conv2d(
            c3_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

        self.lateral_conv4 = nn.Conv2d(
            c4_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

        self.lateral_conv5 = nn.Conv2d(
            c5_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

        # 平滑卷积：减少上采样和融合产生的混叠
        self.smooth_conv3 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.smooth_conv4 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.smooth_conv5 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

    def forward(self, features):
        """
        Args:
            features: (C3, C4, C5)

        Returns:
            (P3, P4, P5)
        """

        c3, c4, c5 = features

        # 1. 横向连接
        l3 = self.lateral_conv3(c3)
        l4 = self.lateral_conv4(c4)
        l5 = self.lateral_conv5(c5)

        # 2. 自顶向下融合
        m5 = l5

        m4 = l4 + F.interpolate(
            m5,
            size=l4.shape[-2:],
            mode="nearest",
        )

        m3 = l3 + F.interpolate(
            m4,
            size=l3.shape[-2:],
            mode="nearest",
        )

        # 3. 平滑卷积
        p3 = self.smooth_conv3(m3)
        p4 = self.smooth_conv4(m4)
        p5 = self.smooth_conv5(m5)

        return p3, p4, p5
