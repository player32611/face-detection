# 基础模块文件
# 实现卷积模块与残差模块

import torch
import torch.nn as nn

class ConvBNAct(nn.Module):
    """
    基础卷积模块。

    结构：
        Conv2d -> BatchNorm2d -> SiLU

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 卷积步长
        padding: 填充大小，默认自动计算
        groups: 分组卷积数量
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = None,
        groups: int = 1,
    ):
        super().__init__()

        if padding is None:
            padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(out_channels)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class ResidualBlock(nn.Module):
    """
    残差模块。

    结构：
        输入 x
          |
        ConvBNAct
          |
        Conv2d + BatchNorm2d
          |
        与原始输入相加
          |
        SiLU

    输入和输出的通道数、空间尺寸保持一致。
    """

    def __init__(self, channels: int):
        super().__init__()

        self.conv1 = ConvBNAct(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.conv2(out)

        out = out + identity
        out = self.act(out)

        return out
