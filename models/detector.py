# 组合完整的人脸检测网络


import torch
import torch.nn as nn

from models.backbone import FaceBackbone
from models.fpn import FeaturePyramidNetwork
from models.head import DetectionHead


class FaceDetector(nn.Module):
    """
    基于 Backbone + FPN + Detection Head 的人脸检测模型。

    网络结构：
        Input
          |
        Backbone
          |
        C3, C4, C5
          |
        FPN
          |
        P3, P4, P5
          |
        Detection Head
          |
        Classification / Bounding Box / Centerness
    """

    def __init__(
        self,
        num_classes: int = 1,
        backbone_channels: tuple = (32, 64, 128, 256),
        fpn_channels: int = 128,
        tower_depth: int = 2,
        blocks_per_stage: int = 1,
    ):
        super().__init__()

        # 1. Backbone：提取多层特征
        self.backbone = FaceBackbone(
            channels=backbone_channels,
            blocks_per_stage=blocks_per_stage,
        )

        # 2. FPN：融合不同层级的特征
        self.fpn = FeaturePyramidNetwork(
            in_channels=self.backbone.out_channels,
            out_channels=fpn_channels,
        )

        # 3. Detection Head：执行分类、边界框回归和中心度预测
        self.head = DetectionHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            tower_depth=tower_depth,
        )

        # 每个特征层对应的下采样倍数
        self.strides = (8, 16, 32)

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> dict:
        """
        前向传播。

        Args:
            x: 输入图像，形状为 [B, 3, H, W]

        Returns:
            dict:
                predictions:
                    p3:
                        cls_logits: [B, num_classes, H/8, W/8]
                        bbox_reg: [B, 4, H/8, W/8]
                        centerness_logits: [B, 1, H/8, W/8]
                    p4: 同上，步长为 16
                    p5: 同上，步长为 32

                strides: (8, 16, 32)
        """

        if x.ndim != 4:
            raise ValueError(
                f"输入必须是四维张量 [B, C, H, W]，"
                f"当前输入形状为 {tuple(x.shape)}"
            )

        if x.shape[1] != 3:
            raise ValueError(
                f"模型要求输入 3 通道 RGB 图像，"
                f"当前通道数为 {x.shape[1]}"
            )

        # Backbone 特征提取
        c3, c4, c5 = self.backbone(x)

        # FPN 多尺度特征融合
        p3, p4, p5 = self.fpn((c3, c4, c5))

        # Detection Head 预测
        features = (p3, p4, p5)
        predictions = self.head(features)

        return {
            "predictions": predictions,
            "strides": self.strides,
        }
