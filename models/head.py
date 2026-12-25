# 无锚框检测头

import torch
import torch.nn as nn

from .blocks import ConvBNAct

class DetectionHead(nn.Module):
    """
    FCOS 风格的 Anchor-Free 人脸检测头。

    输入：
        P3: [B, C, H/8,  W/8]
        P4: [B, C, H/16, W/16]
        P5: [B, C, H/32, W/32]

    输出：
        {
            "p3": {
                "cls_logits": [B, 1, H/8, W/8],
                "bbox_reg": [B, 4, H/8, W/8],
                "centerness_logits": [B, 1, H/8, W/8],
            },
            ...
        }

    bbox_reg 的四个通道依次表示：
        left, top, right, bottom

    回归值经过 Softplus，保证距离为正。
    回归距离以特征图网格为单位，解码时需要乘以对应 stride。
    """

    def __init__(
        self,
        in_channels=128,
        num_classes=1,
        tower_depth=2,
        prior_probability=0.01,
    ):
        super().__init__()

        if tower_depth < 1:
            raise ValueError("tower_depth 必须大于等于 1")

        if num_classes < 1:
            raise ValueError("num_classes 必须大于等于 1")

        if not 0.0 < prior_probability < 1.0:
            raise ValueError("prior_probability 必须在 0 和 1 之间")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.level_names = ("p3", "p4", "p5")
        self.strides = (8, 16, 32)

        # 分类特征塔
        self.cls_tower = self._make_tower(
            in_channels,
            tower_depth,
        )

        # 边界框回归特征塔
        self.reg_tower = self._make_tower(
            in_channels,
            tower_depth,
        )

        # 分类预测层
        self.cls_pred = nn.Conv2d(
            in_channels,
            num_classes,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # LTRB 边界框回归预测层
        self.bbox_pred = nn.Conv2d(
            in_channels,
            4,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # 中心度预测层
        self.centerness_pred = nn.Conv2d(
            in_channels,
            1,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.regression_activation = nn.Softplus()

        self._initialize_weights(prior_probability)

    @staticmethod
    def _make_tower(in_channels, depth):
        """
        创建卷积特征塔。

        每一层包含：
            Conv2d -> BatchNorm2d -> SiLU
        """

        layers = []

        for _ in range(depth):
            layers.append(
                ConvBNAct(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=3,
                    stride=1,
                )
            )

        return nn.Sequential(*layers)

    def _initialize_weights(self, prior_probability):
        """
        初始化预测层参数。

        分类偏置使用先验概率初始化，
        降低训练初期大量位置被预测为人脸的概率。
        """

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.01,
                )

                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        cls_bias = -torch.log(
            torch.tensor(
                (1.0 - prior_probability) / prior_probability
            )
        )

        nn.init.constant_(
            self.cls_pred.bias,
            cls_bias.item(),
        )

    def forward(self, features):
        """
        Args:
            features:
                (P3, P4, P5)

        Returns:
            dict:
                每个尺度包含分类、回归和中心度预测。
        """

        if len(features) != 3:
            raise ValueError(
                f"检测头需要 3 个特征层，实际收到 {len(features)} 个"
            )

        outputs = {}

        for level_name, feature in zip(
            self.level_names,
            features,
        ):
            if feature.ndim != 4:
                raise ValueError(
                    f"{level_name} 必须是四维张量 [B,C,H,W]"
                )

            if feature.shape[1] != self.in_channels:
                raise ValueError(
                    f"{level_name} 通道数错误："
                    f"期望 {self.in_channels}，"
                    f"实际 {feature.shape[1]}"
                )

            # 分类分支
            cls_feature = self.cls_tower(feature)
            cls_logits = self.cls_pred(cls_feature)

            # 回归分支
            reg_feature = self.reg_tower(feature)

            bbox_raw = self.bbox_pred(reg_feature)

            # 保证 LTRB 距离大于 0
            bbox_reg = self.regression_activation(bbox_raw)

            # 中心度分支
            centerness_logits = self.centerness_pred(
                reg_feature
            )

            outputs[level_name] = {
                "cls_logits": cls_logits,
                "bbox_reg": bbox_reg,
                "centerness_logits": centerness_logits,
            }

        return outputs
