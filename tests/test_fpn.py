import torch

from models.backbone import FaceBackbone
from models.fpn import FeaturePyramidNetwork


def test_fpn_output_shapes():
    """测试 FPN 输出形状。"""

    backbone = FaceBackbone()
    fpn = FeaturePyramidNetwork(
        in_channels=backbone.out_channels,
        out_channels=128,
    )

    backbone.eval()
    fpn.eval()

    x = torch.randn(2, 3, 320, 320)

    with torch.no_grad():
        features = backbone(x)
        p3, p4, p5 = fpn(features)

    assert p3.shape == (2, 128, 40, 40)
    assert p4.shape == (2, 128, 20, 20)
    assert p5.shape == (2, 128, 10, 10)

    print("FPN 输出形状测试通过！")
    print("P3:", p3.shape)
    print("P4:", p4.shape)
    print("P5:", p5.shape)


def test_fpn_output_channels():
    """测试输出通道数。"""

    fpn = FeaturePyramidNetwork(
        in_channels=(128, 256, 256),
        out_channels=128,
    )

    c3 = torch.randn(1, 128, 40, 40)
    c4 = torch.randn(1, 256, 20, 20)
    c5 = torch.randn(1, 256, 10, 10)

    p3, p4, p5 = fpn((c3, c4, c5))

    assert p3.shape[1] == 128
    assert p4.shape[1] == 128
    assert p5.shape[1] == 128

    print("FPN 通道数测试通过！")


def test_fpn_gradient():
    """测试 FPN 梯度传播。"""

    fpn = FeaturePyramidNetwork(
        in_channels=(128, 256, 256),
        out_channels=128,
    )

    c3 = torch.randn(
        1, 128, 40, 40,
        requires_grad=True,
    )

    c4 = torch.randn(
        1, 256, 20, 20,
        requires_grad=True,
    )

    c5 = torch.randn(
        1, 256, 10, 10,
        requires_grad=True,
    )

    p3, p4, p5 = fpn((c3, c4, c5))

    loss = (
        p3.mean()
        + p4.mean()
        + p5.mean()
    )

    loss.backward()

    assert c3.grad is not None
    assert c4.grad is not None
    assert c5.grad is not None

    print("FPN 梯度传播测试通过！")


def test_fpn_with_backbone():
    """测试 Backbone 和 FPN 的完整连接。"""

    backbone = FaceBackbone()
    fpn = FeaturePyramidNetwork(
        in_channels=backbone.out_channels,
        out_channels=128,
    )

    backbone.eval()
    fpn.eval()

    x = torch.randn(1, 3, 320, 320)

    with torch.no_grad():
        c3, c4, c5 = backbone(x)
        p3, p4, p5 = fpn((c3, c4, c5))

    assert p3.shape[-2:] == c3.shape[-2:]
    assert p4.shape[-2:] == c4.shape[-2:]
    assert p5.shape[-2:] == c5.shape[-2:]

    print("Backbone + FPN 集成测试通过！")


if __name__ == "__main__":
    test_fpn_output_shapes()
    test_fpn_output_channels()
    test_fpn_gradient()
    test_fpn_with_backbone()

    print("\n所有 FPN 测试通过！")
