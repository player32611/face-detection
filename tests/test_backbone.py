import torch

from models.backbone import FaceBackbone


def test_backbone_output_shapes():
    """测试 Backbone 输出的三个尺度。"""

    model = FaceBackbone()
    model.eval()

    x = torch.randn(2, 3, 320, 320)

    with torch.no_grad():
        c3, c4, c5 = model(x)

    assert c3.shape == (2, 128, 40, 40)
    assert c4.shape == (2, 256, 20, 20)
    assert c5.shape == (2, 256, 10, 10)

    print("Backbone 输出测试通过！")
    print("C3:", c3.shape)
    print("C4:", c4.shape)
    print("C5:", c5.shape)


def test_backbone_channels():
    """测试通道配置是否正确。"""

    model = FaceBackbone()

    assert model.out_channels == (128, 256, 256)

    print("Backbone 通道配置测试通过！")


def test_backbone_gradient():
    """测试 Backbone 梯度传播。"""

    model = FaceBackbone()

    x = torch.randn(
        1, 3, 320, 320,
        requires_grad=True,
    )

    c3, c4, c5 = model(x)

    loss = (
        c3.mean()
        + c4.mean()
        + c5.mean()
    )

    loss.backward()

    assert x.grad is not None
    assert model.stem[0].conv.weight.grad is not None

    print("Backbone 梯度传播测试通过！")


if __name__ == "__main__":
    test_backbone_output_shapes()
    test_backbone_channels()
    test_backbone_gradient()

    print("\\n所有 Backbone 测试通过！")
