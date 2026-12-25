import torch

from models.blocks import ConvBNAct, ResidualBlock

def test_conv_bn_act():
    """测试基础卷积模块"""

    model = ConvBNAct(
        in_channels=3,
        out_channels=32,
        kernel_size=3,
        stride=2,
    )

    x = torch.randn(2, 3, 320, 320)

    output = model(x)

    assert output.shape == (2, 32, 160, 160)

    print("ConvBNAct 测试通过")
    print("输入形状:", x.shape)
    print("输出形状:", output.shape)


def test_residual_block():
    """测试残差模块"""

    model = ResidualBlock(channels=64)

    x = torch.randn(2, 64, 40, 40)

    output = model(x)

    assert output.shape == x.shape

    print("ResidualBlock 测试通过")
    print("输入形状:", x.shape)
    print("输出形状:", output.shape)


def test_gradient():
    """测试梯度是否能够正常传播"""

    model = ResidualBlock(channels=32)

    x = torch.randn(
        2, 32, 40, 40,
        requires_grad=True,
    )

    output = model(x)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None
    assert model.conv1.conv.weight.grad is not None

    print("梯度传播测试通过")


if __name__ == "__main__":
    test_conv_bn_act()
    test_residual_block()
    test_gradient()

    print("\\n所有 blocks 测试通过！")
