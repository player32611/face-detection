
import torch

from models.detector import FaceDetector


def test_detector_output_shapes():
    """测试完整检测网络的输出形状。"""

    model = FaceDetector(
        num_classes=1,
    )

    model.eval()

    x = torch.randn(2, 3, 320, 320)

    with torch.no_grad():
        outputs = model(x)

    assert "predictions" in outputs
    assert "strides" in outputs

    predictions = outputs["predictions"]

    expected_shapes = {
        "p3": (40, 40),
        "p4": (20, 20),
        "p5": (10, 10),
    }

    for level, expected_hw in expected_shapes.items():
        result = predictions[level]

        cls_logits = result["cls_logits"]
        bbox_reg = result["bbox_reg"]
        centerness_logits = result["centerness_logits"]

        assert cls_logits.shape == (
            2, 1, *expected_hw
        )

        assert bbox_reg.shape == (
            2, 4, *expected_hw
        )

        assert centerness_logits.shape == (
            2, 1, *expected_hw
        )

        print(f"{level} 输出测试通过：")
        print("  分类:", cls_logits.shape)
        print("  回归:", bbox_reg.shape)
        print("  中心度:", centerness_logits.shape)

    assert outputs["strides"] == (8, 16, 32)

    print("完整检测网络输出形状测试通过！")


def test_detector_backward():
    """测试完整检测网络的梯度传播。"""

    model = FaceDetector(
        num_classes=1,
    )

    model.train()

    x = torch.randn(2, 3, 320, 320)

    outputs = model(x)
    predictions = outputs["predictions"]

    loss = 0.0

    for result in predictions.values():
        loss = (
            loss
            + result["cls_logits"].mean()
            + result["bbox_reg"].mean()
            + result["centerness_logits"].mean()
        )

    loss.backward()

    # 检查 Backbone 是否获得梯度
    backbone_grad_exists = any(
        parameter.grad is not None
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    )

    # 检查 FPN 是否获得梯度
    fpn_grad_exists = any(
        parameter.grad is not None
        for parameter in model.fpn.parameters()
        if parameter.requires_grad
    )

    # 检查 Detection Head 是否获得梯度
    head_grad_exists = any(
        parameter.grad is not None
        for parameter in model.head.parameters()
        if parameter.requires_grad
    )

    assert backbone_grad_exists
    assert fpn_grad_exists
    assert head_grad_exists

    print("Backbone 梯度传播测试通过！")
    print("FPN 梯度传播测试通过！")
    print("Detection Head 梯度传播测试通过！")


def test_detector_invalid_input():
    """测试非法输入。"""

    model = FaceDetector()

    # 输入不是四维张量
    try:
        model(torch.randn(3, 320, 320))
    except ValueError:
        print("非法维度输入测试通过！")
    else:
        raise AssertionError("模型没有拦截非法维度输入")

    # 输入通道不是 3
    try:
        model(torch.randn(1, 1, 320, 320))
    except ValueError:
        print("非法通道输入测试通过！")
    else:
        raise AssertionError("模型没有拦截非法通道输入")


def test_detector_parameter_count():
    """统计模型参数量。"""

    model = FaceDetector()

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    assert total_params > 0
    assert trainable_params > 0


if __name__ == "__main__":
    test_detector_output_shapes()
    test_detector_backward()
    test_detector_invalid_input()
    test_detector_parameter_count()

    print("\n所有 Detector 测试完成！")
