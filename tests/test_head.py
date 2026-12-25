import torch

from models.head import DetectionHead

def create_features(batch_size=2):
    """构造模拟 FPN 输出。"""

    p3 = torch.randn(batch_size, 128, 40, 40)
    p4 = torch.randn(batch_size, 128, 20, 20)
    p5 = torch.randn(batch_size, 128, 10, 10)

    return p3, p4, p5


def test_head_output_shapes():
    """测试三个尺度的输出形状。"""

    model = DetectionHead(
        in_channels=128,
        num_classes=1,
        tower_depth=2,
    )

    model.eval()

    features = create_features(batch_size=2)

    with torch.no_grad():
        outputs = model(features)

    expected_shapes = {
        "p3": (40, 40),
        "p4": (20, 20),
        "p5": (10, 10),
    }

    for level, spatial_size in expected_shapes.items():
        result = outputs[level]

        assert result["cls_logits"].shape == (
            2, 1, *spatial_size
        )

        assert result["bbox_reg"].shape == (
            2, 4, *spatial_size
        )

        assert result["centerness_logits"].shape == (
            2, 1, *spatial_size
        )

        print(f"{level} 输出测试通过：")
        print("  分类:", result["cls_logits"].shape)
        print("  回归:", result["bbox_reg"].shape)
        print("  中心度:", result["centerness_logits"].shape)


def test_bbox_positive():
    """测试边界框回归距离始终为正。"""

    model = DetectionHead()
    model.eval()

    features = create_features(batch_size=1)

    with torch.no_grad():
        outputs = model(features)

    for level in model.level_names:
        bbox_reg = outputs[level]["bbox_reg"]

        assert torch.all(bbox_reg > 0)

    print("LTRB 正值约束测试通过！")


def test_classification_initialization():
    """测试分类分支的先验概率初始化。"""

    model = DetectionHead(
        prior_probability=0.01
    )

    model.eval()

    features = create_features(batch_size=1)

    with torch.no_grad():
        outputs = model(features)

        probabilities = torch.sigmoid(
            outputs["p3"]["cls_logits"]
        )

    mean_probability = probabilities.mean().item()

    # 随机初始化的权重 + BN 塔会轻微扰动 logit，均值会偏离先验值数 e-5，
    # 因此容差不能设得过紧，否则会随机失败。
    assert abs(mean_probability - 0.01) < 1e-3

    print("分类先验概率初始化测试通过！")
    print("平均初始分类概率:", mean_probability)


def test_head_gradient():
    """测试检测头梯度传播。"""

    model = DetectionHead()

    features = tuple(
        torch.randn(
            1, 128, size, size,
            requires_grad=True,
        )
        for size in (40, 20, 10)
    )

    outputs = model(features)

    loss = sum(
        result["cls_logits"].mean()
        + result["bbox_reg"].mean()
        + result["centerness_logits"].mean()
        for result in outputs.values()
    )

    loss.backward()

    for feature in features:
        assert feature.grad is not None

    assert model.cls_pred.weight.grad is not None
    assert model.bbox_pred.weight.grad is not None
    assert model.centerness_pred.weight.grad is not None

    print("DetectionHead 梯度传播测试通过！")


def test_invalid_feature_channels():
    """测试错误输入是否能够被正确发现。"""

    model = DetectionHead(in_channels=128)

    features = (
        torch.randn(1, 64, 40, 40),
        torch.randn(1, 128, 20, 20),
        torch.randn(1, 128, 10, 10),
    )

    try:
        model(features)
    except ValueError as error:
        print("错误输入检查通过：", error)
    else:
        raise AssertionError("错误通道数没有触发异常")


if __name__ == "__main__":
    test_head_output_shapes()
    test_bbox_positive()
    test_classification_initialization()
    test_head_gradient()
    test_invalid_feature_channels()

    print("\n所有 DetectionHead 测试通过！")
