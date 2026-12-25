import torch

from models.points import PointGenerator


def test_point_shapes():
    """测试各个特征层生成的点数量和形状。"""

    generator = PointGenerator()

    features = (
        torch.randn(2, 128, 40, 40),
        torch.randn(2, 128, 20, 20),
        torch.randn(2, 128, 10, 10),
    )

    points = generator(features)

    expected_shapes = {
        "p3": (1600, 2),
        "p4": (400, 2),
        "p5": (100, 2),
    }

    for level, expected_shape in expected_shapes.items():
        assert points[level].shape == expected_shape

        print(
            f"{level} 点生成测试通过："
            f"{points[level].shape}"
        )


def test_point_coordinates():
    """测试中心点坐标是否正确。"""

    generator = PointGenerator()

    features = (
        torch.randn(1, 128, 2, 2),
        torch.randn(1, 128, 1, 1),
        torch.randn(1, 128, 1, 1),
    )

    points = generator(features)

    # P3 stride=8，2x2 特征图
    expected_p3 = torch.tensor([
        [4.0, 4.0],
        [12.0, 4.0],
        [4.0, 12.0],
        [12.0, 12.0],
    ])

    assert torch.allclose(
        points["p3"],
        expected_p3,
    )

    # P4 stride=16，1x1 特征图
    expected_p4 = torch.tensor([
        [8.0, 8.0],
    ])

    assert torch.allclose(
        points["p4"],
        expected_p4,
    )

    # P5 stride=32，1x1 特征图
    expected_p5 = torch.tensor([
        [16.0, 16.0],
    ])

    assert torch.allclose(
        points["p5"],
        expected_p5,
    )

    print("网格中心点坐标测试通过！")


def test_point_offset():
    """测试自定义 offset。"""

    generator = PointGenerator(
        strides=(8,),
        offset=0.0,
    )

    features = (
        torch.randn(1, 128, 2, 2),
    )

    points = generator(features)

    expected = torch.tensor([
        [0.0, 0.0],
        [8.0, 0.0],
        [0.0, 8.0],
        [8.0, 8.0],
    ])

    assert torch.allclose(
        points["p3"],
        expected,
    )

    print("自定义 offset 测试通过！")


def test_point_device_and_dtype():
    """测试坐标张量的设备和数据类型。"""

    generator = PointGenerator()

    features = (
        torch.randn(1, 128, 40, 40),
        torch.randn(1, 128, 20, 20),
        torch.randn(1, 128, 10, 10),
    )

    points = generator(features)

    for level, feature in zip(
        ("p3", "p4", "p5"),
        features,
    ):
        assert points[level].device == feature.device
        assert points[level].dtype == torch.float32

    print("设备和数据类型测试通过！")


def test_invalid_feature_count():
    """测试特征图数量不匹配的情况。"""

    generator = PointGenerator()

    features = (
        torch.randn(1, 128, 40, 40),
        torch.randn(1, 128, 20, 20),
    )

    try:
        generator(features)
    except ValueError:
        print("特征图数量检查通过！")
    else:
        raise AssertionError("没有拦截特征图数量错误")


def test_invalid_feature_dimension():
    """测试非法特征图维度。"""

    generator = PointGenerator()

    features = (
        torch.randn(128, 40, 40),
        torch.randn(1, 128, 20, 20),
        torch.randn(1, 128, 10, 10),
    )

    try:
        generator(features)
    except ValueError:
        print("特征图维度检查通过！")
    else:
        raise AssertionError("没有拦截非法特征图维度")


if __name__ == "__main__":
    test_point_shapes()
    test_point_coordinates()
    test_point_offset()
    test_point_device_and_dtype()
    test_invalid_feature_count()
    test_invalid_feature_dimension()

    print("\n所有 PointGenerator 测试完成！")
