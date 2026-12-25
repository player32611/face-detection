
import torch

from models.points import PointGenerator
from models.assigner import TargetAssigner


def test_basic_assignment():
    """测试基本人脸框标签分配。"""

    generator = PointGenerator()
    assigner = TargetAssigner()

    features = (
        torch.randn(1, 128, 2, 2),
        torch.randn(1, 128, 1, 1),
        torch.randn(1, 128, 1, 1),
    )

    points = generator(features)

    # 人脸框：[0, 0, 8, 8]
    gt_boxes = torch.tensor([
        [0.0, 0.0, 8.0, 8.0],
    ])

    targets = assigner(points, gt_boxes)

    p3 = targets["p3"]

    # P3 的第一个点为 (4, 4)，位于人脸框内部
    assert p3["cls_targets"][0].item() == 1.0

    expected_ltrb = torch.tensor([
        4.0, 4.0, 4.0, 4.0,
    ])

    assert torch.allclose(
        p3["bbox_targets"][0],
        expected_ltrb,
    )

    assert p3["centerness_targets"][0].item() > 0.99

    assert p3["matched_gt_indices"][0].item() == 0

    print("基本标签分配测试通过！")


def test_regression_ranges():
    """测试不同特征层的回归范围。"""

    generator = PointGenerator()

    assigner = TargetAssigner()

    features = (
        torch.randn(1, 128, 1, 1),
        torch.randn(1, 128, 1, 1),
        torch.randn(1, 128, 1, 1),
    )

    points = generator(features)

    # P3 点：(4, 4)，匹配 8x8 的框
    # P4 点：(8, 8)，匹配 160x160 的框
    # P5 点：(16, 16)，匹配 320x320 的框
    #
    # 为了使测试点落在相应框内，这里单独构造点坐标。
    points = {
        "p3": torch.tensor([[4.0, 4.0]]),
        "p4": torch.tensor([[80.0, 80.0]]),
        "p5": torch.tensor([[160.0, 160.0]]),
    }

    gt_boxes = torch.tensor([
        [0.0, 0.0, 8.0, 8.0],
        [0.0, 0.0, 160.0, 160.0],
        [0.0, 0.0, 320.0, 320.0],
    ])

    targets = assigner(points, gt_boxes)

    assert targets["p3"]["cls_targets"][0].item() == 1.0
    assert targets["p4"]["cls_targets"][0].item() == 1.0
    assert targets["p5"]["cls_targets"][0].item() == 1.0

    assert targets["p3"]["matched_gt_indices"][0].item() == 0
    assert targets["p4"]["matched_gt_indices"][0].item() == 1
    assert targets["p5"]["matched_gt_indices"][0].item() == 2

    print("多尺度回归范围测试通过！")


def test_smallest_area_assignment():
    """测试重叠人脸框选择面积最小的框。"""

    assigner = TargetAssigner()

    points = {
        "p3": torch.tensor([
            [5.0, 5.0],
        ]),
        "p4": torch.tensor([
            [100.0, 100.0],
        ]),
        "p5": torch.tensor([
            [200.0, 200.0],
        ]),
    }

    gt_boxes = torch.tensor([
        [0.0, 0.0, 20.0, 20.0],
        [2.0, 2.0, 8.0, 8.0],
    ])

    targets = assigner(points, gt_boxes)

    # P3 的点同时落在两个框内，选择面积较小的第二个框
    assert targets["p3"]["matched_gt_indices"][0].item() == 1

    print("重叠人脸框分配测试通过！")


def test_centerness():
    """测试中心度计算。"""

    ltrb = torch.tensor([
        [4.0, 4.0, 4.0, 4.0],
        [2.0, 2.0, 6.0, 6.0],
    ])

    centerness = TargetAssigner.compute_centerness(ltrb)

    assert centerness.shape == (2, 1)

    # 对称位置的中心度为 1
    assert abs(centerness[0].item() - 1.0) < 1e-5

    # 第二个点的中心度为 1/3
    assert abs(centerness[1].item() - 1.0 / 3.0) < 1e-5

    print("中心度计算测试通过！")


def test_empty_ground_truth():
    """测试没有人脸的图像。"""

    assigner = TargetAssigner()

    points = {
        "p3": torch.tensor([
            [4.0, 4.0],
            [12.0, 4.0],
        ]),
        "p4": torch.tensor([
            [8.0, 8.0],
        ]),
        "p5": torch.tensor([
            [16.0, 16.0],
        ]),
    }

    gt_boxes = torch.empty((0, 4))

    targets = assigner(points, gt_boxes)

    for level in ("p3", "p4", "p5"):
        assert torch.all(
            targets[level]["cls_targets"] == 0
        )

        assert torch.all(
            targets[level]["bbox_targets"] == 0
        )

        assert torch.all(
            targets[level]["centerness_targets"] == 0
        )

        assert torch.all(
            targets[level]["matched_gt_indices"] == -1
        )

    print("空人脸标注测试通过！")


def test_invalid_boxes():
    """测试无效真实框。"""

    assigner = TargetAssigner()

    points = {
        "p3": torch.tensor([[4.0, 4.0]]),
        "p4": torch.tensor([[8.0, 8.0]]),
        "p5": torch.tensor([[16.0, 16.0]]),
    }

    # x2 <= x1，属于无效框
    gt_boxes = torch.tensor([
        [10.0, 10.0, 5.0, 20.0],
    ])

    try:
        assigner(points, gt_boxes)
    except ValueError:
        print("无效人脸框检查通过！")
    else:
        raise AssertionError("没有拦截无效人脸框")


def test_integrated_with_point_generator():
    """测试与 PointGenerator 的实际集成。"""

    generator = PointGenerator()
    assigner = TargetAssigner()

    features = (
        torch.randn(1, 128, 40, 40),
        torch.randn(1, 128, 20, 20),
        torch.randn(1, 128, 10, 10),
    )

    points = generator(features)

    gt_boxes = torch.tensor([
        [100.0, 100.0, 180.0, 180.0],
        [200.0, 150.0, 240.0, 190.0],
    ])

    targets = assigner(points, gt_boxes)

    for level in ("p3", "p4", "p5"):
        result = targets[level]

        assert result["cls_targets"].shape == (
            points[level].shape[0], 1
        )

        assert result["bbox_targets"].shape == (
            points[level].shape[0], 4
        )

        assert result["centerness_targets"].shape == (
            points[level].shape[0], 1
        )

        assert result["matched_gt_indices"].shape == (
            points[level].shape[0],
        )

        positive_count = int(
            result["cls_targets"].sum().item()
        )

        print(
            f"{level} 标签生成完成，"
            f"正样本数量: {positive_count}"
        )

    print("PointGenerator 与 TargetAssigner 集成测试通过！")


if __name__ == "__main__":
    test_basic_assignment()
    test_regression_ranges()
    test_smallest_area_assignment()
    test_centerness()
    test_empty_ground_truth()
    test_invalid_boxes()
    test_integrated_with_point_generator()

    print("\n所有 TargetAssigner 测试完成！")
