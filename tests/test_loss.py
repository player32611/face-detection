
import torch

from models.loss import DetectionLoss
from models.points import PointGenerator
from models.assigner import TargetAssigner


def create_predictions(batch_size=1):
    predictions = {}

    feature_shapes = {
        "p3": (2, 2),
        "p4": (1, 1),
        "p5": (1, 1),
    }

    for level, (height, width) in feature_shapes.items():
        predictions[level] = {
            "cls_logits": torch.randn(
                batch_size, 1, height, width,
                requires_grad=True,
            ),
            "bbox_reg": (
                torch.rand(batch_size, 4, height, width) + 0.5
            ).requires_grad_(),
            "centerness_logits": torch.randn(
                batch_size, 1, height, width,
                requires_grad=True,
            ),
        }

    return predictions


def create_targets():
    """使用 PointGenerator 和 TargetAssigner 生成训练目标。"""

    generator = PointGenerator()
    assigner = TargetAssigner()

    features = (
        torch.randn(1, 128, 2, 2),
        torch.randn(1, 128, 1, 1),
        torch.randn(1, 128, 1, 1),
    )

    points = generator(features)

    gt_boxes = torch.tensor([
        [0.0, 0.0, 8.0, 8.0],
    ])

    return assigner(points, gt_boxes)


def test_loss_output():
    """测试损失函数输出。"""

    predictions = create_predictions()
    targets = create_targets()

    criterion = DetectionLoss()

    losses = criterion(predictions, targets)

    required_keys = {
        "cls_loss",
        "bbox_loss",
        "centerness_loss",
        "total_loss",
        "num_positive",
    }

    assert required_keys.issubset(losses.keys())

    for name in (
        "cls_loss",
        "bbox_loss",
        "centerness_loss",
        "total_loss",
    ):
        assert losses[name].ndim == 0
        assert torch.isfinite(losses[name])

        print(
            f"{name}: {losses[name].item():.6f}"
        )

    assert losses["num_positive"] > 0

    print("损失函数输出测试通过！")


def test_loss_backward():
    """测试损失函数反向传播。"""

    predictions = create_predictions()
    targets = create_targets()

    criterion = DetectionLoss()

    losses = criterion(predictions, targets)

    losses["total_loss"].backward()

    for level in ("p3", "p4", "p5"):
        cls_grad = predictions[level]["cls_logits"].grad
        bbox_grad = predictions[level]["bbox_reg"].grad
        center_grad = predictions[level]["centerness_logits"].grad

        # 分类分支：所有层都有分类损失
        assert cls_grad is not None, f"{level} 分类梯度不存在"

        # 回归和中心度分支：只有存在正样本时才要求有梯度
        positive_count = int(
            (targets[level]["cls_targets"] > 0.5).sum().item()
        )

        if positive_count > 0:
            assert bbox_grad is not None, f"{level} 回归梯度不存在"
            assert center_grad is not None, f"{level} 中心度梯度不存在"

        print(f"{level} 梯度检查通过！")

    print("损失函数反向传播测试通过！")


def test_iou_loss():
    """测试 IoU Loss 的数值。"""

    criterion = DetectionLoss()

    target_ltrb = torch.tensor([
        [4.0, 4.0, 4.0, 4.0],
    ])

    centerness = torch.tensor([1.0])

    # 预测框与真实框完全一致
    pred_ltrb = torch.tensor([
        [4.0, 4.0, 4.0, 4.0],
    ])

    loss = criterion.compute_giou_loss(
        pred_ltrb,
        target_ltrb,
        centerness,
    )

    assert abs(loss.item()) < 1e-5

    print("完全匹配时 IoU Loss 测试通过！")


def test_stride_conversion():
    """测试图像像素单位转换为特征图单位。"""

    criterion = DetectionLoss()

    # 真实框的像素距离
    target_pixels = torch.tensor([
        [8.0, 16.0, 24.0, 32.0],
    ])

    stride = 8

    # 与模型预测使用相同单位
    target_grid = target_pixels / stride

    expected = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
    ])

    assert torch.allclose(
        target_grid,
        expected,
    )

    pred_grid = expected.clone()

    loss = criterion.compute_giou_loss(
        pred_grid,
        target_grid,
        torch.tensor([1.0]),
    )

    assert abs(loss.item()) < 1e-5

    print("Stride 坐标单位转换测试通过！")


def test_empty_positive_samples():
    """测试没有正样本的情况。"""

    predictions = create_predictions()

    targets = {
        "p3": {
            "cls_targets": torch.zeros(4, 1),
            "bbox_targets": torch.zeros(4, 4),
            "centerness_targets": torch.zeros(4, 1),
        },
        "p4": {
            "cls_targets": torch.zeros(1, 1),
            "bbox_targets": torch.zeros(1, 4),
            "centerness_targets": torch.zeros(1, 1),
        },
        "p5": {
            "cls_targets": torch.zeros(1, 1),
            "bbox_targets": torch.zeros(1, 4),
            "centerness_targets": torch.zeros(1, 1),
        },
    }

    criterion = DetectionLoss()

    losses = criterion(predictions, targets)

    assert losses["num_positive"] == 0

    assert losses["bbox_loss"].item() == 0.0
    assert losses["centerness_loss"].item() == 0.0

    assert torch.isfinite(losses["cls_loss"])
    assert torch.isfinite(losses["total_loss"])

    losses["total_loss"].backward()

    print("无正样本损失测试通过！")


def test_batched_targets():
    """测试批量目标格式。"""

    predictions = create_predictions(batch_size=2)

    single_targets = create_targets()

    targets = {}

    for level in ("p3", "p4", "p5"):
        targets[level] = {}

        for key in (
            "cls_targets",
            "bbox_targets",
            "centerness_targets",
        ):
            one_image_target = single_targets[level][key]

            targets[level][key] = torch.stack([
                one_image_target,
                one_image_target,
            ], dim=0)

    criterion = DetectionLoss()

    losses = criterion(predictions, targets)

    assert losses["num_positive"] > 0
    assert torch.isfinite(losses["total_loss"])

    print("批量目标格式测试通过！")


def test_ignore_region_gradient():
    """
    Ignore Region 内的分类点不应产生分类梯度。
    """

    predictions = {
        "p3": {
            "cls_logits": torch.tensor(
                [[[[0.2, 0.3, 0.4]]]],
                requires_grad=True,
            ),
            "bbox_reg": torch.ones(
                1, 4, 1, 3,
                requires_grad=True,
            ),
            "centerness_logits": torch.zeros(
                1, 1, 1, 3,
                requires_grad=True,
            ),
        },
        "p4": {
            "cls_logits": torch.zeros(
                1, 1, 1, 1,
                requires_grad=True,
            ),
            "bbox_reg": torch.ones(
                1, 4, 1, 1,
                requires_grad=True,
            ),
            "centerness_logits": torch.zeros(
                1, 1, 1, 1,
                requires_grad=True,
            ),
        },
        "p5": {
            "cls_logits": torch.zeros(
                1, 1, 1, 1,
                requires_grad=True,
            ),
            "bbox_reg": torch.ones(
                1, 4, 1, 1,
                requires_grad=True,
            ),
            "centerness_logits": torch.zeros(
                1, 1, 1, 1,
                requires_grad=True,
            ),
        },
    }

    targets = {
        "p3": {
            "cls_targets": torch.zeros(1, 3, 1),
            "bbox_targets": torch.zeros(1, 3, 4),
            "centerness_targets": torch.zeros(1, 3, 1),
            "ignore_mask": torch.tensor([
                [False, True, False]
            ]),
        },
        "p4": {
            "cls_targets": torch.zeros(1, 1, 1),
            "bbox_targets": torch.zeros(1, 1, 4),
            "centerness_targets": torch.zeros(1, 1, 1),
            "ignore_mask": torch.ones(1, 1, dtype=torch.bool),
        },
        "p5": {
            "cls_targets": torch.zeros(1, 1, 1),
            "bbox_targets": torch.zeros(1, 1, 4),
            "centerness_targets": torch.zeros(1, 1, 1),
            "ignore_mask": torch.ones(1, 1, dtype=torch.bool),
        },
    }

    criterion = DetectionLoss()

    losses = criterion(predictions, targets)

    losses["total_loss"].backward()

    p3_grad = predictions["p3"]["cls_logits"].grad

    assert p3_grad is not None

    # 第二个点被忽略，梯度必须为 0
    assert p3_grad[0, 0, 0, 1].item() == 0.0

    # 第一个和第三个点参与分类损失
    assert p3_grad[0, 0, 0, 0].abs() > 0
    assert p3_grad[0, 0, 0, 2].abs() > 0

    print("Ignore Region 分类梯度测试通过！")


def test_all_points_ignored():
    """
    全部点均被忽略时，损失仍应有限且可以反向传播。
    """

    predictions = create_predictions()

    targets = {
        "p3": {
            "cls_targets": torch.zeros(1, 4, 1),
            "bbox_targets": torch.zeros(1, 4, 4),
            "centerness_targets": torch.zeros(1, 4, 1),
            "ignore_mask": torch.ones(
                1, 4, dtype=torch.bool
            ),
        },
        "p4": {
            "cls_targets": torch.zeros(1, 1, 1),
            "bbox_targets": torch.zeros(1, 1, 4),
            "centerness_targets": torch.zeros(1, 1, 1),
            "ignore_mask": torch.ones(
                1, 1, dtype=torch.bool
            ),
        },
        "p5": {
            "cls_targets": torch.zeros(1, 1, 1),
            "bbox_targets": torch.zeros(1, 1, 4),
            "centerness_targets": torch.zeros(1, 1, 1),
            "ignore_mask": torch.ones(
                1, 1, dtype=torch.bool
            ),
        },
    }

    criterion = DetectionLoss()

    losses = criterion(predictions, targets)

    assert losses["num_positive"] == 0

    assert losses["cls_loss"].item() == 0.0
    assert losses["bbox_loss"].item() == 0.0
    assert losses["centerness_loss"].item() == 0.0

    assert torch.isfinite(losses["total_loss"])

    losses["total_loss"].backward()

    for level in ("p3", "p4", "p5"):
        grad = predictions[level]["cls_logits"].grad

        assert grad is not None
        assert torch.count_nonzero(grad) == 0

    print("全点 Ignore Region 测试通过！")


def test_focal_loss():
    """测试 Focal Loss 输出。"""

    criterion = DetectionLoss()

    logits = torch.tensor([[0.0], [0.0], [0.0], [0.0]])
    targets = torch.tensor([[0.0], [0.0], [1.0], [1.0]])

    loss = criterion.sigmoid_focal_loss(logits, targets)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0

    print("Focal Loss 输出测试通过！")


def test_giou_loss_value():
    """测试 GIoU Loss 的数值范围。"""

    criterion = DetectionLoss()

    target = torch.tensor([[4.0, 4.0, 4.0, 4.0]])
    centerness = torch.tensor([1.0])

    # 完全匹配：GIoU Loss = 0
    pred_equal = torch.tensor([[4.0, 4.0, 4.0, 4.0]])
    loss_equal = criterion.compute_giou_loss(
        pred_equal, target, centerness
    )
    assert abs(loss_equal.item()) < 1e-5

    # 预测框明显偏大：GIoU Loss 落在 (0, 2] 区间
    pred_big = torch.tensor([[8.0, 8.0, 8.0, 8.0]])
    loss_big = criterion.compute_giou_loss(
        pred_big, target, centerness
    )
    assert 0.0 < loss_big.item() <= 2.0

    print("GIoU Loss 数值测试通过！")


if __name__ == "__main__":
    test_loss_output()
    test_loss_backward()
    test_iou_loss()
    test_stride_conversion()
    test_empty_positive_samples()
    test_batched_targets()
    test_ignore_region_gradient()
    test_all_points_ignored()
    test_focal_loss()
    test_giou_loss_value()

    print("\n所有 DetectionLoss 测试完成！")
