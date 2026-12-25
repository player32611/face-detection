import torch

from models.postprocess import DetectionPostProcessor


def create_predictions(batch_size=1):
    """
    创建三层特征的模拟预测结果。
    """
    predictions = {}

    feature_shapes = {
        "p3": (2, 2),
        "p4": (1, 1),
        "p5": (1, 1),
    }

    for level, (height, width) in feature_shapes.items():
        predictions[level] = {
            "cls_logits": torch.full(
                (batch_size, 1, height, width),
                -20.0,
            ),
            "bbox_reg": torch.ones(
                batch_size, 4, height, width,
            ),
            "centerness_logits": torch.full(
                (batch_size, 1, height, width),
                -20.0,
            ),
        }

    # P3 第一个位置设置为高置信度候选框
    predictions["p3"]["cls_logits"][:, 0, 0, 0] = 5.0
    predictions["p3"]["centerness_logits"][:, 0, 0, 0] = 5.0

    return predictions


def test_generate_points():
    """
    测试特征点坐标生成。
    """
    points = DetectionPostProcessor.generate_points(
        height=2,
        width=2,
        stride=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    expected = torch.tensor([
        [4.0, 4.0],
        [12.0, 4.0],
        [4.0, 12.0],
        [12.0, 12.0],
    ])

    assert points.shape == (4, 2)
    assert torch.allclose(points, expected)

    print("特征点坐标生成测试通过！")


def test_decode_boxes():
    """
    测试 LTRB 到 XYXY 的转换。
    """
    points = torch.tensor([
        [10.0, 10.0],
    ])

    distances = torch.tensor([
        [2.0, 3.0, 4.0, 5.0],
    ])

    boxes = DetectionPostProcessor.decode_boxes(
        points,
        distances,
    )

    expected = torch.tensor([
        [8.0, 7.0, 14.0, 15.0],
    ])

    assert torch.allclose(boxes, expected)

    print("边界框解码测试通过！")


def test_clip_boxes():
    """
    测试图像边界裁剪。
    """
    boxes = torch.tensor([
        [-10.0, -5.0, 350.0, 330.0],
        [10.0, 20.0, 100.0, 120.0],
    ])

    clipped = DetectionPostProcessor.clip_boxes(
        boxes,
        image_height=320,
        image_width=320,
    )

    expected = torch.tensor([
        [0.0, 0.0, 320.0, 320.0],
        [10.0, 20.0, 100.0, 120.0],
    ])

    assert torch.allclose(clipped, expected)

    print("边界框裁剪测试通过！")


def test_box_iou():
    """
    测试 IoU 计算。
    """
    boxes1 = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
    ])

    boxes2 = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [5.0, 5.0, 15.0, 15.0],
    ])

    ious = DetectionPostProcessor.box_iou(
        boxes1,
        boxes2,
    )

    expected = torch.tensor([
        [1.0, 25.0 / 175.0],
    ])

    assert torch.allclose(
        ious,
        expected,
        atol=1e-5,
    )

    print("IoU 计算测试通过！")


def test_nms():
    """
    测试 NMS 是否能够去除重复框。
    """
    processor = DetectionPostProcessor(
        nms_threshold=0.5,
        max_detections=10,
    )

    boxes = torch.tensor([
        [0.0, 0.0, 100.0, 100.0],
        [5.0, 5.0, 105.0, 105.0],
        [200.0, 200.0, 300.0, 300.0],
    ])

    scores = torch.tensor([
        0.95,
        0.85,
        0.90,
    ])

    labels = torch.tensor([
        0,
        0,
        0,
    ])

    keep = processor.nms(
        boxes,
        scores,
        labels,
    )

    assert keep.numel() == 2

    # 第一个框置信度最高，第二个框与它高度重叠
    assert 0 in keep.tolist()
    assert 1 not in keep.tolist()
    assert 2 in keep.tolist()

    print("NMS 重复框过滤测试通过！")


def test_forward():
    """
    测试完整后处理流程。
    """
    processor = DetectionPostProcessor(
        score_threshold=0.05,
        nms_threshold=0.5,
        pre_nms_topk=100,
        max_detections=10,
    )

    predictions = create_predictions(batch_size=2)

    image_sizes = [
        (320, 320),
        (320, 320),
    ]

    results = processor(
        predictions,
        image_sizes,
    )

    assert len(results) == 2

    for result in results:
        assert set(result.keys()) == {
            "boxes",
            "scores",
            "labels",
        }

        assert result["boxes"].ndim == 2
        assert result["boxes"].shape[-1] == 4

        assert result["scores"].ndim == 1
        assert result["labels"].ndim == 1

        assert (
            result["boxes"].shape[0]
            == result["scores"].shape[0]
            == result["labels"].shape[0]
        )

        assert result["boxes"].shape[0] >= 1

        assert torch.all(result["boxes"] >= 0)
        assert torch.all(result["boxes"] <= 320)

        assert torch.all(result["scores"] >= 0)
        assert torch.all(result["scores"] <= 1)

        assert torch.all(result["labels"] == 0)

    print("完整后处理流程测试通过！")


def test_empty_predictions():
    """
    测试没有候选框时的返回结果。
    """
    processor = DetectionPostProcessor(
        score_threshold=0.9,
    )

    predictions = create_predictions()

    # 所有位置均设置为低置信度
    for level in predictions:
        predictions[level]["cls_logits"].fill_(-20.0)

    results = processor(
        predictions,
        [(320, 320)],
    )

    assert len(results) == 1
    assert results[0]["boxes"].shape == (0, 4)
    assert results[0]["scores"].shape == (0,)
    assert results[0]["labels"].shape == (0,)

    print("空检测结果测试通过！")


def test_invalid_batch_size():
    """
    测试图像尺寸数量与 batch size 不匹配的情况。
    """
    processor = DetectionPostProcessor()

    predictions = create_predictions(batch_size=2)

    try:
        processor(
            predictions,
            [(320, 320)],
        )
    except ValueError:
        print("非法 batch size 测试通过！")
        return

    raise AssertionError("预期抛出 ValueError，但没有抛出")


if __name__ == "__main__":
    test_generate_points()
    test_decode_boxes()
    test_clip_boxes()
    test_box_iou()
    test_nms()
    test_forward()
    test_empty_predictions()
    test_invalid_batch_size()

    print("\n所有 PostProcessor 测试完成！")