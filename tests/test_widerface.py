
import json
import random
import tempfile
from pathlib import Path

import torch
from PIL import Image

from datasets.widerface import WiderFaceDataset


def create_test_dataset(root: Path):
    """
    创建一个最小化的 WIDER FACE 测试数据集。
    """
    image_root = root / "images"
    image_root.mkdir(parents=True)

    annotation_file = root / "annotations.jsonl"

    # 创建一张 640x480 的 RGB 测试图片
    image = Image.new(
        "RGB",
        (640, 480),
        color=(255, 0, 0),
    )

    image.save(
        image_root / "test.jpg"
    )

    record = {
        "image": "test.jpg",
        "width": 640,
        "height": 480,
        "boxes": [
            {
                "bbox": [100, 100, 200, 200],
                "attributes": [0, 0, 0, 0, 0, 0],
            },
            {
                "bbox": [300, 150, 400, 300],
                "attributes": [1, 0, 0, 0, 1, 0],
            },
        ],
        "num_faces": 2,
    }

    with annotation_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

    return annotation_file, image_root


def test_dataset_loading():
    """
    测试数据集基本读取。
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        annotation_file, image_root = create_test_dataset(root)

        dataset = WiderFaceDataset(
            annotation_file=annotation_file,
            image_root=image_root,
            image_size=320,
        )

        assert len(dataset) == 1

        sample = dataset[0]

        assert sample["image"].shape == (3, 320, 320)
        assert sample["boxes"].shape == (2, 4)
        assert sample["attributes"].shape == (2, 6)

        assert sample["image"].dtype == torch.float32
        assert sample["boxes"].dtype == torch.float32

        assert torch.all(sample["image"] >= 0)
        assert torch.all(sample["image"] <= 1)

        print("Dataset 基本读取测试通过！")


def test_letterbox_coordinates():
    """
    测试 Letterbox 对边界框的坐标变换。

    原图：640x480
    目标：320x320

    缩放比例：0.5
    缩放后：320x240
    上下填充：各 40 像素

    原始 bbox：
        [100, 100, 200, 200]

    变换后：
        [50, 90, 100, 140]
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        annotation_file, image_root = create_test_dataset(root)

        dataset = WiderFaceDataset(
            annotation_file=annotation_file,
            image_root=image_root,
            image_size=320,
        )

        sample = dataset[0]

        expected = torch.tensor([
            [50.0, 90.0, 100.0, 140.0],
            [150.0, 115.0, 200.0, 190.0],
        ])

        assert torch.allclose(
            sample["boxes"],
            expected,
            atol=1e-5,
        )

        assert sample["scale"] == (0.5, 0.5)
        assert sample["padding"] == (0, 40, 0, 40)

        assert sample["original_size"] == (480, 640)

        print("Letterbox 坐标变换测试通过！")


def test_empty_boxes():
    """
    测试没有人脸框的图片。
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        image_root = root / "images"
        image_root.mkdir()

        Image.new(
            "RGB",
            (320, 240),
        ).save(
            image_root / "empty.jpg"
        )

        record = {
            "image": "empty.jpg",
            "width": 320,
            "height": 240,
            "boxes": [],
            "num_faces": 0,
        }

        annotation_file = root / "annotations.jsonl"

        with annotation_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(json.dumps(record) + "\n")

        dataset = WiderFaceDataset(
            annotation_file,
            image_root,
            image_size=320,
        )

        sample = dataset[0]

        assert sample["boxes"].shape == (0, 4)
        assert sample["attributes"].shape == (0, 6)

        print("空人脸标注测试通过！")


def test_augment_keeps_boxes_valid():
    """
    测试数据增强后的边界框始终合法：

    - x1 < x2 且 y1 < y2
    - 坐标在 [0, image_size] 范围内
    - 边界框数量与属性数量一致
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        annotation_file, image_root = create_test_dataset(root)

        random.seed(0)

        dataset = WiderFaceDataset(
            annotation_file=annotation_file,
            image_root=image_root,
            image_size=320,
            augment=True,
        )

        for _ in range(20):
            sample = dataset[0]

            assert sample["image"].shape == (3, 320, 320)
            assert sample["boxes"].shape[0] == sample["attributes"].shape[0]

            if sample["boxes"].numel() > 0:
                assert torch.isfinite(sample["boxes"]).all()
                assert torch.all(sample["boxes"] >= 0)
                assert torch.all(sample["boxes"] <= 320)
                assert torch.all(sample["boxes"][:, 0] < sample["boxes"][:, 2])
                assert torch.all(sample["boxes"][:, 1] < sample["boxes"][:, 3])

    print("数据增强边界框有效性测试通过！")


def test_invalid_bbox_filter():
    """
    测试无效边界框过滤。
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        annotation_file, image_root = create_test_dataset(root)

        # 增加一个无面积边界框
        record = json.loads(
            annotation_file.read_text(encoding="utf-8")
        )

        record["boxes"].append({
            "bbox": [100, 100, 100, 200],
            "attributes": [0, 0, 0, 0, 0, 0],
        })

        annotation_file.write_text(
            json.dumps(record) + "\n",
            encoding="utf-8",
        )

        dataset = WiderFaceDataset(
            annotation_file,
            image_root,
            image_size=320,
        )

        sample = dataset[0]

        assert sample["boxes"].shape == (2, 4)

        print("无效边界框过滤测试通过！")


if __name__ == "__main__":
    test_dataset_loading()
    test_letterbox_coordinates()
    test_empty_boxes()
    test_invalid_bbox_filter()

    print("\n所有 WiderFaceDataset 测试完成！")
