
import torch

from datasets.collate import widerface_collate_fn


def create_sample(num_faces: int, image_id: str):
    return {
        "image": torch.rand(3, 320, 320),
        "boxes": torch.rand(num_faces, 4),
        "attributes": torch.zeros(num_faces, 6),
        "image_id": image_id,
        "original_size": (480, 640),
        "scale": (0.5, 0.5),
        "padding": (0, 40, 0, 40),
    }


def test_collate():
    batch = [
        create_sample(2, "image_1.jpg"),
        create_sample(3, "image_2.jpg"),
    ]

    result = widerface_collate_fn(batch)

    assert result["images"].shape == (2, 3, 320, 320)

    assert len(result["boxes"]) == 2
    assert result["boxes"][0].shape == (2, 4)
    assert result["boxes"][1].shape == (3, 4)

    assert result["attributes"][0].shape == (2, 6)
    assert result["attributes"][1].shape == (3, 6)

    assert len(result["image_ids"]) == 2

    print("DataLoader collate_fn 测试通过！")


def test_empty_faces():
    batch = [
        create_sample(0, "image_1.jpg"),
        create_sample(2, "image_2.jpg"),
    ]

    result = widerface_collate_fn(batch)

    assert result["images"].shape == (2, 3, 320, 320)
    assert result["boxes"][0].shape == (0, 4)
    assert result["boxes"][1].shape == (2, 4)

    print("空人脸标注 collate 测试通过！")


if __name__ == "__main__":
    test_collate()
    test_empty_faces()
