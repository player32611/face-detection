
import torch

from models.points import PointGenerator
from models.assigner import TargetAssigner
from training.target_builder import TrainingTargetBuilder


def create_predictions(batch_size=2):
    return {
        "p3": {
            "cls_logits": torch.randn(
                batch_size, 1, 40, 40
            ),
            "bbox_reg": torch.rand(
                batch_size, 4, 40, 40
            ),
            "centerness_logits": torch.randn(
                batch_size, 1, 40, 40
            ),
        },
        "p4": {
            "cls_logits": torch.randn(
                batch_size, 1, 20, 20
            ),
            "bbox_reg": torch.rand(
                batch_size, 4, 20, 20
            ),
            "centerness_logits": torch.randn(
                batch_size, 1, 20, 20
            ),
        },
        "p5": {
            "cls_logits": torch.randn(
                batch_size, 1, 10, 10
            ),
            "bbox_reg": torch.rand(
                batch_size, 4, 10, 10
            ),
            "centerness_logits": torch.randn(
                batch_size, 1, 10, 10
            ),
        },
    }


def test_target_builder():
    point_generator = PointGenerator(
        strides=(8, 16, 32),
        offset=0.5,
    )

    target_assigner = TargetAssigner(
        strides=(8, 16, 32),
    )

    builder = TrainingTargetBuilder(
        point_generator=point_generator,
        target_assigner=target_assigner,
    )

    predictions = create_predictions(batch_size=2)

    # 第一张图片有一个人脸。
    # 第二张图片没有人脸。
    gt_boxes = [
        torch.tensor([
            [80, 80, 160, 160],
        ], dtype=torch.float32),

        torch.empty((0, 4), dtype=torch.float32),
    ]

    targets = builder(
        predictions=predictions,
        gt_boxes=gt_boxes,
    )

    for level in ("p3", "p4", "p5"):
        print(f"\n{level}:")

        for key, value in targets[level].items():
            print(key, value.shape)

        assert targets[level]["cls_targets"].shape[0] == 2
        assert targets[level]["bbox_targets"].shape[0] == 2
        assert targets[level]["centerness_targets"].shape[0] == 2

    # 检查第一张图片存在正样本。
    positive_count = (
        targets["p3"]["cls_targets"][0] > 0
    ).sum()

    assert positive_count > 0

    # 第二张图片没有 GT，应该全部是背景。
    for level in ("p3", "p4", "p5"):
        assert (
            targets[level]["cls_targets"][1].sum() == 0
        )

    print("\nTargetBuilder 测试通过！")


if __name__ == "__main__":
    test_target_builder()
