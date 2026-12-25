
import torch

from models.assigner import TargetAssigner
from models.points import PointGenerator


def test_ignore_region():
    assigner = TargetAssigner()

    points = {
        "p3": torch.tensor([
            [12.0, 12.0],
            [20.0, 20.0],
            [40.0, 40.0],
        ]),
        "p4": torch.empty((0, 2)),
        "p5": torch.empty((0, 2)),
    }

    # 第一个框是正常人脸
    valid_boxes = torch.tensor([
        [8.0, 8.0, 24.0, 24.0],
    ])

    # 第二个框是 Ignore Region
    ignore_boxes = torch.tensor([
        [16.0, 16.0, 48.0, 48.0],
    ])

    targets = assigner(
        points=points,
        gt_boxes=valid_boxes,
        ignore_boxes=ignore_boxes,
    )

    p3 = targets["p3"]

    # [12,12] 是正常人脸正样本
    assert p3["cls_targets"][0, 0] == 1

    # [20,20] 同时处于正常框和 Ignore Region
    # 正常人脸优先
    assert p3["cls_targets"][1, 0] == 1
    assert not p3["ignore_mask"][1]

    # [40,40] 只处于 Ignore Region
    assert p3["cls_targets"][2, 0] == 0
    assert p3["ignore_mask"][2]

    print("Ignore Region 基础测试通过！")


def test_all_invalid_boxes():
    assigner = TargetAssigner()

    points = {
        "p3": torch.tensor([
            [20.0, 20.0],
            [40.0, 40.0],
        ]),
        "p4": torch.empty((0, 2)),
        "p5": torch.empty((0, 2)),
    }

    targets = assigner(
        points=points,
        gt_boxes=torch.empty((0, 4)),
        ignore_boxes=torch.tensor([
            [8.0, 8.0, 32.0, 32.0],
        ]),
    )

    assert targets["p3"]["ignore_mask"][0]
    assert not targets["p3"]["ignore_mask"][1]

    assert targets["p3"]["cls_targets"].sum() == 0

    print("全部为无效框的测试通过！")


if __name__ == "__main__":
    test_ignore_region()
    test_all_invalid_boxes()
