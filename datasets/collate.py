
from typing import Any

import torch


def widerface_collate_fn(
    batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    WiderFace 批量数据整理函数。

    images:
        [B, 3, H, W]

    boxes:
        list[Tensor[N_i, 4]]

    attributes:
        list[Tensor[N_i, 6]]
    """

    if not batch:
        raise ValueError("batch 不能为空")

    images = torch.stack(
        [sample["image"] for sample in batch],
        dim=0,
    )

    boxes = [
        sample["boxes"]
        for sample in batch
    ]

    attributes = [
        sample["attributes"]
        for sample in batch
    ]

    return {
        "images": images,
        "boxes": boxes,
        "attributes": attributes,
        "image_ids": [
            sample["image_id"]
            for sample in batch
        ],
        "original_sizes": [
            sample["original_size"]
            for sample in batch
        ],
        "scales": [
            sample["scale"]
            for sample in batch
        ],
        "paddings": [
            sample["padding"]
            for sample in batch
        ],
    }
