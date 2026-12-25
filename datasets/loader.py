# 加载训练集和验证集

from torch.utils.data import DataLoader

from datasets.widerface import WiderFaceDataset
from datasets.collate import widerface_collate_fn


def build_dataloader(
    annotation_file: str,
    image_root: str,
    batch_size: int = 2,
    image_size: int = 320,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = True,
    augment: bool = False,
):
    dataset = WiderFaceDataset(
        annotation_file=annotation_file,
        image_root=image_root,
        image_size=image_size,
        augment=augment,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=widerface_collate_fn,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    return loader
