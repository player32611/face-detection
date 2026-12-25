
from datasets.loader import build_dataloader


def main():
    train_loader = build_dataloader(
        annotation_file="data/annotations/train.jsonl",
        image_root="data/raw/WIDER_FACE/WIDER_train/images",
        batch_size=2,
        image_size=320,
        shuffle=True,
        num_workers=0,
    )

    print("训练集图片数量:", len(train_loader.dataset))
    print("训练集 Batch 数量:", len(train_loader))

    batch = next(iter(train_loader))

    print("Images:", batch["images"].shape)
    print("Batch 中图片数量:", len(batch["boxes"]))

    for i, boxes in enumerate(batch["boxes"]):
        print(
            f"图片 {i}:",
            batch["image_ids"][i],
            "人脸数量:",
            boxes.shape[0],
        )

    print("DataLoader 真实数据测试通过！")


if __name__ == "__main__":
    main()
