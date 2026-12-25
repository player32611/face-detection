import torch

from datasets.loader import build_dataloader
from models.detector import FaceDetector
from models.points import PointGenerator
from models.assigner import TargetAssigner
from training.target_builder import TrainingTargetBuilder


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("当前设备:", device)

    # 1. 创建 DataLoader
    loader = build_dataloader(
        annotation_file="data/annotations/train.jsonl",
        image_root="data/raw/WIDER_FACE/WIDER_train/images",
        batch_size=2,
        image_size=320,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # 2. 创建检测模型
    model = FaceDetector().to(device)
    model.eval()

    # 3. 创建点生成器和目标分配器
    point_generator = PointGenerator(
        strides=(8, 16, 32)
    )

    target_assigner = TargetAssigner(
        strides=(8, 16, 32)
    )

    target_builder = TrainingTargetBuilder(
        point_generator=point_generator,
        target_assigner=target_assigner,
    )

    # 4. 读取一个 batch
    batch = next(iter(loader))

    images = batch["images"].to(device)

    # 5. 前向计算
    with torch.no_grad():
        output = model(images)

    predictions = output["predictions"]

    # 6. 组织训练目标
    targets = target_builder(
        predictions=predictions,
        gt_boxes=batch["boxes"],
    )

    print("\n图片张量:", images.shape)

    for level in ("p3", "p4", "p5"):
        print(f"\n{level}")

        cls_targets = targets[level]["cls_targets"]
        bbox_targets = targets[level]["bbox_targets"]

        positive_count = (cls_targets > 0).sum().item()

        print("分类目标:", cls_targets.shape)
        print("回归目标:", bbox_targets.shape)
        print("正样本数量:", positive_count)

    print("\n真实数据训练目标组织测试通过！")


if __name__ == "__main__":
    main()
