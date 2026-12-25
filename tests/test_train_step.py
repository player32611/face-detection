
import torch
from torch.optim import AdamW

from datasets.loader import build_dataloader

from models.detector import FaceDetector
from models.points import PointGenerator
from models.assigner import TargetAssigner
from models.loss import DetectionLoss

from training.target_builder import TrainingTargetBuilder


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("当前设备:", device)

    # 1. 加载一个真实 Batch
    loader = build_dataloader(
        annotation_file="data/annotations/train.jsonl",
        image_root="data/raw/WIDER_FACE/WIDER_train/images",
        batch_size=1,
        image_size=320,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    batch = next(iter(loader))

    attributes = [
        item.to(device)
        for item in batch["attributes"]
    ]

    images = batch["images"].to(device)

    boxes = [
        item.to(device)
        for item in batch["boxes"]
    ]

    print("输入图片:", images.shape)
    print("真实人脸数量:", boxes[0].shape[0])

    # 2. 初始化模型
    model = FaceDetector().to(device)
    model.train()

    # 3. 初始化训练目标生成器
    point_generator = PointGenerator(
        strides=(8, 16, 32),
        offset=0.5,
    )

    target_assigner = TargetAssigner(
        strides=(8, 16, 32),
        regression_ranges=(
            (-1, 64),
            (64, 128),
            (128, float("inf")),
        ),
        level_names=("p3", "p4", "p5"),
    )

    target_builder = TrainingTargetBuilder(
        point_generator=point_generator,
        target_assigner=target_assigner,
    )

    # 4. 初始化损失函数和优化器
    criterion = DetectionLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    optimizer.zero_grad(set_to_none=True)

    # 保存一个参数，用于验证是否更新
    parameter = next(model.parameters())
    parameter_before = parameter.detach().clone()

    # 5. 前向传播
    output = model(images)
    predictions = output["predictions"]

    # 6. 生成训练目标
    targets = target_builder(
        predictions=predictions,
        gt_boxes=boxes,
        gt_attributes=attributes,
    )

    # 7. 计算损失
    loss_dict = criterion(
        predictions,
        targets,
    )

    print("\n损失结果:")

    for key, value in loss_dict.items():
        print(f"{key}: {value}")

    loss = loss_dict["total_loss"]

    assert torch.isfinite(loss), "总损失出现 NaN 或 Inf"

    # 8. 反向传播
    loss.backward()

    # 检查模型是否产生有效梯度
    grad = parameter.grad

    assert grad is not None, "模型参数没有梯度"
    assert torch.isfinite(grad).all(), "梯度出现 NaN 或 Inf"

    print("\n反向传播测试通过！")

    # 9. 更新参数
    optimizer.step()

    parameter_after = parameter.detach()

    changed = not torch.equal(
        parameter_before,
        parameter_after,
    )

    assert changed, "模型参数没有发生变化"

    print("模型参数更新测试通过！")

    print("\n完整训练步骤测试通过！")


if __name__ == "__main__":
    main()
