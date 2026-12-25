
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from configs.config_loader import load_config
from models.detector import FaceDetector
from models.postprocess import DetectionPostProcessor


def preprocess_image(image, image_size, fill_value=114):
    """
    与 WiderFaceDataset 保持一致的 Letterbox 预处理。

    Returns:
        image_tensor: [1, 3, H, W]
        metadata: 原始尺寸、缩放比例和 padding
    """
    original_width, original_height = image.size

    target_height = image_size
    target_width = image_size

    scale = min(
        target_width / original_width,
        target_height / original_height,
    )

    resized_width = max(
        1,
        min(target_width, round(original_width * scale)),
    )
    resized_height = max(
        1,
        min(target_height, round(original_height * scale)),
    )

    scale_x = resized_width / original_width
    scale_y = resized_height / original_height

    resized_image = image.resize(
        (resized_width, resized_height),
        Image.Resampling.BILINEAR,
    )

    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2

    right = target_width - resized_width - left
    bottom = target_height - resized_height - top

    canvas = Image.new(
        "RGB",
        (target_width, target_height),
        color=(fill_value, fill_value, fill_value),
    )

    canvas.paste(resized_image, (left, top))

    import numpy as np

    image_array = np.asarray(
        canvas,
        dtype=np.float32,
    ).copy()

    image_tensor = (
        torch.from_numpy(image_array)
        .permute(2, 0, 1)
        .contiguous()
        / 255.0
    )

    image_tensor = image_tensor.unsqueeze(0)

    metadata = {
        "original_width": original_width,
        "original_height": original_height,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
    }

    return image_tensor, metadata


def restore_boxes(boxes, metadata):
    """
    将 Letterbox 坐标还原为原始图片坐标。
    """
    if boxes.numel() == 0:
        return boxes

    boxes = boxes.clone()

    boxes[:, 0] = (
        boxes[:, 0] - metadata["left"]
    ) / metadata["scale_x"]

    boxes[:, 2] = (
        boxes[:, 2] - metadata["left"]
    ) / metadata["scale_x"]

    boxes[:, 1] = (
        boxes[:, 1] - metadata["top"]
    ) / metadata["scale_y"]

    boxes[:, 3] = (
        boxes[:, 3] - metadata["top"]
    ) / metadata["scale_y"]

    boxes[:, 0::2] = boxes[:, 0::2].clamp(
        0,
        metadata["original_width"],
    )

    boxes[:, 1::2] = boxes[:, 1::2].clamp(
        0,
        metadata["original_height"],
    )

    return boxes


def draw_detections(image, boxes, scores):
    """
    绘制检测框和置信度。
    """
    image = image.copy()
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            size=max(12, image.width // 60),
        )
    except OSError:
        font = ImageFont.load_default()

    line_width = max(2, image.width // 400)

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(float, box.tolist())
        score = float(score)

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=(255, 0, 0),
            width=line_width,
        )

        label = f"Face {score:.3f}"

        text_bbox = draw.textbbox(
            (x1, y1),
            label,
            font=font,
        )

        text_height = text_bbox[3] - text_bbox[1]

        text_y = max(0, y1 - text_height - 4)

        draw.rectangle(
            (
                x1,
                text_y,
                text_bbox[2] + 3,
                text_y + text_height + 4,
            ),
            fill=(255, 0, 0),
        )

        draw.text(
            (x1 + 2, text_y + 1),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return image


def load_model(config, checkpoint_path, device):
    """
    构建模型并加载 checkpoint。
    """
    model = FaceDetector(
        num_classes=config.num_classes,
        backbone_channels=config.backbone_channels,
        fpn_channels=config.fpn_channels,
        tower_depth=config.tower_depth,
        blocks_per_stage=config.blocks_per_stage,
    ).to(device)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"模型权重不存在：{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint 中不存在 model_state_dict"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    print(f"模型加载成功：{checkpoint_path}")
    print(f"Checkpoint Epoch：{checkpoint.get('epoch', '未知')}")
    print(f"Best Val Loss：{checkpoint.get('best_val_loss', '未知')}")

    return model


def run_inference(
    image_path,
    output_path=None,
    checkpoint_path="checkpoints/best.pth",
):
    """
    执行单张图片的人脸检测。
    """
    config = load_config()

    device = torch.device(
        config.device
        if config.device != "cuda" or torch.cuda.is_available()
        else "cpu"
    )

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"输入图片不存在：{image_path}"
        )

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_absolute():
        from configs.config_loader import PROJECT_ROOT
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    model = load_model(
        config,
        checkpoint_path,
        device,
    )

    postprocessor = DetectionPostProcessor(
        strides=config.strides,
        score_threshold=config.confidence_threshold,
        nms_threshold=config.nms_threshold,
        pre_nms_topk=config.topk_candidates,
        max_detections=config.max_detections,
    ).to(device)

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    image_tensor, metadata = preprocess_image(
        image,
        config.image_size,
    )

    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        outputs = model(image_tensor)

        predictions = outputs["predictions"]

        # 后处理阶段的坐标仍然属于 Letterbox 图片。
        results = postprocessor(
            predictions=predictions,
            image_sizes=[
                (config.image_size, config.image_size)
            ],
        )

    result = results[0]

    boxes = result["boxes"]
    scores = result["scores"]

    # 将检测框从 Letterbox 坐标还原到原始图片。
    boxes = restore_boxes(
        boxes,
        metadata,
    )

    # 绘制检测结果。
    result_image = draw_detections(
        image,
        boxes.cpu(),
        scores.cpu(),
    )

    if output_path is None:
        output_dir = Path("outputs/predictions")
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir
            / f"{image_path.stem}_pred.jpg"
        )
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    result_image.save(output_path, quality=95)

    print("\n========== 检测结果 ==========")
    print(f"输入图片：{image_path}")
    print(f"原始尺寸：{image.size}")
    print(f"检测数量：{len(boxes)}")
    print(f"输出图片：{output_path.resolve()}")

    for index, (box, score) in enumerate(
        zip(boxes.cpu().tolist(), scores.cpu().tolist()),
        start=1,
    ):
        print(
            f"Face {index}: "
            f"Box={tuple(round(v, 2) for v in box)}, "
            f"Score={score:.4f}"
        )

    return result_image, boxes, scores


def main():
    parser = argparse.ArgumentParser(
        description="基于自定义 FCOS 人脸检测模型的推理程序"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="输入图片路径",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="检测结果保存路径",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pth",
        help="模型权重路径",
    )

    args = parser.parse_args()

    run_inference(
        image_path=args.image,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
