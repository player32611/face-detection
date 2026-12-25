# WIDER FACE 验证集 mAP 评估脚本
#
# 用法（在项目根目录执行）：
#   python tools/evaluate.py                          # 使用 checkpoints/best.pth 评估完整 val 集
#   python tools/evaluate.py --checkpoint checkpoints/best.pth --limit 100
#   python tools/evaluate.py --limit 0                 # 0 表示评估全部图片
#
# 评估协议：
#   1. IoU 阈值 0.5。
#   2. 按 WIDER FACE 官方规则将 GT 划分为 easy / medium / hard 三个难度，
#      并单独计算每个难度的 AP（三者互相独立）。
#   3. invalid=1 的人脸作为 "do not care"（忽略）：命中的预测既不记为 TP 也不记为 FP。
#   4. 每张图片内按分数从高到低贪心匹配，每个 GT 最多被匹配一次。
#   5. AP 使用 VOC 2010+ 全点插值。

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# 保证无论从何处调用，都能导入项目模块
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config_loader import load_config
from datasets.widerface import WiderFaceDataset
from models.detector import FaceDetector
from models.postprocess import DetectionPostProcessor


def build_model(config, checkpoint_path, device):
    """按配置构建模型并从 checkpoint 恢复权重。"""
    model = FaceDetector(
        num_classes=config.num_classes,
        backbone_channels=config.backbone_channels,
        fpn_channels=config.fpn_channels,
        tower_depth=config.tower_depth,
        blocks_per_stage=config.blocks_per_stage,
    )

    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"checkpoint 不存在：{checkpoint_path}")

    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(state["model_state_dict"], strict=True)

    return model.to(device).eval()


def classify_difficulty(attributes):
    """
    按 WIDER FACE 官方规则划分难度。

    attributes 顺序为 [blur, expression, illumination, invalid, occlusion, pose]。
    """
    blur, expression, illumination, invalid, occlusion, pose = (
        int(v) for v in attributes
    )

    if invalid == 1:
        return "ignore"

    if occlusion == 0 and pose == 0:
        if blur == 0 and expression == 0 and illumination == 0:
            return "easy"
        return "medium"

    return "hard"


def box_iou(box1, box2):
    """两个 XYXY 框的 IoU。"""
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    if iw <= 0 or ih <= 0:
        return 0.0

    inter = iw * ih
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter

    return inter / union if union > 0 else 0.0


def voc_ap(recall, precision):
    """VOC 2010+ 全点插值 AP。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    ap = 0.0
    for i in range(mpre.size - 1):
        if mrec[i + 1] != mrec[i]:
            ap += (mrec[i + 1] - mrec[i]) * mpre[i + 1]

    return ap


def compute_ap(score_tp_pairs, num_gt):
    """
    由 (score, is_tp) 列表计算 AP@IoU=0.5。
    """
    if num_gt == 0 or len(score_tp_pairs) == 0:
        return 0.0

    score_tp_pairs.sort(key=lambda x: x[0], reverse=True)

    tp = np.cumsum(
        [1 if t else 0 for _, t in score_tp_pairs],
        dtype=np.float64,
    )
    fp = np.cumsum(
        [0 if t else 1 for _, t in score_tp_pairs],
        dtype=np.float64,
    )

    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1e-12)

    return voc_ap(recall, precision)


def evaluate(config, checkpoint_path, limit=None, device=None):
    device = torch.device(device) if device is not None else torch.device(config.device)

    model = build_model(config, checkpoint_path, device)

    # 复用训练时的 letterbox 预处理逻辑
    dataset = WiderFaceDataset(
        annotation_file=config.val_annotation,
        image_root=config.val_image_root,
        image_size=config.image_size,
    )

    postprocessor = DetectionPostProcessor(
        strides=config.strides,
        score_threshold=0.01,
        nms_threshold=config.nms_threshold,
        pre_nms_topk=config.topk_candidates,
        max_detections=1000,
    )

    records = dataset.samples
    if limit is not None and limit > 0:
        records = records[:limit]

    print(f"评估图片数：{len(records)}")

    preds = {"easy": [], "medium": [], "hard": []}
    num_gt = {"easy": 0, "medium": 0, "hard": 0}

    for idx, record in enumerate(records):
        image_path = dataset.image_root / record["image"]

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image_tensor, _, (scale_x, scale_y), (left, top, _, _) = (
            dataset._letterbox(image, torch.zeros(0, 4))
        )

        image_batch = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_batch)
            predictions = output["predictions"]

        results = postprocessor(
            predictions,
            image_sizes=[(config.image_size, config.image_size)],
        )

        result = results[0]
        boxes_320 = result["boxes"].cpu().numpy()
        scores = result["scores"].cpu().numpy()

        # 映射回原始图像坐标
        if boxes_320.shape[0] > 0:
            width = record["width"]
            height = record["height"]

            boxes_orig = boxes_320.copy()
            boxes_orig[:, 0] = (boxes_320[:, 0] - left) / scale_x
            boxes_orig[:, 1] = (boxes_320[:, 1] - top) / scale_y
            boxes_orig[:, 2] = (boxes_320[:, 2] - left) / scale_x
            boxes_orig[:, 3] = (boxes_320[:, 3] - top) / scale_y

            boxes_orig[:, 0] = np.clip(boxes_orig[:, 0], 0, width)
            boxes_orig[:, 1] = np.clip(boxes_orig[:, 1], 0, height)
            boxes_orig[:, 2] = np.clip(boxes_orig[:, 2], 0, width)
            boxes_orig[:, 3] = np.clip(boxes_orig[:, 3], 0, height)
        else:
            boxes_orig = boxes_320

        # 组织 GT 与 ignore
        gt_by_diff = {"easy": [], "medium": [], "hard": [], "ignore": []}
        for face in record["boxes"]:
            diff = classify_difficulty(face["attributes"])
            gt_by_diff[diff].append(face["bbox"])

        ignore_boxes = gt_by_diff["ignore"]

        for diff in ("easy", "medium", "hard"):
            num_gt[diff] += len(gt_by_diff[diff])

        # 逐难度独立贪心匹配
        order = (
            np.argsort(-scores) if scores.size > 0 else np.array([], dtype=int)
        )

        for diff in ("easy", "medium", "hard"):
            gts = gt_by_diff[diff]
            if not gts:
                continue

            matched = [False] * len(gts)

            for i in order:
                s = float(scores[i])
                b = boxes_orig[i]

                best_ignore_iou = 0.0
                for ig in ignore_boxes:
                    iou = box_iou(b, ig)
                    if iou > best_ignore_iou:
                        best_ignore_iou = iou

                best_iou = 0.0
                best_j = -1
                for j, gt in enumerate(gts):
                    iou = box_iou(b, gt)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j

                # 命中 ignore 框：中性，不计入 TP/FP
                if best_ignore_iou >= 0.5 and best_ignore_iou > best_iou:
                    continue

                if best_iou >= 0.5 and not matched[best_j]:
                    matched[best_j] = True
                    preds[diff].append((s, True))
                else:
                    preds[diff].append((s, False))

        if (idx + 1) % 200 == 0:
            print(f"  已处理 {idx + 1}/{len(records)}")

    print("\n" + "=" * 46)
    print("AP@IoU=0.5")
    print("=" * 46)

    aps = {}
    for diff in ("easy", "medium", "hard"):
        ap = compute_ap(preds[diff], num_gt[diff])
        aps[diff] = ap
        print(f"  {diff:6s}: {ap:.4f}   (GT={num_gt[diff]})")

    mean_ap = sum(aps.values()) / len(aps) if aps else 0.0
    print("-" * 46)
    print(f"  Mean  : {mean_ap:.4f}")

    return aps


def main():
    parser = argparse.ArgumentParser(description="WIDER FACE mAP 评估")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pth",
        help="checkpoint 路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅评估前 N 张图片（0 表示全部）",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = load_config()

    device = torch.device(args.device or config.device)

    limit = args.limit if args.limit > 0 else None

    evaluate(config, args.checkpoint, limit=limit, device=device)


if __name__ == "__main__":
    main()
