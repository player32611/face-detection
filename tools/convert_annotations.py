# 标注解析

import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

ROOT = Path("data/raw/WIDER_FACE")
OUTPUT = Path("data/annotations")

SPLITS = {
    "train": {
        "image_dir": ROOT / "WIDER_train" / "images",
        "annotation": (
            ROOT / "wider_face_split"
            / "wider_face_train_bbx_gt.txt"
        ),
    },
    "val": {
        "image_dir": ROOT / "WIDER_val" / "images",
        "annotation": (
            ROOT / "wider_face_split"
            / "wider_face_val_bbx_gt.txt"
        ),
    },
}


def parse_annotation_file(annotation_path: Path):
    """
    解析 WIDER FACE 原始标注文件。

    兼容：
    1. 普通图片记录
    2. 零人脸图片
    3. 零人脸图片后存在全零占位行
    4. 图片记录之间存在空行

    保留所有正常的人脸标注属性。
    """

    lines = annotation_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    records = []
    index = 0
    total_lines = len(lines)

    def skip_empty_lines(pos):
        while pos < total_lines and not lines[pos].strip():
            pos += 1
        return pos

    def is_image_path(line):
        """
        判断一行是否为图片路径。
        WIDER FACE 图片路径通常以数字编号目录开头，
        并以图片扩展名结尾。
        """
        value = line.strip().replace("\\", "/").lower()

        return (
            value.endswith((".jpg", ".jpeg", ".png"))
            and "/" in value
        )

    while index < total_lines:

        index = skip_empty_lines(index)

        if index >= total_lines:
            break

        # 读取图片路径
        image_name = lines[index].strip()
        image_line = index + 1
        index += 1

        if not is_image_path(image_name):
            raise ValueError(
                f"预期图片路径，但读取到其他内容："
                f"第 {image_line} 行，内容={image_name!r}"
            )

        index = skip_empty_lines(index)

        if index >= total_lines:
            raise ValueError(
                f"图片缺少人脸数量：{image_name}"
            )

        # 读取人脸数量
        count_text = lines[index].strip()
        count_line = index + 1
        index += 1

        try:
            face_count = int(count_text)
        except ValueError:
            raise ValueError(
                f"人脸数量格式错误：图片={image_name}，"
                f"第 {count_line} 行，内容={count_text!r}"
            ) from None

        if face_count < 0:
            raise ValueError(
                f"人脸数量不能小于 0：{image_name}"
            )

        boxes = []

        # 读取人脸标注
        for face_index in range(face_count):

            index = skip_empty_lines(index)

            if index >= total_lines:
                raise ValueError(
                    f"标注文件提前结束：{image_name}，"
                    f"预期 {face_count} 个标注，"
                    f"实际读取 {face_index} 个"
                )

            values = lines[index].strip().split()
            annotation_line = index + 1
            index += 1

            if len(values) < 4:
                raise ValueError(
                    f"标注字段不足：{image_name}，"
                    f"第 {annotation_line} 行，内容={values}"
                )

            try:
                numbers = [float(v) for v in values]
            except ValueError:
                raise ValueError(
                    f"标注包含非数字字段：{image_name}，"
                    f"第 {annotation_line} 行，内容={values}"
                ) from None

            x, y, w, h = numbers[:4]

            if w <= 0 or h <= 0:
                continue

            boxes.append({
                "bbox_xywh": [x, y, w, h],
                "attributes": numbers[4:]
            })

        # 零人脸记录可能带有一行全零占位标注
        if face_count == 0:
            index = skip_empty_lines(index)

            if index < total_lines:
                values = lines[index].strip().split()

                is_zero_placeholder = False

                if len(values) >= 4:
                    try:
                        numbers = [float(v) for v in values]
                        is_zero_placeholder = (
                            all(v == 0 for v in numbers)
                        )
                    except ValueError:
                        pass

                if is_zero_placeholder:
                    index += 1

        records.append({
            "image": image_name.replace("\\", "/"),
            "boxes": boxes
        })

    return records


def convert_split(split: str):
    config = SPLITS[split]

    image_dir = config["image_dir"]
    annotation_path = config["annotation"]

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    if not annotation_path.exists():
        raise FileNotFoundError(annotation_path)

    records = parse_annotation_file(annotation_path)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT / f"{split}.jsonl"

    valid_images = 0
    invalid_images = 0
    total_faces = 0

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as output:

        for record in tqdm(records, desc=f"Convert {split}"):

            image_path = image_dir / record["image"]

            if not image_path.exists():
                invalid_images += 1
                continue

            try:
                with Image.open(image_path) as image:
                    width, height = image.size
            except Exception:
                invalid_images += 1
                continue

            boxes = []

            for face in record["boxes"]:
                x, y, w, h = face["bbox_xywh"]

                # 转换为 xyxy
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(width), x + w)
                y2 = min(float(height), y + h)

                # 过滤裁剪后无效的边界框
                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append({
                    "bbox": [
                        x1, y1, x2, y2
                    ],
                    "attributes": face["attributes"]
                })

            item = {
                "image": record["image"],
                "width": width,
                "height": height,
                "boxes": boxes,
                "num_faces": len(boxes)
            }

            output.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                ) + "\n"
            )

            valid_images += 1
            total_faces += len(boxes)

    print(f"\nSplit: {split}")
    print(f"Valid images: {valid_images}")
    print(f"Invalid images: {invalid_images}")
    print(f"Total faces: {total_faces}")
    print(f"Output: {output_path}")

if __name__ == "__main__":
    convert_split("train")
    convert_split("val")
