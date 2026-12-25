
import json
import random
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


class WiderFaceDataset(Dataset):
    """
    WIDER FACE 人脸检测数据集。

    读取第一阶段生成的 JSONL 标注文件。

    支持：
        1. 读取 train.jsonl / val.jsonl。
        2. 加载 RGB 图片。
        3. 读取 XYXY 人脸框。
        4. Letterbox 缩放到指定输入尺寸。
        5. 同步变换人脸框坐标。
        6. 返回 PyTorch Tensor。

    返回格式：
        {
            "image": Tensor [3, H, W],
            "boxes": Tensor [N, 4],
            "attributes": Tensor [N, 6],
            "image_id": str,
            "original_size": (height, width),
            "scale": (scale_x, scale_y),
            "padding": (left, top, right, bottom),
        }
    """

    ATTRIBUTE_NAMES = (
        "blur",
        "expression",
        "illumination",
        "invalid",
        "occlusion",
        "pose",
    )

    def __init__(
        self,
        annotation_file: Union[str, Path],
        image_root: Union[str, Path],
        image_size: Union[int, Tuple[int, int]] = 320,
        fill_value: int = 114,
        augment: bool = False,
    ):
        super().__init__()

        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root)

        if isinstance(image_size, int):
            image_size = (image_size, image_size)

        if (
            not isinstance(image_size, (tuple, list))
            or len(image_size) != 2
        ):
            raise ValueError(
                "image_size 必须是整数或 (height, width)"
            )

        self.image_height = int(image_size[0])
        self.image_width = int(image_size[1])

        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError("image_size 必须是正整数")

        if not 0 <= fill_value <= 255:
            raise ValueError("fill_value 必须在 [0, 255] 范围内")

        if not self.annotation_file.is_file():
            raise FileNotFoundError(
                f"标注文件不存在：{self.annotation_file}"
            )

        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"图片目录不存在：{self.image_root}"
            )

        self.fill_value = fill_value
        self.augment = augment
        self.samples = []

        self._load_annotations()

    def _load_annotations(self):
        """
        加载 JSONL 标注文件。
        """
        with self.annotation_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSONL 第 {line_number} 行格式错误：{exc}"
                    ) from exc

                required_keys = {
                    "image",
                    "width",
                    "height",
                    "boxes",
                }

                if not required_keys.issubset(record):
                    raise ValueError(
                        f"JSONL 第 {line_number} 行缺少必要字段"
                    )

                image_path = record["image"]

                if not isinstance(image_path, str) or not image_path:
                    raise ValueError(
                        f"JSONL 第 {line_number} 行 image 字段无效"
                    )

                width = record["width"]
                height = record["height"]

                if (
                    not isinstance(width, int)
                    or not isinstance(height, int)
                    or width <= 0
                    or height <= 0
                ):
                    raise ValueError(
                        f"JSONL 第 {line_number} 行图片尺寸无效"
                    )

                if not isinstance(record["boxes"], list):
                    raise ValueError(
                        f"JSONL 第 {line_number} 行 boxes 必须是列表"
                    )

                self.samples.append(record)

        if len(self.samples) == 0:
            raise ValueError("JSONL 标注文件中没有有效样本")

        print(
            f"加载标注完成：{len(self.samples)} 张图片，"
            f"文件：{self.annotation_file}"
        )

    def __len__(self):
        return len(self.samples)

    def _load_boxes(
        self,
        record: Dict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        读取并检查人脸框及属性。

        返回：
            boxes: [N, 4]
            attributes: [N, 6]
        """
        boxes = []
        attributes = []

        image_width = record["width"]
        image_height = record["height"]

        for index, face in enumerate(record["boxes"]):
            if not isinstance(face, dict) or "bbox" not in face:
                raise ValueError(
                    f"图片 {record['image']} 的第 {index} 个人脸标注无效"
                )

            bbox = face["bbox"]

            if (
                not isinstance(bbox, (list, tuple))
                or len(bbox) != 4
            ):
                raise ValueError(
                    f"图片 {record['image']} 的 bbox 格式错误"
                )

            x1, y1, x2, y2 = map(float, bbox)

            if not np.isfinite([x1, y1, x2, y2]).all():
                raise ValueError(
                    f"图片 {record['image']} 包含非有限坐标"
                )

            # 裁剪到原始图片范围
            x1 = max(0.0, min(x1, float(image_width)))
            y1 = max(0.0, min(y1, float(image_height)))
            x2 = max(0.0, min(x2, float(image_width)))
            y2 = max(0.0, min(y2, float(image_height)))

            # 去除无面积边界框
            if x2 <= x1 or y2 <= y1:
                continue

            face_attributes = face.get(
                "attributes",
                [0, 0, 0, 0, 0, 0],
            )

            if (
                not isinstance(face_attributes, (list, tuple))
                or len(face_attributes) != 6
            ):
                raise ValueError(
                    f"图片 {record['image']} 的 attributes 格式错误"
                )

            boxes.append([x1, y1, x2, y2])
            attributes.append(
                [int(value) for value in face_attributes]
            )

        if len(boxes) == 0:
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0, 6), dtype=torch.int64),
            )

        return (
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(attributes, dtype=torch.int64),
        )

    def _letterbox(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
    ):
        """
        保持宽高比缩放，并填充到固定尺寸。

        返回：
            image_tensor: [3, H, W]
            boxes: [N, 4]
            scale: (scale_x, scale_y)
            padding: (left, top, right, bottom)
        """
        original_width, original_height = image.size

        scale = min(
            self.image_width / original_width,
            self.image_height / original_height,
        )

        resized_width = max(
            1,
            min(
                self.image_width,
                round(original_width * scale),
            ),
        )

        resized_height = max(
            1,
            min(
                self.image_height,
                round(original_height * scale),
            ),
        )

        scale_x = resized_width / original_width
        scale_y = resized_height / original_height

        resized_image = image.resize(
            (resized_width, resized_height),
            Image.Resampling.BILINEAR,
        )

        left = (self.image_width - resized_width) // 2
        top = (self.image_height - resized_height) // 2

        right = self.image_width - resized_width - left
        bottom = self.image_height - resized_height - top

        canvas = Image.new(
            "RGB",
            (self.image_width, self.image_height),
            color=(
                self.fill_value,
                self.fill_value,
                self.fill_value,
            ),
        )

        canvas.paste(
            resized_image,
            (left, top),
        )

        # 同步变换 bbox 坐标
        if boxes.numel() > 0:
            boxes = boxes.clone()

            boxes[:, 0] = boxes[:, 0] * scale_x + left
            boxes[:, 2] = boxes[:, 2] * scale_x + left

            boxes[:, 1] = boxes[:, 1] * scale_y + top
            boxes[:, 3] = boxes[:, 3] * scale_y + top

        image_array = np.asarray(
            canvas,
            dtype=np.float32,
        ).copy()

        # HWC -> CHW，像素归一化到 [0, 1]
        image_tensor = torch.from_numpy(
            image_array
        ).permute(
            2, 0, 1
        ).contiguous() / 255.0

        return (
            image_tensor,
            boxes,
            (scale_x, scale_y),
            (left, top, right, bottom),
        )

    def _color_jitter(self, image: Image.Image) -> Image.Image:
        """
        随机颜色抖动，增强光照与颜色鲁棒性。
        """
        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(
                random.uniform(0.75, 1.25)
            )

        if random.random() < 0.5:
            image = ImageEnhance.Contrast(image).enhance(
                random.uniform(0.75, 1.25)
            )

        if random.random() < 0.5:
            image = ImageEnhance.Color(image).enhance(
                random.uniform(0.75, 1.25)
            )

        return image

    def _random_crop(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
        attributes: torch.Tensor,
    ) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        """
        多尺度随机裁剪。

        在原始图像上随机裁剪一个子区域（面积比例 [0.3, 1.0]），
        同步裁剪边界框，并丢弃裁剪后过小或完全在裁剪区外的框。
        随后经 letterbox 缩放回固定尺寸，等价于多尺度训练。
        """
        width, height = image.size

        scale_x = random.uniform(0.3, 1.0)
        scale_y = random.uniform(0.3, 1.0)

        crop_width = max(16, int(round(width * scale_x)))
        crop_height = max(16, int(round(height * scale_y)))

        crop_width = min(crop_width, width)
        crop_height = min(crop_height, height)

        left = (
            random.randint(0, width - crop_width)
            if crop_width < width
            else 0
        )

        top = (
            random.randint(0, height - crop_height)
            if crop_height < height
            else 0
        )

        image = image.crop(
            (left, top, left + crop_width, top + crop_height)
        )

        if boxes.numel() > 0:
            boxes = boxes.clone()

            boxes[:, 0] = boxes[:, 0] - left
            boxes[:, 1] = boxes[:, 1] - top
            boxes[:, 2] = boxes[:, 2] - left
            boxes[:, 3] = boxes[:, 3] - top

            boxes[:, 0] = boxes[:, 0].clamp(min=0.0, max=crop_width)
            boxes[:, 1] = boxes[:, 1].clamp(min=0.0, max=crop_height)
            boxes[:, 2] = boxes[:, 2].clamp(min=0.0, max=crop_width)
            boxes[:, 3] = boxes[:, 3].clamp(min=0.0, max=crop_height)

            keep = (
                (boxes[:, 2] - boxes[:, 0]) >= 2.0
            ) & (
                (boxes[:, 3] - boxes[:, 1]) >= 2.0
            )

            boxes = boxes[keep]
            attributes = attributes[keep]

        return image, boxes, attributes

    def _augment(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
        attributes: torch.Tensor,
    ) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        """
        训练数据增强：随机水平翻转、颜色抖动、多尺度随机裁剪。
        """
        width, height = image.size

        # 1. 随机水平翻转（同步翻转框坐标）
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            if boxes.numel() > 0:
                boxes = boxes.clone()

                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()

                boxes[:, 0] = width - x2
                boxes[:, 2] = width - x1

        # 2. 随机颜色抖动
        image = self._color_jitter(image)

        # 3. 多尺度随机裁剪
        image, boxes, attributes = self._random_crop(
            image,
            boxes,
            attributes,
        )

        return image, boxes, attributes

    def __getitem__(self, index: int) -> Dict:
        record = self.samples[index]

        image_path = self.image_root / record["image"]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"图片文件不存在：{image_path}"
            )

        # 读取图片，统一转换为 RGB
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        original_width, original_height = image.size

        if (
            original_width != record["width"]
            or original_height != record["height"]
        ):
            raise ValueError(
                f"图片实际尺寸与 JSONL 不一致：{image_path}，"
                f"实际 {original_width}x{original_height}，"
                f"标注 {record['width']}x{record['height']}"
            )

        boxes, attributes = self._load_boxes(record)

        if self.augment:
            image, boxes, attributes = self._augment(
                image,
                boxes,
                attributes,
            )

        (
            image_tensor,
            boxes,
            scale,
            padding,
        ) = self._letterbox(
            image,
            boxes,
        )

        return {
            "image": image_tensor,
            "boxes": boxes,
            "attributes": attributes,
            "image_id": record["image"],
            "original_size": (
                original_height,
                original_width,
            ),
            "scale": scale,
            "padding": padding,
        }
