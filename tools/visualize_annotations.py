# 标注可视化

import json
import random
from pathlib import Path

import cv2


ROOT = Path("data/raw/WIDER_FACE")
ANNOTATIONS = Path("data/annotations")

OUTPUT = Path("results/annotation_preview")
OUTPUT.mkdir(parents=True, exist_ok=True)

def load_records(split="train"):
    path = ANNOTATIONS / f"{split}.jsonl"

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def visualize(split="train", count=20):
    records = load_records(split)

    if not records:
        raise RuntimeError("没有找到标注记录")

    selected = random.sample(
        records,
        min(count, len(records))
    )

    image_dir = (
        ROOT / ("WIDER_train" if split == "train" else "WIDER_val")
        / "images"
    )

    for index, record in enumerate(selected):

        image_path = image_dir / record["image"]

        image = cv2.imread(str(image_path))

        if image is None:
            print("Failed to read:", image_path)
            continue

        for face in record["boxes"]:
            x1, y1, x2, y2 = face["bbox"]

            x1, y1 = int(x1), int(y1)
            x2, y2 = int(x2), int(y2)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        cv2.putText(
            image,
            f"Faces: {record['num_faces']}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        output_path = OUTPUT / f"{split}_{index}.jpg"

        cv2.imwrite(str(output_path), image)

    print(f"Saved previews to: {OUTPUT}")


if __name__ == "__main__":
    random.seed(42)
    visualize("train", 20)
    visualize("val", 10)
