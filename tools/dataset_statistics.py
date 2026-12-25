# 统计数据集

import json
from pathlib import Path

from collections import Counter


ANNOTATION_DIR = Path("data/annotations")


def analyze(split):
    path = ANNOTATION_DIR / f"{split}.jsonl"

    image_count = 0
    face_count = 0
    empty_count = 0

    face_distribution = Counter()

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)

            image_count += 1
            count = item["num_faces"]

            face_count += count
            face_distribution[count] += 1

            if count == 0:
                empty_count += 1

    print(f"\n===== {split.upper()} =====")
    print("Images:", image_count)
    print("Faces:", face_count)
    print("Images without faces:", empty_count)

    print("Average faces per image:",
          round(face_count / max(image_count, 1), 2))

    print("Face count distribution:")

    for count, number in face_distribution.most_common(10):
        print(f"{count} faces: {number} images")


if __name__ == "__main__":
    analyze("train")
    analyze("val")