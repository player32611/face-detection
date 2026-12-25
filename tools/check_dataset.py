# 检查数据集是否完整

from pathlib import Path

ROOT = Path("data/raw/WIDER_FACE")

required = [
    ROOT / "WIDER_train" / "images",
    ROOT / "WIDER_val" / "images",
    ROOT / "wider_face_split" / "wider_face_train_bbx_gt.txt",
    ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt",
]

for path in required:
    print(
        "[OK]" if path.exists() else "[MISSING]",
        path
    )

if not all(path.exists() for path in required):
    raise FileNotFoundError("数据集目录不完整，请检查解压位置")

print("Dataset structure check passed.")