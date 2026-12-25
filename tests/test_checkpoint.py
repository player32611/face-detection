
from pathlib import Path

import torch


def inspect_checkpoint(path: str):
    checkpoint_path = Path(path)

    print(f"\n检查文件：{checkpoint_path}")

    if not checkpoint_path.exists():
        print("文件不存在！")
        return

    print(f"文件大小：{checkpoint_path.stat().st_size / 1024 / 1024:.2f} MB")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    print(f"保存 Epoch：{checkpoint.get('epoch')}")
    print(f"Best Val Loss：{checkpoint.get('best_val_loss')}")
    print(f"包含字段：{list(checkpoint.keys())}")

    model_state = checkpoint.get("model_state_dict")

    if model_state is None:
        print("未找到 model_state_dict，请检查保存格式。")
        return

    print(f"模型参数张量数量：{len(model_state)}")

    total_params = sum(
        tensor.numel()
        for tensor in model_state.values()
        if isinstance(tensor, torch.Tensor)
    )

    print(f"模型参数总量：{total_params:,}")
    print("Checkpoint 内容检查通过！")


if __name__ == "__main__":
    inspect_checkpoint("checkpoints/best.pth")
    inspect_checkpoint("checkpoints/latest.pth")
