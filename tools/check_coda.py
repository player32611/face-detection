# check_cuda.py

import torch

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA 不可用，请检查 NVIDIA 驱动和 PyTorch 安装")

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("Total memory:", round(
    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
), "GB")

x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)
z = x @ y

torch.cuda.synchronize()

print("GPU calculation successful:", z.shape)
print("Allocated memory:", round(
    torch.cuda.memory_allocated(0) / 1024**2, 2
), "MB")