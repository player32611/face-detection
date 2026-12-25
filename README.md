# Face Detection · 轻量级人脸检测

基于 PyTorch 实现的轻量级人脸检测系统，采用**自定义 CNN 主干网络 + 特征金字塔网络（FPN）+ FCOS 无锚框检测思想**，在 WIDER FACE 数据集上完成训练与评估。

> 仓库地址：https://github.com/player32611/face-detection

## 简介

本项目针对复杂场景下人脸目标尺度变化大、分布密集、遮挡严重等难点，设计并实现了一个端到端的人脸检测模型：

- **Backbone**：自定义 CNN（Stem + 四个 Stage），通道配置 `[32, 64, 128, 256]`，采用 `ConvBNAct`（卷积 + 批归一化 + SiLU）与残差模块。
- **Neck**：特征金字塔网络（FPN），输出 P3 / P4 / P5 三个尺度（步长 8 / 16 / 32），实现多尺度特征融合。
- **Head**：FCOS 风格无锚框检测头，包含分类、边界框回归（LTRB 距离，Softplus 激活）与中心度三个分支。
- **训练**：Focal Loss（分类）+ GIoU Loss（回归）+ BCE（中心度）联合损失；支持 Ignore Region 处理无效标注、梯度累积、混合精度与余弦退火学习率。
- **数据增强**：随机水平翻转、颜色抖动、多尺度随机裁剪，有效缓解过拟合。

## 项目结构

```
face-detection/
├── configs/          # 配置（config.yaml + config_loader.py）
├── datasets/         # 数据加载（WIDER FACE 解析、letterbox、collate）
├── models/           # 模型（backbone / fpn / head / detector / assigner / loss / postprocess 等）
├── training/         # 训练工具（目标构建、日志）
├── tests/            # 单元测试（pytest）
├── tools/            # 工具脚本（评估、标注转换、数据统计、可视化等）
├── train.py          # 训练入口
├── inference.py      # 单图推理入口
├── conftest.py       # pytest 配置
├── requirements.txt  # 依赖
└── README.md
```

## 环境依赖

- Python 3.10+
- PyTorch（CUDA 版本按需安装）

```bash
pip install -r requirements.txt
```

## 数据准备

1. 下载 [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) 数据集（WIDER_train / WIDER_val 图像及 `wider_face_split` 标注），解压到 `data/raw/WIDER_FACE/`：

```
data/raw/WIDER_FACE/
├── WIDER_train/images/
├── WIDER_val/images/
└── wider_face_split/
    ├── wider_face_train_bbx_gt.txt
    └── wider_face_val_bbx_gt.txt
```

2. 将原始标注转换为 JSONL：

```bash
python tools/convert_annotations.py
```

3. 检查数据集完整性：

```bash
python tools/check_dataset.py
```

## 训练

```bash
python train.py
```

训练参数集中在 [`configs/config.yaml`](configs/config.yaml)：输入尺寸 320×320、批次大小 1 + 4 步梯度累积、AdamW 优化器、初始学习率 1e-4、余弦退火、共 20 个 Epoch。训练日志写入 `logs/`，模型权重保存至 `checkpoints/`（`best.pth` / `latest.pth`）。

## 评估

在 WIDER FACE 验证集上计算 AP@IoU=0.5（按官方规则划分 Easy / Medium / Hard）：

```bash
python tools/evaluate.py --checkpoint checkpoints/best.pth --device cuda
```

## 推理

对单张图片进行人脸检测并可视化：

```bash
python inference.py --image path/to/image.jpg --checkpoint checkpoints/best.pth
```

检测结果图保存至 `outputs/predictions/`。

## 实验结果

| 难度 | AP@IoU=0.5 |
|------|-----------|
| Easy | 0.6507 |
| Medium | 0.1863 |
| Hard | 0.0197 |
| **Mean** | **0.2856** |

最佳验证损失 1.1479（第 15 轮）；引入数据增强后，模型由显著过拟合（验证损失 1.19 → 2.20）转为稳定收敛（验证损失 1.73 → 1.15），Mean AP 由 0.18 提升至 0.29。

## 测试

```bash
pytest
```

## License

MIT
