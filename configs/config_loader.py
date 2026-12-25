
from pathlib import Path
from types import SimpleNamespace

import yaml


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 默认 YAML 配置文件
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def _resolve_path(path: str) -> str:
    """将相对项目根目录的路径转换为绝对路径。"""
    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return str(path.resolve())


def load_config(config_path=None):
    """
    加载 YAML 配置，并转换为训练代码使用的配置对象。

    Args:
        config_path: YAML 文件路径，不传时使用 configs/config.yaml。

    Returns:
        SimpleNamespace: 扁平化后的配置对象。
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    else:
        config_path = Path(config_path)

        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(
            f"配置文件不存在: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict):
        raise ValueError("YAML 配置文件必须是字典结构。")

    project = raw_config.get("project", {})
    data = raw_config.get("data", {})
    model = raw_config.get("model", {})
    training = raw_config.get("training", {})
    inference = raw_config.get("inference", {})

    # 必需配置检查
    required_sections = {
        "project": project,
        "data": data,
        "model": model,
        "training": training,
        "inference": inference,
    }

    for section_name, section in required_sections.items():
        if not isinstance(section, dict):
            raise ValueError(
                f"配置节 {section_name} 必须是字典结构。"
            )

    # 数据集路径
    train_annotation = _resolve_path(
        data["train_annotation"]
    )
    val_annotation = _resolve_path(
        data["val_annotation"]
    )
    train_image_root = _resolve_path(
        data["train_image_root"]
    )
    val_image_root = _resolve_path(
        data["val_image_root"]
    )

    # 模型参数
    backbone_channels = tuple(
        model.get("backbone_channels", [32, 64, 128, 256])
    )
    strides = tuple(
        model.get("strides", [8, 16, 32])
    )

    # 当前 Backbone 需要四个通道配置值，
    # FPN 和检测头使用三个输出层。
    if len(backbone_channels) != 4:
        raise ValueError(
            "backbone_channels 必须包含四个元素，"
            "例如 [32, 64, 128, 256]。"
        )

    if len(strides) != 3:
        raise ValueError(
            "strides 必须包含三个元素，例如 [8, 16, 32]。"
        )

    # 训练参数
    batch_size = int(training.get("batch_size", 1))
    accumulation_steps = int(
        training.get("accumulation_steps", 1)
    )
    epochs = int(training.get("epochs", 50))
    scheduler_epochs = int(
        training.get("scheduler_epochs", epochs)
    )

    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0。")

    if accumulation_steps <= 0:
        raise ValueError("accumulation_steps 必须大于 0。")

    if epochs <= 0:
        raise ValueError("epochs 必须大于 0。")

    if scheduler_epochs <= 0:
        raise ValueError("scheduler_epochs 必须大于 0。")

    checkpoint_dir = _resolve_path(
        training.get("checkpoint_dir", "checkpoints")
    )
    log_dir = _resolve_path(
        training.get("log_dir", "logs")
    )

    resume = training.get("resume", "")
    if resume:
        resume = _resolve_path(resume)

    # 扁平化配置，兼容原 train.py 的使用方式
    config = SimpleNamespace(
        # 项目信息
        project_name=project.get("name", "face-detection"),
        seed=int(project.get("seed", 42)),

        # 数据集
        dataset=data.get("dataset", "WIDER_FACE"),
        image_size=int(data.get("image_size", 320)),
        num_classes=int(data.get("num_classes", 1)),

        train_annotation=train_annotation,
        val_annotation=val_annotation,
        train_image_root=train_image_root,
        val_image_root=val_image_root,

        # 模型
        model_name=model.get("name", "custom_face_detector"),
        pretrained=bool(model.get("pretrained", False)),
        backbone_channels=backbone_channels,
        fpn_channels=int(model.get("fpn_channels", 128)),
        tower_depth=int(model.get("tower_depth", 2)),
        blocks_per_stage=int(model.get("blocks_per_stage", 1)),
        strides=strides,

        # 训练
        device=training.get("device", "cuda"),
        batch_size=batch_size,
        accumulation_steps=accumulation_steps,
        epochs=epochs,
        scheduler_epochs=scheduler_epochs,

        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
        min_lr=float(training.get("min_learning_rate", 1e-6)),

        num_workers=int(training.get("num_workers", 0)),
        pin_memory=bool(training.get("pin_memory", True)),
        use_amp=bool(training.get("mixed_precision", False)),
        max_grad_norm=float(training.get("max_grad_norm", 5.0)),

        log_interval=int(training.get("log_interval", 50)),
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        resume=resume,

        # 推理
        confidence_threshold=float(
            inference.get("confidence_threshold", 0.3)
        ),
        nms_threshold=float(
            inference.get("nms_threshold", 0.5)
        ),
        max_detections=int(
            inference.get("max_detections", 300)
        ),
        topk_candidates=int(
            inference.get("topk_candidates", 1000)
        ),
    )

    return config

