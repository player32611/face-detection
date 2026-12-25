
from configs.config_loader import load_config


def main():
    config = load_config()

    print("配置文件加载成功！")
    print()

    print("项目名称:", config.project_name)
    print("随机种子:", config.seed)

    print("训练图片尺寸:", config.image_size)
    print("训练集标注:", config.train_annotation)
    print("验证集标注:", config.val_annotation)

    print("Backbone 通道:", config.backbone_channels)
    print("FPN 通道:", config.fpn_channels)
    print("检测层步长:", config.strides)

    print("训练设备:", config.device)
    print("Batch Size:", config.batch_size)
    print("梯度累积:", config.accumulation_steps)
    print("训练轮数:", config.epochs)
    print("Scheduler 计划轮数:", config.scheduler_epochs)
    print("学习率:", config.lr)
    print("混合精度:", config.use_amp)

    print()
    print("配置文件测试通过！")


if __name__ == "__main__":
    main()
