# 训练日志工具

import logging
import os

def create_logger(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("face_detection")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # 避免重复添加 Handler
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        os.path.join(log_dir, "train.log"),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
