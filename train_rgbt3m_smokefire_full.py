"""RGBT-3M Smoke（烟雾）+ Fire（火源）双类别首轮正式训练。

用法：python train_rgbt3m_smokefire_full.py --data /path/to/rgbt3m_smokefire.yaml
本文件只负责完整训练；本机小样本检查见 train_rgbt3m_smokefire.py。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parent
# Ultralytics 配置文件放在实验目录，避免写到用户主目录。
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO / "runs/.ultralytics"))

from ultralytics import YOLO  # noqa: E402


MODEL = REPO / "ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion.yaml"
DEFAULT_DATA = REPO.parent / "datasets/RGBT-3M-SmokeFire-v1/rgbt3m_smokefire.yaml"
DEFAULT_PROJECT = REPO / "runs/RGBT-3M-SmokeFire"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="双类别数据 YAML；服务器上请指定服务器路径")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="训练结果保存目录")
    parser.add_argument("--device", default="0", help="GPU 编号，例如 0")
    args = parser.parse_args()

    data_file = args.data.expanduser().resolve()
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)
    if not data_file.is_file():
        raise FileNotFoundError(f"数据配置不存在：{data_file}；服务器上请使用 --data 指定路径")

    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    if config.get("nc") != 2 or config.get("names") != ["smoke", "fire"]:
        raise ValueError("数据配置必须是 nc=2、names=[smoke, fire]")
    # 提前检查服务器的数据根目录，避免用 Windows 路径启动后才发现路径不通。
    root = Path(config.get("path", data_file.parent))
    if not root.is_absolute():
        root = data_file.parent / root
    for split in ("train", "val"):
        location = Path(config[split])
        image_dir = location if location.is_absolute() else root / location
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{split} 图像目录不存在：{image_dir}；请检查数据 YAML 中的 path")

    model = YOLO(str(MODEL))  # 结构文件；首轮从随机权重开始，不加载 COCO 权重。
    model.train(
        data=str(data_file),
        use_simotm="RGBT", channels=4, pairs_rgb_ir=["images", "image"],
        # 200 轮参考 RGBT-3M 原论文；batch 16 参考框架论文的通用设置。
        # nbs=64 使 batch 16 在本仓库中约每 4 个小批次更新一次权重。
        imgsz=640, epochs=200, batch=16, nbs=64,
        optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        warmup_epochs=3.0, cos_lr=False,
        mosaic=1.0, close_mosaic=10, mixup=0.0, fliplr=0.5,
        pretrained=False, amp=True, workers=4, cache=False,
        seed=0, deterministic=True, patience=0,
        # 原目录名为 test，但原论文称该划分为 validation；没有额外的独立测试集。
        val=True, plots=True, save=True, save_period=20,
        device=args.device, project=str(args.project.expanduser().resolve()),
        name="baseline_midfusion4c_scratch_e200_b16_s0", exist_ok=False,
    )


if __name__ == "__main__":
    main()
