"""RGBT-3M 的 Smoke（烟雾）+ Fire（火源）双类别本机流程检查。

使用现有的 rgbt-yolo 虚拟环境运行；脚本自身与当前工作目录无关。
--smoke-check 是「小样本流程检查」，其中 smoke test 的 smoke 指快速检查，
并不是只训练烟雾类别：实际会同时选取烟雾和火源样本。
完整训练使用独立的 train_rgbt3m_smokefire_full.py。

小样本模式仅写入图片路径清单、运行日志和模型权重，不复制或修改原图和标签。
它得到的验证指标只用于确认流程运行，不能用作论文中的模型性能结果。
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import yaml

# __file__ 是本脚本的位置；由它定位模型和数据，避免依赖运行命令时所在的目录。
REPO = Path(__file__).resolve().parent
# 必须在导入 ultralytics 之前设置：把该库的配置/缓存放在仓库的 runs 下，
# 避免本机执行时尝试改写用户目录中的全局 Ultralytics 配置。
# setdefault 表示如果调用者已经指定 YOLO_CONFIG_DIR，就尊重已有设置。
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO / "runs/.ultralytics"))

# 此导入特意放在上面的环境变量设置之后；E402 只关闭「导入不在文件顶部」提示。
from ultralytics import YOLO  # noqa: E402


# MODEL 是模型结构文件：4 通道、可见光/热红外双分支、P3/P4/P5 普通中期拼接。
MODEL = REPO / "ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion.yaml"
# 默认读取已经清理成 smoke/fire 两类的派生数据；服务器目录不同时用 --data 覆盖。
DEFAULT_DATA = REPO.parent / "datasets/RGBT-3M-SmokeFire-v1/rgbt3m_smokefire.yaml"
# 模型权重、训练参数和结果输出到这里；仓库 .gitignore 忽略 runs/。
DEFAULT_PROJECT = REPO / "runs/RGBT-3M-SmokeFire"


def parse_args() -> argparse.Namespace:
    """读取命令行参数；本脚本只允许执行小样本流程检查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    # 保留原来的启动参数，且要求显式写出，避免误启动训练。
    parser.add_argument("--smoke-check", action="store_true", required=True, help="Use four train and two validation images for one epoch")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Two-class dataset YAML; override this on the server")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="Output directory")
    parser.add_argument("--name", help="Run name; generated automatically if omitted")
    parser.add_argument("--device", default="0", help="CUDA index such as 0, or cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    # 例如 --mosaic 1.0 可在本机额外检查四图拼接增强路径。
    parser.add_argument("--mosaic", type=float, default=0.0, help="Default: 0; use 1 to test the Mosaic path")
    return parser.parse_args()


def resolve_split(data: dict, yaml_path: Path, split: str) -> Path:
    """把数据 YAML 中的 train/val 路径转换为可直接访问的实际路径。

    例如 path=D:/data、train=images/train，会得到 D:/data/images/train；
    如果 train 本身已是绝对路径，就直接使用它。
    """
    root = Path(data.get("path", yaml_path.parent))
    # 数据根目录也可能写成相对于 YAML 文件的路径。
    if not root.is_absolute():
        root = yaml_path.parent / root
    location = Path(data[split])
    return location if location.is_absolute() else root / location


def pick_examples(image_dir: Path, per_class: int) -> list[Path]:
    """从一个划分中为每类各找 per_class 张不同的图片，仅供流程检查。

    约定目录为 images/<split>/图片.jpg 与 labels/<split>/图片.txt。
    YOLO 标签每行的第一个数字是类别编号：0=smoke、1=fire。
    """
    if image_dir.parent.name != "images":
        raise ValueError(f"Expected an images/<split> directory, got {image_dir}")
    label_dir = image_dir.parent.parent / "labels" / image_dir.name
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    chosen: list[Path] = []
    for class_id in (0, 1):
        matching = []
        for image in images:
            # 同一张图可能同时有烟和火；这里只让它进入清单一次。
            if image in chosen:
                continue
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(label)
            # 这里只看「该图是否包含本类」，不修改目标框，也不用于评价标签质量。
            classes = {int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()}
            if class_id in classes:
                matching.append(image)
            if len(matching) == per_class:
                break
        if len(matching) != per_class:
            raise ValueError(f"Found only {len(matching)} images for class {class_id} in {image_dir}")
        # 先选 class 0 再选 class 1，因此小样本集合同时覆盖两个类别。
        chosen.extend(matching)
    return chosen


def write_smoke_data(data_path: Path, run_dir: Path) -> Path:
    """为本机检查生成一个很小的数据配置，返回新 YAML 的路径。

    训练集每类 2 张，共 4 张；验证集每类 1 张，共 2 张。
    清单只保存原图片的绝对路径，因此仍由仓库加载器读取原来的配对图和标签。
    """
    source = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    # 防止误把三类别原始数据或类别顺序不同的数据用于这份双类别脚本。
    if source.get("nc") != 2 or source.get("names") != ["smoke", "fire"]:
        raise ValueError("Expected nc=2 and names=[smoke, fire] in the dataset YAML")
    train_images = pick_examples(resolve_split(source, data_path, "train"), per_class=2)
    val_images = pick_examples(resolve_split(source, data_path, "val"), per_class=1)
    # 本机运行名包含时间；若目录已存在则报错，以免覆盖旧检查结果。
    run_dir.mkdir(parents=True, exist_ok=False)
    train_list = run_dir / "smoke_train.txt"
    val_list = run_dir / "smoke_val.txt"
    # 每行一个可见光图路径。加载器再用 pairs_rgb_ir 找到同名热红外图。
    # as_posix() 把 Windows 路径中的分隔符写成 /，便于数据清单跨工具读取。
    train_list.write_text("\n".join(p.resolve().as_posix() for p in train_images) + "\n", encoding="utf-8")
    val_list.write_text("\n".join(p.resolve().as_posix() for p in val_images) + "\n", encoding="utf-8")
    smoke_yaml = run_dir / "smoke_data.yaml"
    # Ultralytics 的 train() 接受 YAML，而不是直接接受两个列表，故写临时实验配置。
    # 这个文件保留在运行目录，之后可以查到本机检查究竟用了哪些图。
    smoke_yaml.write_text(
        yaml.safe_dump(
            {"train": train_list.as_posix(), "val": val_list.as_posix(), "nc": 2, "names": ["smoke", "fire"]},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    print(f"Smoke-check subset: {len(train_images)} train pairs, {len(val_images)} validation pairs")
    return smoke_yaml


def main() -> None:
    """依次检查配置、准备小样本、训练 1 轮，并验证权重可重新加载。"""
    args = parse_args()
    # expanduser() 处理用户目录符号，resolve() 得到绝对路径。
    data_path = args.data.expanduser().resolve()
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    dataset = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    # 确认类别数及顺序，避免把 person 误当作 smoke/fire。
    if dataset.get("nc") != 2 or dataset.get("names") != ["smoke", "fire"]:
        raise ValueError("Expected nc=2 and names=[smoke, fire] in the dataset YAML")
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be positive")
    project = args.project.expanduser().resolve()
    name = args.name or f"local_smoke_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = project / name
    # 只使用刚生成的 4/2 张清单；绝不读取完整训练集做长轮次训练。
    training_data = write_smoke_data(data_path, run_dir)

    # YOLO() 解析的是模型结构 YAML；当前文件未加载任何 COCO 预训练权重。
    model = YOLO(str(MODEL))
    print(f"Model: {MODEL}")
    print(f"Dataset: {training_data}")
    print("Mode: local smoke check")
    model.train(
        data=str(training_data),
        # 原文件为 640×480；imgsz=640 指训练输入的目标边长，加载器负责补边/增强。
        imgsz=args.imgsz,
        # 三个参数必须匹配：RGBT 模式读 RGB 3 通道 + 热红外灰度 1 通道；
        # 将路径中的 images 替换为 image，找到成对热红外文件。
        use_simotm="RGBT",
        channels=4,
        pairs_rgb_ir=["images", "image"],
        # 固定为本机 1 轮、batch=1、单进程读图，避免与正式训练配置混淆。
        epochs=1,
        batch=1,
        workers=0,
        # AMP 为自动混合精度；GTX 1650 的本机检查关闭。
        # Mosaic 为四图拼接增强；默认关闭，可用 --mosaic 1.0 单独检查。
        amp=False,
        mosaic=args.mosaic,
        close_mosaic=0,
        optimizer="SGD",
        # 明确从随机初始化开始，避免把这次本机试跑误称为预训练模型复现。
        pretrained=False,
        seed=0,
        device=args.device,
        project=str(project),
        name=name,
        # 小样本目录已经存有清单，所以允许训练器在同目录写日志。
        exist_ok=True,
        # 不做图像 RAM/磁盘缓存；Ultralytics 仍可能在派生集写标签 .cache 文件。
        cache=False,
        plots=False,
        # 跑一次验证，用来检查训练到验证的完整数据路径。
        val=True,
    )
    # last.pt 是训练结束保存的权重。能够重新加载，是“流程跑通”的必要检查。
    checkpoint = Path(model.trainer.last)
    if not checkpoint.is_file():
        raise RuntimeError(f"Training finished without a last.pt checkpoint: {checkpoint}")
    restored = YOLO(str(checkpoint))
    # 核对权重里的结构仍是 4 通道、2 类；这里只查可用性，不评价精度。
    if restored.model.yaml.get("ch") != 4 or restored.model.yaml.get("nc") != 2:
        raise RuntimeError("Reloaded checkpoint has unexpected channels or classes")
    print(f"SMOKE_CHECK_OK: checkpoint reloaded: {checkpoint}")


if __name__ == "__main__":
    # 直接执行 python train_rgbt3m_smokefire.py 时才运行，作为模块导入时不训练。
    main()
