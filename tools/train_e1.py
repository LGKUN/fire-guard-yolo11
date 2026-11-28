"""E1 训练脚本（Kaggle / 本地通用）。

用法：
    python tools/train_e1.py --smoke          # 1 epoch / 5% 冒烟
    python tools/train_e1.py                  # 100 epoch 正式 E1
    python tools/train_e1.py --epochs 50 --name E1_try2
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # YOLOv11-RGBT
KAGGLE_WORK = Path("/kaggle/working")
WORK = KAGGLE_WORK if KAGGLE_WORK.exists() else ROOT.parent
CFG = WORK / ".ultralytics"
CFG.mkdir(parents=True, exist_ok=True)

# 避免写用户目录；Kaggle 上 Arial.ttf 已在代码包里，直接复制
font = ROOT / "tools" / "Arial.ttf"
if font.is_file() and not (CFG / "Arial.ttf").is_file():
    shutil.copy2(font, CFG / "Arial.ttf")

os.environ["YOLO_CONFIG_DIR"] = str(CFG)
os.environ["MPLCONFIGDIR"] = str(WORK / ".mplconfig")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path.insert(0, str(ROOT))

import ultralytics  # noqa: E402

assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT.resolve()), ultralytics.__file__
assert ultralytics.__version__ == "8.3.75", ultralytics.__version__

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", default="yolo11n.yaml")
    parser.add_argument("--data", default=str(WORK / "indoor.yaml"))
    parser.add_argument("--project", default=str(WORK / "outputs"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fraction", type=float, default=None)
    args = parser.parse_args()

    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 100)
    fraction = args.fraction if args.fraction is not None else (0.05 if args.smoke else 1.0)
    name = args.name or ("smoke" if args.smoke else "E1_yolo11n_rgb")

    model = YOLO(args.model)
    assert not model.ckpt, "yaml 模型不应加载 checkpoint"

    print(f"using ultralytics {ultralytics.__version__} at {ultralytics.__file__}")
    print(f"data={args.data}")
    print(f"epochs={epochs} fraction={fraction} batch={args.batch} device={args.device}")

    model.train(
        data=args.data,
        epochs=epochs,
        fraction=fraction,
        imgsz=640,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=50,
        save_period=5,
        pretrained=False,
        use_simotm="RGB",
        channels=3,
        project=args.project,
        name=name,
        exist_ok=False,
        cache=False,
        plots=not args.smoke,
        val=True,
    )

    best = Path(model.trainer.best)
    assert best.is_file(), best
    reloaded = YOLO(str(best))
    assert reloaded.model.yaml.get("nc") == 2, reloaded.model.yaml.get("nc")
    assert reloaded.model.yaml.get("ch") == 3, reloaded.model.yaml.get("ch")
    assert model.trainer.args.use_simotm == "RGB", model.trainer.args.use_simotm
    assert model.trainer.args.channels == 3, model.trainer.args.channels
    assert model.trainer.args.pretrained is False, model.trainer.args.pretrained

    print(f"BEST_PT={best.resolve()}")
    print(f"RUN_DIR={best.parent.parent.resolve()}")
    print("TRAIN_PASS")


if __name__ == "__main__":
    main()
