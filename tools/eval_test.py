#!/usr/bin/env python3
"""在 test split 上评估已训练权重，生成指标与混淆矩阵/曲线。

本地示例（rgbt-yolo 环境）：
    python tools/eval_test.py --weights ../outputs/exp/E1-2gpu/best.pt \
        --data-root ../datasets/indoor-fire-smoke-clean \
        --out ../outputs/exp/E1-2gpu/test_eval --device 0 --batch 8
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # YOLOv11-RGBT
PROJ = ROOT.parent
CFG = PROJ / "tmp" / ".ultralytics_eval"
MPL = PROJ / "tmp" / ".mplconfig_eval"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PROJ / "outputs" / "exp" / "E1-2gpu" / "best.pt"))
    ap.add_argument("--data-root", default=str(PROJ / "datasets" / "indoor-fire-smoke-clean"))
    ap.add_argument("--out", default=str(PROJ / "outputs" / "exp" / "E1-2gpu" / "test_eval"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    CFG.mkdir(parents=True, exist_ok=True)
    MPL.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(CFG)
    os.environ["MPLCONFIGDIR"] = str(MPL)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    old_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(ROOT) + (os.pathsep + old_pp if old_pp else "")
    sys.path.insert(0, str(ROOT))

    try:
        import torch
        import ultralytics
        import yaml
        from ultralytics import YOLO

        assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT.resolve()), ultralytics.__file__
        assert ultralytics.__version__ == "8.3.75", ultralytics.__version__

        data_root = Path(args.data_root).resolve()
        data = {
            "path": data_root.as_posix(),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": 2,
            "names": ["fire", "smoke"],
        }
        data_yaml = PROJ / "tmp" / "eval_indoor.yaml"
        data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

        model = YOLO(args.weights)
        metrics = model.val(
            data=str(data_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            plots=True,
            verbose=True,
            project=str(out),
            name="test",
            exist_ok=True,
            use_simotm="RGB",
            channels=3,
        )
        names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
        per_class = {}
        for i, name in names.items():
            per_class[str(name)] = {
                "ap50": float(metrics.box.ap50[i]),
                "ap50_95": float(metrics.box.ap[i]),
            }
        result = {
            "split": args.split,
            "weights": str(Path(args.weights).resolve()),
            "data": str(data_yaml),
            "imgsz": args.imgsz,
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "per_class": per_class,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        }
        (out / "test" / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        exp_summary = out.parent / "summary.json"
        if exp_summary.is_file():
            d = json.loads(exp_summary.read_text(encoding="utf-8"))
            d["test_metrics"] = result
            exp_summary.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("TEST_EVAL_PASS")
        return 0
    except Exception:
        (out / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
        print("TEST_EVAL_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
