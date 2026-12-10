"""在 YOLOv11-RGBT 内部把 best.pt 导出为 RKOPT ONNX（9 输出）。

等价于 airockchip ultralytics_yolo11 8.3.9 的 export_rknn，
但输入通道从 model.yaml['ch'] 读取，不硬编码 3。

用法：
    python tools/export_rknn_onnx.py --weights best.pt --output best.onnx
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # YOLOv11-RGBT
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT.parent / "tmp" / "ultralytics_cfg_export"))
os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent / "tmp" / "mplconfig"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

sys.path.insert(0, str(ROOT))

import ultralytics  # noqa: E402

assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT.resolve()), ultralytics.__file__
assert ultralytics.__version__ == "8.3.75", ultralytics.__version__

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    assert weights.is_file(), weights
    output = Path(args.output).resolve() if args.output else weights.with_suffix(".onnx")

    model = YOLO(str(weights)).model.eval()
    head = model.model[-1]
    if not all(hasattr(head, a) for a in ("cv2", "cv3", "nl")):
        raise SystemExit(f"检测头 {type(head).__name__} 不是标准 Detect，需要先为它实现 RKOPT 输出分支")
    if type(head).__name__ != "Detect":
        print(f"WARN: 检测头是 {type(head).__name__}，不是标准 Detect；确认它已实现 RKOPT 分支")

    head.export = True
    head.format = "rknn"
    ch = model.yaml.get("ch", 3)
    x = torch.zeros(1, ch, args.imgsz, args.imgsz)

    print(f"using ultralytics {ultralytics.__version__} at {ultralytics.__file__}")
    print(f"weights: {weights}")
    print(f"head: {type(head).__name__}, ch={ch}, nc={head.nc}, nl={head.nl}")
    print(f"output: {output}")

    torch.onnx.export(
        model,
        x,
        str(output),
        verbose=False,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["images"],
        dynamo=False,  # torch>=2.9 默认新导出器会强制 opset 18；RKNN 要求 opset 12
    )
    print(f"ONNX_PATH={output}")
    print(f"ONNX_SIZE={output.stat().st_size}")
    print("EXPORT_PASS")


if __name__ == "__main__":
    main()
