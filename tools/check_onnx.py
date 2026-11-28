"""校验 RKOPT ONNX：输入 [1,ch,640,640]，9 输出，box=64，score=nc，score_sum=1，opset 12。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import onnx


def dims(value_info) -> list:
    out = []
    for d in value_info.type.tensor_type.shape.dim:
        out.append(d.dim_value if d.HasField("dim_value") else d.dim_param)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--nc", type=int, default=2)
    parser.add_argument("--ch", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    path = Path(args.onnx).resolve()
    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    lines: list[str] = []
    lines.append(f"onnx: {path}")
    lines.append(f"size: {path.stat().st_size}")

    inp = model.graph.input[0]
    in_shape = dims(inp)
    lines.append(f"input: {inp.name} {in_shape}")

    outs = [(o.name, dims(o)) for o in model.graph.output]
    for name, shape in outs:
        lines.append(f"output: {name} {shape}")

    opset = [(o.domain or "ai.onnx", o.version) for o in model.opset_import]
    lines.append(f"opset: {opset}")

    ok = True
    if in_shape != [1, args.ch, args.imgsz, args.imgsz]:
        lines.append(f"FAIL input shape {in_shape}")
        ok = False
    if len(outs) != 9:
        lines.append(f"FAIL output count {len(outs)}")
        ok = False

    groups: dict[tuple[int, int], set[int]] = defaultdict(set)
    for _, shape in outs:
        if len(shape) != 4:
            lines.append(f"FAIL non-4D output {shape}")
            ok = False
            continue
        _, c, h, w = shape
        groups[(h, w)].add(c)

    for spatial in ((80, 80), (40, 40), (20, 20)):
        channels = groups.get(spatial, set())
        if channels != {64, args.nc, 1}:
            lines.append(f"FAIL spatial {spatial}: channels {sorted(channels)}")
            ok = False

    if not any(v == 12 for _, v in opset):
        lines.append("FAIL opset != 12")
        ok = False

    op_types = {n.op_type for n in model.graph.node}
    for bad in ("NonMaxSuppression",):
        if bad in op_types:
            lines.append(f"FAIL node {bad} present")
            ok = False

    lines.append("PASS" if ok else "FAIL")
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
