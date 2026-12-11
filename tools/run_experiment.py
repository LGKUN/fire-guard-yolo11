#!/usr/bin/env python3
"""通用实验入口：读取 experiments/<ID>.yaml，定位数据，训练并在 test split 上评估。

设计目标：
- Kaggle runner 只负责 clone/checkout/调用本脚本；
- 所有实验差异收敛到 experiments/<ID>.yaml；
- 产物统一写到 <out>/<ID>/，并生成机器可读的 summary.json。

用法：
    python tools/run_experiment.py --exp SMOKE --dry-run
    python tools/run_experiment.py --exp E1-2gpu
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # YOLOv11-RGBT
IS_KAGGLE = Path("/kaggle/working").exists()
# Kaggle 上 /kaggle/working 是持久化输出目录；仓库、解压数据、训练中间产物放 /tmp，
# 避免 kaggle kernels output 把整个仓库和数据集都下载回来。
WORK = Path("/tmp/fireguard") if IS_KAGGLE else ROOT.parent / "tmp"
OUT_ROOT = Path("/kaggle/working/out") if IS_KAGGLE else WORK / "kaggle_runs"
CFG_DIR = WORK / ".ultralytics"
DEFAULT_OUT = OUT_ROOT

EXPECTED_COUNTS = {"train": 3482, "valid": 745, "test": 773}
CLASS_NAMES = ["fire", "smoke"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 数据集注册表：本地默认根目录、冻结划分计数、生成的 data yaml 名。
# 主数据集 indoor-fire-smoke-clean（Roboflow，CC BY 4.0，去泄漏）；
# 对比数据集 Home Fire Dataset（PengBo0，CC BY-NC 4.0，3900/1300/1300）。
DATASETS: dict[str, dict] = {
    "indoor": {
        "root": ROOT.parent / "datasets" / "indoor-fire-smoke-clean",
        "counts": {"train": 3482, "valid": 745, "test": 773},
        "yaml_name": "indoor.yaml",
    },
    "homefire": {
        "root": ROOT.parent / "datasets" / "Home Fire Dataset",
        "counts": {"train": 3900, "valid": 1300, "test": 1300},
        "yaml_name": "homefire.yaml",
    },
}

PROTOCOL_PATH = ROOT / "experiments" / "_protocol.yaml"


def load_protocol() -> dict:
    import yaml

    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError(f"固定协议文件不存在：{PROTOCOL_PATH}")
    return yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8")) or {}


def log(msg: str) -> None:
    print(msg, flush=True)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def setup_env() -> None:
    """在 import ultralytics 之前设置环境，避免写用户目录/联网下载字体。"""
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    font = ROOT / "tools" / "Arial.ttf"
    if font.is_file() and not (CFG_DIR / "Arial.ttf").is_file():
        shutil.copy2(font, CFG_DIR / "Arial.ttf")
    os.environ["YOLO_CONFIG_DIR"] = str(CFG_DIR)
    os.environ["MPLCONFIGDIR"] = str(WORK / ".mplconfig")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    # DDP 子进程是新的 Python 进程，不会继承 sys.path；用 PYTHONPATH 让它能找到仓库内 ultralytics
    old_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(ROOT) + (os.pathsep + old_pp if old_pp else "")
    sys.path.insert(0, str(ROOT))


def count_images(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def has_clean_split(path: Path) -> bool:
    return (path / "train" / "images").is_dir() and (
        (path / "valid" / "images").is_dir() or (path / "val" / "images").is_dir()
    )


def val_dir_name(path: Path) -> str:
    """主数据集用 valid/，Home Fire Dataset 用 val/。"""
    return "valid" if (path / "valid" / "images").is_dir() else "val"


def _extract_tar(tar_path: Path, dest: Path) -> Path:
    import tarfile

    dest.mkdir(parents=True, exist_ok=True)
    log(f"[data] extracting {tar_path} -> {dest}")
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(dest, filter="data")  # py>=3.12
        except TypeError:
            tf.extractall(dest)
    # 常见顶层是 indoor-fire-smoke-clean/
    for candidate in [dest / "indoor-fire-smoke-clean", dest]:
        if has_clean_split(candidate):
            return candidate
    for candidate in dest.rglob("indoor-fire-smoke-clean"):
        if has_clean_split(candidate):
            return candidate
    for candidate in dest.rglob("train"):
        if (candidate / "images").is_dir() and has_clean_split(candidate.parent):
            return candidate.parent
    raise FileNotFoundError(f"解压后找不到 train/valid/test 结构：{dest}")


def _walk_input_tree(root: Path, max_depth: int = 8):
    """遍历 /kaggle/input，跟随挂载软链，限制深度并防止循环。"""
    import os as _os

    seen: set[str] = set()
    for dirpath, dirnames, filenames in _os.walk(root, followlinks=True):
        real = _os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        p = Path(dirpath)
        try:
            depth = len(p.relative_to(root).parts)
        except ValueError:
            depth = 0
        if depth >= max_depth:
            dirnames[:] = []
        yield p, dirnames, filenames


def find_data_root(cli_root: str | None, dataset_key: str = "indoor") -> Path:
    candidates: list[Path] = []
    if cli_root:
        candidates.append(Path(cli_root).expanduser())
    # 各数据集本机默认路径 + 注册的根目录
    seen: set[Path] = set()
    for key in ([dataset_key] if dataset_key in DATASETS else list(DATASETS)):
        root = DATASETS[key]["root"]
        if root.exists() and root not in seen:
            candidates.append(root)
            seen.add(root)
            break
    for c in candidates:
        if has_clean_split(c):
            log(f"[data] found dataset root: {c.resolve()}")
            return c.resolve()

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        tars: list[Path] = []
        tree: list[str] = []
        for p, _dirnames, filenames in _walk_input_tree(kaggle_input):
            try:
                rel = str(p.relative_to(kaggle_input)) or "."
            except ValueError:
                rel = str(p)
            if len(tree) < 60:
                tree.append(rel + "/")
            if has_clean_split(p):
                log(f"[data] found dataset root: {p.resolve()}")
                return p.resolve()
            for fn in filenames:
                low = fn.lower()
                if low.endswith((".tar", ".tar.gz", ".tgz")) and ("indoor" in low or "fire" in low or "home" in low):
                    tars.append(p / fn)
        # tar 兜底（dataset 上传为 tar）
        for tar_path in tars:
            try:
                return _extract_tar(tar_path, WORK / "data").resolve()
            except Exception as exc:
                log(f"[data] extract failed for {tar_path}: {exc}")
        raise FileNotFoundError(
            "找不到数据集（需要 train/images、valid/images）。\n"
            f"/kaggle/input 目录树（前 60 项）: {tree}\n"
            "请确认 Kaggle Dataset 已挂载，或用 --data-root 指定。"
        )

    raise FileNotFoundError(
        "找不到数据集；/kaggle/input 不存在，且本机默认路径也没有。"
    )


def validate_dataset(root: Path, expected: dict[str, int] | None = None) -> dict[str, int]:
    vname = val_dir_name(root)
    counts = {
        "train": count_images(root / "train" / "images"),
        "valid": count_images(root / vname / "images"),
        "test": count_images(root / "test" / "images"),
    }
    exp = expected or EXPECTED_COUNTS
    bad = {k: (counts[k], v) for k, v in exp.items() if counts[k] != v}
    if bad:
        raise RuntimeError(
            f"数据计数与冻结划分不一致（实际/期望）：{bad}；"
            f"数据集根目录：{root}。"
        )
    # 若数据根带 yaml，校验类别顺序
    for name in ("data.yaml", "indoor.yaml", "dataset.yaml"):
        y = root / name
        if y.is_file():
            try:
                import yaml

                d = yaml.safe_load(y.read_text(encoding="utf-8")) or {}
                names = d.get("names")
                if names is not None and list(names) != CLASS_NAMES:
                    raise RuntimeError(
                        f"{y} 的 names={names}，硬约束要求 {CLASS_NAMES}（0=fire, 1=smoke）。"
                    )
            except RuntimeError:
                raise
            except Exception:
                pass
    log(f"[data] counts ok: {counts}")
    return counts


def load_config(exp: str, config_dir: Path) -> dict:
    import yaml

    path = config_dir / f"{exp}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"实验配置不存在：{path}")
    protocol = load_protocol()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not exp.startswith("SMOKE"):
        for key, value in protocol.items():
            if key in raw and raw[key] != value:
                raise RuntimeError(
                    f"{path} 试图覆盖固定协议 {key}={raw[key]!r}（协议值 {value!r}）；"
                    "请改 experiments/_protocol.yaml，或使用 SMOKE_* 调试配置。"
                )
    cfg = {"model": "yolo11n.yaml", **protocol, **raw}
    if cfg.get("id") != exp:
        raise RuntimeError(f"{path} 的 id={cfg.get('id')!r} 与文件名 {exp!r} 不一致")
    return cfg


def resolve_model(model: str) -> str:
    model = str(model)
    if model.startswith("auto:"):
        token = model.split(":", 1)[1].strip()
        cfg_dir = ROOT / "ultralytics" / "cfg" / "models" / "11"
        matches = []
        for p in sorted(cfg_dir.glob("*.yaml")):
            try:
                if token in p.read_text(encoding="utf-8", errors="ignore"):
                    matches.append(p)
            except Exception:
                continue
        if len(matches) != 1:
            raise RuntimeError(
                f"auto:{token} 匹配到 {len(matches)} 个模型配置：{[m.name for m in matches]}"
            )
        return str(matches[0])
    if "/" in model or "\\" in model:
        p = Path(model)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            raise FileNotFoundError(f"模型配置不存在：{p}")
        return str(p)
    return model  # 例如 yolo11n.yaml，由 ultralytics 在包内查找


def write_data_yaml(root: Path, dataset_key: str = "indoor") -> Path:
    import yaml

    data = {
        "path": str(root),
        "train": "train/images",
        "val": f"{val_dir_name(root)}/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_name = DATASETS.get(dataset_key, {}).get("yaml_name", "indoor.yaml")
    out = WORK / yaml_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    log(f"[data] wrote {out}")
    return out


def copy_artifacts(run_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = {"best.pt", "last.pt"}
    for p in run_dir.iterdir():
        if p.is_file() and p.name not in skip:
            shutil.copy2(p, out_dir / p.name)
    weights = run_dir / "weights"
    for name in ("best.pt", "last.pt"):
        src = weights / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
    log(f"[out] artifacts copied to {out_dir}")


def model_class(path: str):
    """rtdetr 配置用 RTDETR 类，其余用 YOLO（两者接口一致，均支持 .train/.val）。"""
    from ultralytics import RTDETR, YOLO

    return RTDETR if "rtdetr" in str(path).lower() else YOLO


def evaluate_test(best: Path, data_yaml: Path, cfg: dict, out_dir: Path) -> dict:
    try:
        val_model = model_class(str(best))(str(best))
        first_dev = str(cfg["device"]).split(",")[0].strip() or "0"
        metrics = val_model.val(
            data=str(data_yaml),
            split="test",
            imgsz=int(cfg["imgsz"]),
            batch=int(cfg["batch"]),
            device=first_dev,
            workers=int(cfg["workers"]),
            plots=True,
            verbose=False,
            project=str(out_dir / "test_eval"),
            name="test",
            exist_ok=True,
            use_simotm="RGB",
            channels=3,
        )
        names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
        ap50 = metrics.box.ap50
        ap = metrics.box.ap
        per_class = {}
        for i, name in names.items():
            try:
                per_class[str(name)] = {
                    "ap50": float(ap50[i]),
                    "ap50_95": float(ap[i]),
                }
            except Exception:
                per_class[str(name)] = {"ap50": None, "ap50_95": None}
        return {
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "per_class": per_class,
        }
    except Exception as exc:
        log(f"[test-eval] FAILED: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.exp, Path(args.config_dir))
    protocol = load_protocol()
    if args.exp.startswith("SMOKE"):
        # 基础设施冒烟允许覆盖；不是正式实验
        for key in ("epochs", "fraction", "batch", "device", "workers", "imgsz", "seed"):
            val = getattr(args, key, None)
            if val is not None:
                cfg[key] = val
    else:
        overrides = [
            key
            for key in ("epochs", "fraction", "batch", "device", "workers", "imgsz", "seed")
            if getattr(args, key, None) is not None
        ]
        if overrides:
            raise RuntimeError(f"正式实验不允许命令行覆盖固定协议：{overrides}；请改 experiments/_protocol.yaml")
    if str(cfg.get("optimizer", "")).lower() == "auto":
        raise RuntimeError("禁止 optimizer=auto；请在 experiments/_protocol.yaml 固定优化器")
    cfg["pretrained"] = bool(cfg.get("pretrained", False))
    if cfg["pretrained"]:
        raise RuntimeError("训练协议要求 pretrained=False；配置里不能为 True")
    cfg["id"] = args.exp

    data_key = args.dataset
    if data_key not in DATASETS:
        raise RuntimeError(f"未知数据集 {data_key!r}；可选：{list(DATASETS)}")
    data_root = find_data_root(args.data_root, data_key)
    expected = DATASETS[data_key]["counts"]
    counts = validate_dataset(data_root, expected)
    data_yaml = write_data_yaml(data_root, data_key)
    model_path = resolve_model(cfg["model"])

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_OUT / args.exp)
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=== CONFIG ===")
    log(json.dumps({"exp": args.exp, "cfg": cfg, "data_root": str(data_root), "out": str(out_dir)}, ensure_ascii=False, indent=2))
    log("=== PROTOCOL（固定，不得覆盖）===")
    log(json.dumps(protocol, ensure_ascii=False, indent=2))

    if args.dry_run:
        try:
            import torch

            gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            cuda_available = torch.cuda.is_available()
        except Exception as exc:
            gpu_names = []
            cuda_available = False
            log(f"[dry-run] torch unavailable: {exc}")
        log(f"[dry-run] model={model_path}")
        log(f"[dry-run] counts={counts}")
        log(f"[dry-run] cuda_available={cuda_available} gpus={gpu_names}")
        log("DRY_RUN_PASS")
        return 0

    setup_env()
    import ultralytics

    assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT.resolve()), ultralytics.__file__
    assert ultralytics.__version__ == "8.3.75", ultralytics.__version__
    from ultralytics import YOLO
    import torch

    gpu_count = torch.cuda.device_count()
    requested = [d for d in str(cfg["device"]).split(",") if d.strip()]
    if len(requested) > 1 and gpu_count < len(requested):
        raise RuntimeError(f"配置要求 {len(requested)} 张 GPU，但只看到 {gpu_count} 张：{requested}")
    log(f"[env] ultralytics={ultralytics.__version__} torch={torch.__version__} gpus={gpu_count}")
    if sys.version_info[:2] != (3, 13):
        log(f"[warn] Python {platform.python_version()} != 协议要求的 3.13")
    if not str(torch.__version__).startswith("2.11"):
        log(f"[warn] torch {torch.__version__} != 协议要求的 2.11")

    model = model_class(model_path)(model_path)
    assert not model.ckpt, "yaml 模型不应加载 checkpoint"

    t0 = time.time()
    model.train(
        data=str(data_yaml),
        epochs=int(cfg["epochs"]),
        fraction=float(cfg["fraction"]),
        imgsz=int(cfg["imgsz"]),
        batch=int(cfg["batch"]),
        device=str(cfg["device"]),
        workers=int(cfg["workers"]),
        patience=int(cfg["patience"]),
        save_period=int(cfg["save_period"]),
        seed=int(cfg["seed"]),
        optimizer=str(cfg["optimizer"]),
        lr0=float(cfg["lr0"]),
        lrf=float(cfg["lrf"]),
        momentum=float(cfg["momentum"]),
        weight_decay=float(cfg["weight_decay"]),
        warmup_epochs=float(cfg["warmup_epochs"]),
        warmup_momentum=float(cfg["warmup_momentum"]),
        warmup_bias_lr=float(cfg["warmup_bias_lr"]),
        nbs=int(cfg["nbs"]),
        cos_lr=bool(cfg["cos_lr"]),
        amp=bool(cfg["amp"]),
        deterministic=bool(cfg["deterministic"]),
        close_mosaic=int(cfg["close_mosaic"]),
        pretrained=False,
        use_simotm="RGB",
        channels=3,
        project=str(WORK / "outputs"),
        name=args.exp,
        exist_ok=False,
        cache=bool(cfg["cache"]),
        plots=bool(cfg["plots"]),
        val=bool(cfg["val"]),
    )
    train_seconds = time.time() - t0

    best = Path(model.trainer.best)
    run_dir = Path(model.trainer.save_dir)
    assert best.is_file(), best
    reloaded = model_class(str(best))(str(best))
    assert reloaded.model.yaml.get("nc") == 2, reloaded.model.yaml.get("nc")
    assert reloaded.model.yaml.get("ch") == 3, reloaded.model.yaml.get("ch")
    assert model.trainer.args.use_simotm == "RGB", model.trainer.args.use_simotm
    assert model.trainer.args.channels == 3, model.trainer.args.channels
    assert model.trainer.args.pretrained is False, model.trainer.args.pretrained

    params = sum(p.numel() for p in model.model.parameters())
    test_metrics = evaluate_test(best, data_yaml, cfg, out_dir)

    summary = {
        "exp_id": args.exp,
        "git_sha": git_sha(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(gpu_count)],
        "dataset": {"key": data_key, "root": str(data_root), "counts": counts},
        "config": cfg,
        "protocol": protocol,
        "params": params,
        "train_seconds": round(train_seconds, 2),
        "run_dir": str(run_dir),
        "best_pt": str(best),
        "test_metrics": test_metrics,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    copy_artifacts(run_dir, out_dir)
    (out_dir / "DONE.txt").write_text("TRAIN_PASS\n", encoding="utf-8")
    log(f"BEST_PT={best}")
    log(f"RUN_DIR={run_dir}")
    log(f"OUT_DIR={out_dir}")
    log("TRAIN_PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="通用 YOLO 实验入口")
    parser.add_argument("--exp", required=True, help="experiments/<ID>.yaml 的 ID")
    parser.add_argument("--config-dir", default=str(ROOT / "experiments"))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--dataset", default="indoor", help="数据集注册表键：indoor / homefire")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    try:
        return run(args)
    except Exception:
        out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_OUT / args.exp)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
        log("TRAIN_FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
