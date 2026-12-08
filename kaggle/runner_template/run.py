"""Kaggle runner：由本地 kaggle_ctl.py 生成，不作为本地实验入口使用。

流程：clone 训练仓库 → checkout 固定 SHA → 调用 tools/run_experiment.py。
所有训练逻辑都在仓库里，本文件保持极薄。
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

EXP_ID = "__EXP_ID__"
COMMIT_SHA = "__COMMIT_SHA__"
REPO_URL = "__REPO_URL__"
DATASET_KEY = "__DATASET_KEY__"

WORK = Path("/kaggle/working")      # 持久化输出：只放 out/<EXP>
SCRATCH = Path("/tmp/fireguard")    # 临时：仓库 clone、数据解压、训练中间产物
REPO = SCRATCH / "repo"
OUT = WORK / "out" / EXP_ID
LOG = OUT / "train.log"


def log(msg: str) -> None:
    """Print and flush immediately (Kaggle streams it to kernel logs)."""
    print(msg, flush=True)


def run(cmd: list[str], env: dict, cwd: Path | None = None) -> int:
    """Run a command and return its exit code."""
    log("+ " + " ".join(shlex.quote(c) for c in cmd))
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=False)
    return p.returncode


def main() -> int:
    """Entry point for the Kaggle runner kernel."""
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["MPLCONFIGDIR"] = str(SCRATCH / ".mplconfig")

    meta = {
        "exp_id": EXP_ID,
        "commit_sha": COMMIT_SHA,
        "repo_url": REPO_URL,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 环境快照（便于失败诊断）
    with (OUT / "env.txt").open("w", encoding="utf-8") as f:
        for cmd in (
            ["nvidia-smi"],
            ["python", "--version"],
            ["python", "-m", "pip", "show", "torch"],
            ["python", "-m", "pip", "show", "ultralytics"],
        ):
            f.write("$ " + " ".join(cmd) + "\n")
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, env=env)
                f.write((p.stdout or "") + (p.stderr or "") + "\n")
            except FileNotFoundError:
                f.write(f"[not found] {cmd[0]}\n\n")

    if run(["git", "clone", "--filter=blob:none", REPO_URL, str(REPO)], env) != 0:
        log("CLONE_FAILED")
        return 1

    if run(["git", "-C", str(REPO), "checkout", COMMIT_SHA], env) != 0:
        log("CHECKOUT_FAILED")
        return 1

    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True, text=True, env=env,
    ).stdout.strip()
    (OUT / "git_sha.txt").write_text(head + "\n", encoding="utf-8")
    if head != COMMIT_SHA:
        log(f"SHA_MISMATCH expected={COMMIT_SHA} actual={head}")
        return 1

    # 依赖自检：仓库内 ultralytics 可导入则跳过；否则按 requirements 安装（torch 不在其中）
    dep_script = (
        f"cd {shlex.quote(str(REPO))} && "
        f"python -c 'import ultralytics' >/dev/null 2>&1 || "
        f"(python -m pip install -q -r requirements.txt 2>&1 | tee {shlex.quote(str(OUT / 'pip.log'))})"
    )
    dep_rc = run(["bash", "-o", "pipefail", "-c", dep_script], env, cwd=REPO)
    if dep_rc != 0:
        log(f"PIP_INSTALL_FAILED rc={dep_rc}（继续，训练若缺依赖会给出具体模块）")

    # tee：既写文件，也让 Kaggle 的 kernels logs 能看到输出
    script = (
        f"cd {shlex.quote(str(REPO))} && "
        f"python -u tools/run_experiment.py --exp {shlex.quote(EXP_ID)} "
        f"--dataset {shlex.quote(DATASET_KEY)} 2>&1 | "
        f"tee {shlex.quote(str(LOG))}"
    )
    rc = run(["bash", "-o", "pipefail", "-c", script], env, cwd=REPO)

    if LOG.is_file():
        tail = LOG.read_text(encoding="utf-8", errors="replace")[-8000:]
        log("===== train.log tail =====")
        log(tail)

    if rc != 0:
        log(f"TRAIN_FAILED rc={rc}")
        return rc
    log("RUN_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
