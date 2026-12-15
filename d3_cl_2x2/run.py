"""Launch one run or a sequential pair. Redirect logs with >> to keep past output.

    CUDA_VISIBLE_DEVICES=0 nohup python -u run.py pair_cl 123 >> pair_cl_123.log 2>&1 &
    CUDA_VISIBLE_DEVICES=1 nohup python -u run.py pair_nocl 123 >> pair_nocl_123.log 2>&1 &
"""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PAIRS = {"pair_cl": ("d3", "global"), "pair_nocl": ("d3_nocl", "global_nocl")}
SINGLES = PAIRS["pair_cl"] + PAIRS["pair_nocl"]


def lock_run(handle):
    """Use the same per-variant OS lock as eval_d3.py. Never unlink a live lock."""
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise SystemExit(f"同名实验正在运行或无法获取锁，已停止。{exc}") from exc


def valid_result(out, variant, seed, weight):
    """Skip only a completed run from this experiment, not a stray checkpoint."""
    try:
        record = json.loads((out / "final.json").read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict):
            return False
        labels, preds = record["labels"], record["preds"]
        history = record["source"] == "historical_checkpoint"
        return (
            record["experiment"] == "d3_cl_2x2"
            and (record["source"] == "trained" or (history and variant == "d3"))
            and record["variant"] == variant
            and type(record["seed"]) is int and record["seed"] == seed
            and record["local_enabled"] is variant.startswith("d3")
            and type(record["lambda_cl"]) in (float, int) and record["lambda_cl"] == weight
            and isinstance(record["sample_hash"], str) and bool(record["sample_hash"])
            and (history or (isinstance(record["train_hash"], str) and bool(record["train_hash"])))
            and isinstance(record["protocol"], dict) and bool(record["protocol"])
            and ((history and record["best_epoch"] is None)
                 or (type(record["best_epoch"]) is int and record["best_epoch"] > 0))
            and isinstance(labels, list) and isinstance(preds, list)
            and len(labels) == len(preds) > 0
            and all(type(x) is int and x in (0, 1) for vector in (labels, preds) for x in vector)
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def launch(variant, seed, queued):
    weight = 0.0 if variant.endswith("_nocl") else 0.1
    out = ROOT / "runs" / f"{variant}_seed{seed}"
    out.parent.mkdir(exist_ok=True)
    with (out.parent / f".{out.name}.lock").open("a+b") as handle:
        lock_run(handle)
        if out.exists() and any(out.iterdir()):
            if queued and valid_result(out, variant, seed, weight):
                print(f"[队列] {out.name} 已有完整结果，跳过。", flush=True)
                return
            raise SystemExit(f"已有实验文件，未覆盖 {out}。请检查日志和结果，重跑前先将原目录改名。")
        out.mkdir(exist_ok=True)
        command = [
            sys.executable, "-u", str(ROOT / "train.py"), "--variant", variant,
            "--fusion_mode", "tot", "--dataset", "weibo", "--batch_size", "32",
            "--seed", str(seed), "--ot_reg", "0.002", "--lambda_cl", f"{weight:g}",
            "--save_dir", ".",
        ]
        if queued:
            print(f"[队列] 开始 {out.name}，lambda_cl={weight:g}", flush=True)
        # Leave stdout/stderr untouched. On Linux the child retains the same lock
        # even if the parent launcher is stopped before the training process.
        options = {"pass_fds": (handle.fileno(),)} if os.name == "posix" else {}
        status = subprocess.run(command, cwd=out, **options).returncode
        if status:
            print(f"{out.name} 退出码 {status}，停止后续任务。", file=sys.stderr, flush=True)
            raise SystemExit(status if status > 0 else 128 - status)
        if not valid_result(out, variant, seed, weight):
            raise SystemExit(f"{out.name} 未生成有效的 final.json，停止后续任务。")
        if queued:
            print(f"[队列] 已完成 {out.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="微博原始 D3 与对比学习交叉消融")
    parser.add_argument("variant", choices=SINGLES + tuple(PAIRS))
    parser.add_argument("seed", nargs="?", type=int, default=123)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed 须在 0 到 4294967295 之间")
    # Do not keep a second copy of training libraries resident in the launcher.
    for name in ("torch", "ot", "transformers", "torchvision", "pandas", "PIL",
                 "numpy", "sklearn"):
        if find_spec(name) is None:
            raise SystemExit(f"当前 Python 缺少 {name}（{sys.executable}）。请先执行 conda activate myenv。")
    for variant in PAIRS.get(args.variant, (args.variant,)):
        launch(variant, args.seed, args.variant in PAIRS)


if __name__ == "__main__":
    main()
