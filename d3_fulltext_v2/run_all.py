"""Prepare once and run independent full-text experiments on the supplied GPUs.

    python -u run_all.py --gpus 0 1 --seed 123
    python -u run_all.py --gpus 0 --seed 123 --quick
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "fulltext_v2.npz"
NAMES = ("main", "no_lex", "no_context", "plain")


def exclusive(handle):
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise SystemExit("本目录已有实验队列在运行或无法获取锁。") from exc


def complete(name, seed, cache_id):
    folder = ROOT / "runs" / f"{name}_seed{seed}"
    if not folder.exists() or (folder.is_dir() and not any(folder.iterdir())):
        return False
    try:
        row = json.loads((folder / "final.json").read_text(encoding="utf-8-sig"))
        if (isinstance(row, dict) and row.get("experiment") == "d3_fulltext_v2"
                and row.get("source") == "trained" and row.get("variant") == name
                and type(row.get("seed")) is int and row["seed"] == seed
                and row.get("cache_id") == cache_id
                and type(row.get("best_epoch")) is int and row["best_epoch"] > 0
                and isinstance(row.get("labels"), list) and row["labels"]
                and isinstance(row.get("preds"), list) and len(row["preds"]) == len(row["labels"])
                and all(type(v) is int and v in (0, 1) for v in row["labels"] + row["preds"])):
            return True
    except (OSError, ValueError):
        pass
    raise ValueError(f"已有文件不完整或与当前实验不符，未覆盖 {folder}。请确认进程退出后改名备份。")


def run(args, lock):
    seed = args.seed
    options = {"cwd": ROOT}
    if os.name == "posix":
        options["pass_fds"] = (lock.fileno(),)

    def device(gpu):
        return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))

    if not CACHE.exists():
        print(f"[队列] GPU {args.gpus[0]} 准备全文特征。", flush=True)
        subprocess.run([sys.executable, "-u", "prepare.py"], env=device(args.gpus[0]),
                       check=True, **options)
    with np.load(CACHE, allow_pickle=False) as arrays:
        cache_id = arrays["cache_id"].item()
    if not isinstance(cache_id, str) or not cache_id:
        raise ValueError("全文缓存缺少有效的 cache_id，请检查缓存。")
    todo = []
    for name in (NAMES[:2] if args.quick else NAMES):
        if complete(name, seed, cache_id):
            print(f"[队列] {name} seed={seed} 已完成，跳过。", flush=True)
        else:
            todo.append(name)

    active = {}
    failed = False
    while active or (todo and not failed):
        for gpu in tuple(active):
            proc, name, path = active[gpu]
            code = proc.poll()
            if code is None:
                continue
            del active[gpu]
            try:
                if code or not complete(name, seed, cache_id):
                    raise ValueError(f"退出码 {code}，没有可用结果。")
            except ValueError as exc:
                print(f"[队列] {name} 失败。{exc} 日志 {path.name}", flush=True)
                failed = True
            else:
                print(f"[队列] GPU {gpu} 完成 {name}。", flush=True)
        for gpu in args.gpus:
            if failed or not todo:
                break
            if gpu in active:
                continue
            name = todo.pop(0)
            path = ROOT / f"run_{name}_{seed}.log"
            cmd = [sys.executable, "-u", "run.py", name, str(seed)]
            try:
                with path.open("ab") as output:
                    proc = subprocess.Popen(cmd, env=device(gpu), stdout=output,
                                            stderr=subprocess.STDOUT, **options)
            except OSError as exc:
                print(f"[队列] 无法启动 {name}。{exc}", flush=True)
                failed = True
                break
            active[gpu] = proc, name, path
            print(f"[队列] GPU {gpu} 开始 {name}，日志 {path.name}", flush=True)
        if active:
            time.sleep(0.5)
    if failed:
        raise SystemExit("已有任务退出，未再启动排队任务。请查看上方对应日志。")
    print("[队列] 所选实验已完成，正在汇总。", flush=True)
    subprocess.run([sys.executable, "-u", "compare.py", "--seeds", str(seed)], check=True, **options)


def main():
    parser = argparse.ArgumentParser(description="一次准备并按显卡空闲顺序执行全文消融")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="可用显卡编号")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--quick", action="store_true", help="仅运行 main 与 no_lex")
    args = parser.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("显卡编号须为互不重复的非负整数。")
    if not 0 <= args.seed < 2**32:
        parser.error("种子须在 0 到 4294967295 之间。")
    try:
        (ROOT / "runs").mkdir(exist_ok=True)
        with (ROOT / "runs" / ".suite.lock").open("a+b") as lock:
            exclusive(lock)
            run(args, lock)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"队列已停止。{exc}") from exc


if __name__ == "__main__":
    main()
