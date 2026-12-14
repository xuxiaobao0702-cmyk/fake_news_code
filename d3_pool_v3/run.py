"""Launch one isolated D3 training run. Example: python -u run.py main 123"""
import argparse
import importlib
import os
from pathlib import Path
import runpy
import sys


def lock_run(handle):
    # OS locks are released on exit, including after a killed training process.
    # Keep the lock file outside the result directory. Never unlink a live lock.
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


def main():
    parser = argparse.ArgumentParser(description="微博 D3 聚合实验")
    parser.add_argument("variant", nargs="?", choices=("main", "d3", "attn", "no_prior", "no_norm"),
                        default="main")
    parser.add_argument("seed", nargs="?", type=int, default=123)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed 须在 0 到 4294967295 之间")

    # Match the training dependencies before creating any experiment directory.
    for name in ("torch", "ot", "transformers", "torchvision", "pandas", "PIL",
                 "numpy", "sklearn"):
        try:
            importlib.import_module(name)
        except (ImportError, OSError, RuntimeError) as exc:
            raise SystemExit(
                f"当前 Python 无法加载 {name}（{sys.executable}）。"
                f"请先执行 conda activate myenv 再试。\n{exc}"
            ) from exc

    root = Path(__file__).resolve().parent
    out = root / "runs" / f"{args.variant}_seed{args.seed}"
    out.parent.mkdir(exist_ok=True)
    with (out.parent / f".{out.name}.lock").open("a+b") as handle:
        lock_run(handle)
        out.mkdir(exist_ok=True)
        if any(out.iterdir()):
            raise SystemExit(f"已有实验文件，未覆盖 {out}。如需重跑，请先将旧目录改名。")
        os.chdir(out)
        script = str(root / "train.py")
        sys.argv = [script, "--variant", args.variant, "--fusion_mode", "tot",
                    "--dataset", "weibo", "--batch_size", "32", "--seed", str(args.seed),
                    "--ot_reg", "0.002", "--save_dir", "."]
        runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
