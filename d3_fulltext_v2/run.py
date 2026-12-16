"""Launch one fresh experiment. Never overwrite existing results."""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SINGLES = ("main", "no_lex", "no_context", "plain", "global_nocl")


def lock_run(handle):
    """Never unlink a live lock."""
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


def launch(variant, seed):
    if variant != "global_nocl" and not (ROOT / "fulltext_v2.npz").is_file():
        raise SystemExit("请先运行 python prepare.py。")
    script = "baseline.py" if variant == "global_nocl" else "train.py"
    out = ROOT / "runs" / f"{variant}_seed{seed}"
    out.parent.mkdir(exist_ok=True)
    with (out.parent / f".{out.name}.lock").open("a+b") as handle:
        lock_run(handle)
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"已有实验文件，未覆盖 {out}。请检查日志和结果，重跑前先将原目录改名。")
        out.mkdir(exist_ok=True)
        command = [
            sys.executable, "-u", str(ROOT / script), "--variant", variant,
            "--fusion_mode", "tot", "--dataset", "weibo", "--batch_size", "32",
            "--seed", str(seed), "--ot_reg", "0.002", "--lambda_cl", "0",
            "--save_dir", ".",
        ]
        # Leave stdout/stderr untouched. On Linux the child retains the same lock
        # even if the parent launcher is stopped before the training process.
        options = {"pass_fds": (handle.fileno(),)} if os.name == "posix" else {}
        status = subprocess.run(command, cwd=out, **options).returncode
        if status:
            print(f"{out.name} 退出码 {status}，停止后续任务。", file=sys.stderr, flush=True)
            raise SystemExit(status if status > 0 else 128 - status)
        record = json.loads((out / "final.json").read_text(encoding="utf-8"))
        if record["variant"] != variant or record["seed"] != seed:
            raise SystemExit("输出文件与本次实验不一致。")


def main():
    parser = argparse.ArgumentParser(description="微博 Global_noCL 全文消融")
    parser.add_argument("variant", choices=SINGLES)
    parser.add_argument("seed", nargs="?", type=int, default=123)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed 须在 0 到 4294967295 之间")
    # Do not keep a second copy of training libraries resident in the launcher.
    for name in ("torch", "ot", "transformers", "torchvision", "pandas", "PIL",
                 "numpy", "sklearn"):
        if find_spec(name) is None:
            raise SystemExit(f"当前 Python 缺少 {name}（{sys.executable}）。请先执行 conda activate myenv。")
    launch(args.variant, args.seed)


if __name__ == "__main__":
    main()
