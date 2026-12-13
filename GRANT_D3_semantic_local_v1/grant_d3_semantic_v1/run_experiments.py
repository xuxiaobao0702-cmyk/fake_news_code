"""Run controlled variants sequentially; a failed run stops the queue.

Examples:
  python run_experiments.py --stage pilot --dry-run
  python run_experiments.py --stage pilot --seeds 123 -- --dataset weibo
  python run_experiments.py --stage ablation --seeds 123 42 2026 -- --dataset mr2 --mr2-language en
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys


STAGES = {
    "pilot": ("d3_stats", "main", "plain_local", "no_local"),
    "ablation": ("main", "no_ot", "no_context", "no_compare", "mean_pool", "no_local"),
    "controls": ("d3_stats", "plain_local"),
}
VARIANTS = ("main", "no_ot", "no_context", "no_compare", "mean_pool",
            "no_local", "plain_local", "d3_stats")


def display_command(command):
    return " ".join(shlex.quote(part) for part in command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGES), default="pilot")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--output-root", "--output_root", default="runs_d3_semantic/pilot")
    parser.add_argument("--dry-run", "--dry_run", action="store_true")
    parser.add_argument("--skip-completed", "--skip_completed", action="store_true",
                        help="Skip an exact completed run with matching variant, seed and forwarded arguments")
    args, forwarded = parser.parse_known_args(argv)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    prohibited = {"--variant", "--seed", "--save-dir", "--save_dir", "--mode", "--checkpoint"}
    if any(token.split("=", 1)[0] in prohibited for token in forwarded):
        parser.error("variant/seed/save-dir/mode/checkpoint are controlled by the runner")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Duplicate seeds")
    variants = args.variants or STAGES[args.stage]
    if len(variants) != len(set(variants)):
        parser.error("Duplicate variants")
    script = Path(__file__).resolve().parent / "train.py"
    root = Path(args.output_root).expanduser().resolve()
    jobs = []
    # Keep each model seed paired across variants; use the same source CSV/JSON files.
    for seed in args.seeds:
        for variant in variants:
            directory = root / ("{}_seed{}".format(variant, seed))
            command = [sys.executable, "-u", str(script), "--mode", "train",
                       "--variant", variant, "--seed", str(seed), "--save-dir", str(directory)] + forwarded
            jobs.append((variant, seed, directory, command))
            print(display_command(command), flush=True)
    if args.dry_run:
        print("Dry run only: no training started and no output directories created.")
        return
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "queue_plan.json"
    plan = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "stage": args.stage, "variants": list(variants), "seeds": args.seeds,
            "forwarded_arguments": forwarded,
            "jobs": [{"variant": v, "seed": s, "directory": str(d), "command": c}
                     for v, s, d, c in jobs]}
    if plan_path.exists():
        previous = json.loads(plan_path.read_text(encoding="utf-8"))
        if previous.get("forwarded_arguments") != forwarded:
            raise ValueError("Existing queue uses different training arguments. Choose a new output-root.")
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    for variant, seed, directory, command in jobs:
        summary_path = directory / "summary.json"
        if args.skip_completed and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") == "complete" and summary.get("variant") == variant and summary.get("seed") == seed:
                from train import make_parser, resolve_data_args, source_hashes
                expected = make_parser().parse_args(command[3:])
                resolve_data_args(expected)
                config_path = directory / "run_config.json"
                if not config_path.is_file():
                    raise ValueError("Completed summary lacks run_config: {}".format(directory))
                saved = json.loads(config_path.read_text(encoding="utf-8"))
                mismatches = []
                for key, value in vars(expected).items():
                    if key == "device" and value is None:
                        continue
                    if saved.get("arguments", {}).get(key) != value:
                        mismatches.append(key)
                if mismatches or saved.get("source_hashes") != source_hashes():
                    raise ValueError("Cannot skip {}: training arguments {} or source hashes differ. "
                                     "Use a new output-root.".format(directory, mismatches))
                print("Skipping completed {} seed {}".format(variant, seed), flush=True)
                continue
        log_path = root / ("{}_seed{}.log".format(variant, seed))
        if log_path.exists() and not args.skip_completed:
            raise FileExistsError("Log already exists: {}. Choose a new output-root.".format(log_path))
        print("Starting {} seed {}. Log: {}".format(variant, seed, log_path), flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                result = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if result != 0:
            raise SystemExit("{} seed {} failed (exit {}). Queue stopped. See {}".format(
                variant, seed, result, log_path))
    print("Queue complete. Weibo runs include the best-checkpoint final_test report; "
          "MR2 test evaluation remains a separate command.", flush=True)


if __name__ == "__main__":
    main()
