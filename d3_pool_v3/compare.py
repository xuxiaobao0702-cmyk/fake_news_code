"""Read-only paired comparison. Run from this folder, e.g.
python compare.py main attn --seeds 123 456 789
"""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np


BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261214


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"JSON 键重复 {key!r}")
        obj[key] = value
    return obj


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON 含非有限数值")
    return number


def binary_vector(record, name, n=None):
    raw = record[name]
    if not isinstance(raw, list) or not raw or any(
        type(x) is not int or x not in (0, 1) for x in raw
    ):
        raise ValueError(f"{name} 必须是非空的 0/1 整数列表")
    if n is not None and len(raw) != n:
        raise ValueError(f"{name} 与 labels 的长度不同")
    return np.asarray(raw, dtype=np.int8)


def read_run(root, variant, seed):
    path = root / f"{variant}_seed{seed}" / "final.json"
    try:
        with path.open(encoding="utf-8-sig") as stream:
            row = json.load(stream, object_pairs_hook=unique_object,
                            parse_float=finite_float, parse_constant=finite_float)
        if not isinstance(row, dict):
            raise ValueError("JSON 顶层需为对象")
        if row["variant"] != variant or type(row["seed"]) is not int or row["seed"] != seed:
            raise ValueError("variant 或 seed 与目录不一致")
        if row.get("experiment") != "d3_pool_v3":
            raise ValueError("不是本版的 final.json，请勿混用 v2 的 main/unsigned")
        history = row["source"] == "historical_checkpoint"
        if (history and variant != "d3") or (not history and row["source"] != "trained"):
            raise ValueError("不支持的结果来源")
        if not (history and row["best_epoch"] is None):
            if type(row["best_epoch"]) is not int or row["best_epoch"] < 1:
                raise ValueError("best_epoch 须为正整数")
        if not isinstance(row["sample_hash"], str) or not row["sample_hash"].strip():
            raise ValueError("缺少有效的有序样本指纹 sample_hash")
        if not isinstance(row["protocol"], dict) or not row["protocol"]:
            raise ValueError("protocol 须为非空对象")
        protocol = dict(row["protocol"])
        if "seed" in protocol:
            if type(protocol["seed"]) is not int or protocol.pop("seed") != seed:
                raise ValueError("protocol.seed 与目录不一致")
        if not protocol:
            raise ValueError("protocol 缺少共同训练设定")
        row["protocol"] = json.dumps(protocol, sort_keys=True, allow_nan=False)
        row["labels"] = binary_vector(row, "labels")
        n = len(row["labels"])
        row["preds"] = binary_vector(row, "preds", n)
        if variant != "d3":
            row["pred_mean_max"] = binary_vector(row, "pred_mean_max", n)
            if variant == "main":
                row["pred_no_prior"] = binary_vector(row, "pred_no_prior", n)
                row["pred_no_norm"] = binary_vector(row, "pred_no_norm", n)
            diag = np.asarray(row["pool_diagnostics"], dtype=float)
            expected = (n, 4 if variant == "main" else 3)
            if diag.shape != expected or not np.isfinite(diag).all():
                raise ValueError("聚合诊断记录不完整")
            row["pool_diagnostics"] = diag
            ratios = np.asarray(row["relative_norm"], dtype=float)
            if ratios.shape != (n,) or not np.isfinite(ratios).all() or (ratios < 0).any():
                raise ValueError("相对变化范数无效")
        elif row.get("pred_mean_max") is not None:
            raise ValueError("d3 不应含替换池化后的预测")
        return row
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{path} 读取或校验失败，{exc}") from exc


def metrics(y, pred):
    denom = int(y.sum() + pred.sum())
    return np.mean(y == pred), 2 * int((y & pred).sum()) / denom if denom else 0.0


def changes(y, a, b):
    right_a = a == y
    right_b = b == y
    return int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())


def mcnemar_exact(fixed, broken):
    """Two-sided conditional binomial test, equal tail convention, p <= 1."""
    n = fixed + broken
    if n == 0:
        return 1.0
    # Sum exact integer binomial coefficients before the final division.
    term = tail = 1
    for k in range(1, min(fixed, broken) + 1):
        term = term * (n - k + 1) // k
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def bootstrap_f1(y, a, b):
    """Paired, unstratified percentile CI. Each draw resamples complete triples.

    The eight (label, prediction A, prediction B) counts are sufficient for
    both F1 values. Multinomial draws are equivalent to resampling rows with
    replacement, and keep memory independent of the evaluation set size.
    """
    counts = np.bincount(4 * y + 2 * a + b, minlength=8)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = rng.multinomial(len(y), counts / len(y), size=BOOTSTRAP_DRAWS)
    codes = np.arange(8)
    positives = boot[:, codes >= 4].sum(axis=1)

    def f1(bit):
        predicted = (codes & bit) != 0
        tp = boot[:, predicted & (codes >= 4)].sum(axis=1)
        denom = positives + boot[:, predicted].sum(axis=1)
        return np.divide(2.0 * tp, denom, out=np.zeros_like(denom, dtype=float),
                         where=denom != 0)

    return np.percentile(f1(2) - f1(1), [2.5, 97.5])


def report_run(row):
    name, y, pred = row["variant"], row["labels"], row["preds"]
    acc, f1 = metrics(y, pred)
    epoch = row['best_epoch'] or '未知'
    print(f"  {name}  最佳轮次 {epoch}  Acc {acc:.4%}  Fake-F1 {f1:.4%}")
    if row["source"] == "historical_checkpoint":
        print("    历史权重重评，仅核对了本次评估配置。旧训练协议和种子需对照原日志确认。")
    if name != "d3":
        values = np.median(row["pool_diagnostics"], axis=0)
        print(f"    样本中位数  最大词权重 {values[0]:.2%}  有效词数 {values[1]:.2f}"
              f"  有效词占比 {values[2]:.2%}  局部向量相对原池化变化 {np.median(row['relative_norm']):.2%}")
        if name == "main":
            print(f"    去掉显式差异加分前后，词权重 TV 距离中位数 {values[3]:.4f}")
        for key, label in [("pred_no_prior", "去掉差异加分"), ("pred_no_norm", "去掉尺度校正"),
                           ("pred_mean_max", "切回 Mean + Max")]:
            if row.get(key) is None:
                continue
            alternate = row[key]
            alt_acc, alt_f1 = metrics(y, alternate)
            fixed, broken = changes(y, pred, alternate)
            print(f"    同权重{label}  Acc {alt_acc:.4%}  Fake-F1 {alt_f1:.4%}"
                  f"  恢复后纠正 {fixed} 条、退化 {broken} 条")
    return np.array([acc, f1])


def main():
    parser = argparse.ArgumentParser(description="比较两组相同协议下逐样本配对的测试结果")
    parser.add_argument("a", help="第一组，如 main")
    parser.add_argument("b", help="第二组，如 d3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "runs", help="实验目录，默认 runs")
    args = parser.parse_args()
    if args.a == args.b or not all(re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in (args.a, args.b)):
        parser.error("请指定两个不同的有效实验名")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("种子不可重复，须在 0 至 4294967295 之间")

    # Validate every pair before printing any scores. Do not silently drop runs.
    pairs = []
    reference = None
    for seed in args.seeds:
        pair = []
        for name in (args.a, args.b):
            try:
                row = read_run(args.root, name, seed)
            except ValueError as exc:
                parser.error(str(exc))
            if reference is None:
                reference = row
            if row["sample_hash"] != reference["sample_hash"] or not np.array_equal(
                row["labels"], reference["labels"]
            ):
                parser.error(f"{name} seed={seed} 的有序样本指纹或标签与首组不一致")
            if row["protocol"] != reference["protocol"]:
                parser.error(f"{name} seed={seed} 的训练协议与首组不一致")
            pair.append(row)
        pairs.append(pair)

    y = reference["labels"]
    print(f"配对比较 {args.a} - {args.b}，差值单位为百分点。每组 {len(y)} 条，Fake=1。")
    print(f"Fake-F1 使用 {BOOTSTRAP_DRAWS} 次配对样本自助重采样，随机种子 {BOOTSTRAP_SEED}。")
    deltas = []
    for a, b in pairs:
        print(f"seed={a['seed']}")
        delta = 100 * (report_run(a) - report_run(b))
        deltas.append(delta)
        fixed, broken = changes(y, a["preds"], b["preds"])
        p = mcnemar_exact(fixed, broken)
        p_text = f"p={p:.6g}" if p >= 1e-300 else "p<1e-300"
        lo, hi = 100 * bootstrap_f1(y, a["preds"], b["preds"])
        print(f"  从 {args.b} 切换到 {args.a}，纠正 {fixed} 条、退化 {broken} 条")
        print(f"  ΔAcc {delta[0]:+.4f}  双侧精确 McNemar {p_text}")
        print(f"  ΔFake-F1 {delta[1]:+.4f}  配对 bootstrap 95% 百分位区间 [{lo:+.4f}, {hi:+.4f}]")

    diffs = np.asarray(deltas)
    print(f"共 {len(pairs)} 个配对种子，各种子等权。")
    for name, column in zip(("Acc", "Fake-F1"), diffs.T):
        sd = f"{np.std(column, ddof=1):.4f}" if len(column) > 1 else "无法估计（单种子）"
        print(f"  Δ{name} 均值 {np.mean(column):+.4f}  种子间样本标准差 {sd}")
    print("test_* 已参与按 Fake-F1 选模。上述 p 值和区间仅供探索，未校正选模或多重比较，"
          "不能据此宣称独立测试显著。")
    print("各种子共用同一批样本，不可合并为独立观测。单种子区间不反映训练波动。"
          "同权重切换池化仅诊断模型依赖，不能替代重新训练的消融。")


if __name__ == "__main__":
    main()
