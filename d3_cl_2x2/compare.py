"""Paired comparisons for the original D3 local module x contrastive loss.

python compare.py                         # all four runs, seed 123
python compare.py --cl off                # only D3 and global without CL
python compare.py --seeds 123 456 789     # no pooling of repeated samples
"""
import argparse
import json
from pathlib import Path

import numpy as np


GROUPS = {
    "d3": (True, 0.1),
    "global": (False, 0.1),
    "d3_nocl": (True, 0.0),
    "global_nocl": (False, 0.0),
}
# Effects are first minus second. Counts refer to switching from second to first.
PAIRS = (
    ("开 CL 时的局部增益", "d3", "global"),
    ("关 CL 时的局部增益", "d3_nocl", "global_nocl"),
    ("有局部时的 CL 增益", "d3", "d3_nocl"),
    ("无局部时的 CL 增益", "global", "global_nocl"),
)
INTERACTION = "交互（关 CL 局部增益 − 开 CL 局部增益）"
DRAWS = 10000
BOOT_SEED = 20261215


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"重复字段 {key}")
        obj[key] = value
    return obj


def vector(record, key):
    data = record[key]
    if not isinstance(data, list) or not data or any(
        type(v) is not int or v not in (0, 1) for v in data
    ):
        raise ValueError(f"{key} 应为非空的 0/1 整数列表")
    return np.asarray(data, dtype=np.int64)


def read_run(root, name, seed):
    path = root / f"{name}_seed{seed}" / "final.json"
    try:
        row = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
        if not isinstance(row, dict) or row["experiment"] != "d3_cl_2x2":
            raise ValueError("不是本次 D3 × CL 实验")
        if row["variant"] != name or type(row["seed"]) is not int or row["seed"] != seed:
            raise ValueError("实验名或种子和目录不一致")
        local, weight = GROUPS[name]
        if (row["local_enabled"] is not local or type(row["lambda_cl"]) not in (float, int)
                or row["lambda_cl"] != weight):
            raise ValueError("局部模块开关或 CL 权重与实验名不符")
        historical = row["source"] == "historical_checkpoint"
        if (historical and name != "d3") or (not historical and row["source"] != "trained"):
            raise ValueError("未知来源，只有原 D3 可使用已复评的历史权重")
        epoch = row["best_epoch"]
        if not (historical and epoch is None) and (type(epoch) is not int or epoch < 1):
            raise ValueError("最佳轮次应为正整数")
        if not isinstance(row["sample_hash"], str) or not row["sample_hash"].strip():
            raise ValueError("缺少评估样本指纹")
        if historical:
            if row["train_hash"] is not None:
                raise ValueError("不能从旧权重核实训练样本指纹")
        elif not isinstance(row["train_hash"], str) or not row["train_hash"].strip():
            raise ValueError("缺少训练样本指纹")
        if not isinstance(row["protocol"], dict) or not row["protocol"]:
            raise ValueError("缺少共同实验设置")
        row["protocol"] = json.dumps(row["protocol"], sort_keys=True, allow_nan=False)
        row["labels"] = vector(row, "labels")
        row["preds"] = vector(row, "preds")
        if len(row["labels"]) != len(row["preds"]):
            raise ValueError("预测与标签长度不一致")
        return row
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"{path} 读取或校验失败，{exc}") from exc


def load_runs(root, seeds, cl):
    names = [k for k, (_, w) in GROUPS.items() if cl == "both" or (cl == "on") == bool(w)]
    runs = {}
    reference = train_hash = None
    for seed in seeds:
        runs[seed] = {}
        for name in names:
            row = read_run(root, name, seed)
            if reference is None:
                reference = row
            if (row["sample_hash"] != reference["sample_hash"]
                    or not np.array_equal(row["labels"], reference["labels"])):
                raise ValueError(f"{name} seed={seed} 评估样本、顺序或标签不一致")
            if row["protocol"] != reference["protocol"]:
                raise ValueError(f"{name} seed={seed} 共同实验设置不一致")
            if row["train_hash"] is not None:
                if train_hash is None:
                    train_hash = row["train_hash"]
                if train_hash != row["train_hash"]:
                    raise ValueError(f"{name} seed={seed} 训练样本或顺序不一致")
            runs[seed][name] = row
    return runs


def paired_scores(labels, preds):
    """Row 0 is observed. Rows 1..DRAWS jointly bootstrap all models.

    Each news item has at most 5 bits (label and four predictions). Sampling
    counts of the 32 possible patterns is exactly equivalent to resampling
    complete items. In particular, the four cells never use independent draws.
    """
    codes = labels.astype(np.int64, copy=True)
    for index, pred in enumerate(preds.values(), 1):
        codes += pred.astype(np.int64) << index
    counts = np.bincount(codes, minlength=1 << (len(preds) + 1))
    n = len(labels)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.vstack((counts, rng.multinomial(n, counts / n, size=DRAWS)))
    patterns = np.arange(len(counts))
    true = (patterns & 1) != 0
    positives = draws[:, true].sum(axis=1)
    scores = {}
    for index, name in enumerate(preds, 1):
        positive = (patterns & (1 << index)) != 0
        correct = draws[:, true == positive].sum(axis=1)
        tp = draws[:, true & positive].sum(axis=1)
        denom = positives + draws[:, positive].sum(axis=1)
        f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
        scores[name] = np.column_stack((correct / n, f1))
    return scores


def differences(scores):
    diffs = {label: 100 * (scores[first] - scores[second])
             for label, first, second in PAIRS if first in scores and second in scores}
    if len(diffs) == len(PAIRS):
        diffs[INTERACTION] = diffs[PAIRS[1][0]] - diffs[PAIRS[0][0]]
    return diffs


def report_seed(seed, rows):
    y = next(iter(rows.values()))["labels"]
    preds = {key: row["preds"] for key, row in rows.items()}
    scores = paired_scores(y, preds)
    print(f"\nseed={seed}，配对样本 {len(y)} 条，Fake=1")
    for key, row in rows.items():
        acc, f1 = scores[key][0]
        epoch = row["best_epoch"] or "未知"
        print(f"  {key:<12} 最佳轮次 {epoch}    Acc {acc:.4%}    Fake-F1 {f1:.4%}")
        if row["source"] == "historical_checkpoint":
            print("    历史 D3 复评。旧训练数据、超参、种子和选模流程未由权重核实，需核对原日志。")
    diffs = differences(scores)
    for label, first, second in PAIRS:
        if label not in diffs:
            continue
        a, b = preds[first] == y, preds[second] == y
        fixed, broken = int((a & ~b).sum()), int((~a & b).sum())
        da, df = diffs[label][0]
        print(f"  {label}  {first} − {second}    Acc {da:+.4f}    Fake-F1 {df:+.4f}"
              f"    纠正 {fixed} 条，改错 {broken} 条")
    target = INTERACTION if INTERACTION in diffs else next(iter(diffs))
    lo, hi = np.percentile(diffs[target][1:], (2.5, 97.5), axis=0)
    print(f"  {target} 的配对结果")
    for i, metric in enumerate(("Acc", "Fake-F1")):
        print(f"    {metric} {diffs[target][0, i]:+.4f}    95% 区间 [{lo[i]:+.4f}, {hi[i]:+.4f}]")
    return {key: values[0] for key, values in diffs.items()}


def main():
    parser = argparse.ArgumentParser(description="原始 D3 局部模块与对比学习的 2×2 配对实验")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--cl", choices=("on", "off", "both"), default="both",
                        help="默认读取四组。on 或 off 只读取对应的两组")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("种子应互不重复，范围为 0 至 4294967295")
    try:
        runs = load_runs(args.root, args.seeds, args.cl)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"差值单位为百分点。按样本联合重采样 {DRAWS} 次，百分位区间，重采样种子 {BOOT_SEED}。")
    results = [report_seed(seed, rows) for seed, rows in runs.items()]
    if len(results) > 1:
        print(f"\n{len(results)} 个配对种子的均值 ± 种子间样本标准差，不合并重复样本")
        for key in results[0]:
            values = np.stack([r[key] for r in results])
            avg, sd = values.mean(0), values.std(0, ddof=1)
            print(f"  {key}    Acc {avg[0]:+.4f} ± {sd[0]:.4f}"
                  f"    Fake-F1 {avg[1]:+.4f} ± {sd[1]:.4f}")
    else:
        print("单种子结果无法估计训练波动。")
    if args.cl == "both":
        print("交互为正只表示关 CL 后局部增益更大，也可能是全局组下降更多。请同时对照四组绝对表现。")
    else:
        print("只比较一个 CL 条件，需四组齐全才可估计交互。")
    print("test_* 已用于按 Fake-F1 选模。区间未校正选模、事件相关性或多重比较，仅作探索。")


if __name__ == "__main__":
    main()
