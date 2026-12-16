"""Read saved predictions without loading images, model weights or torch.

python compare.py                                # common completed groups
python compare.py --groups main plain --detail   # paired primary comparison
python compare.py --seeds 123 456 789
"""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = "global_nocl"
GROUPS = ("main", "no_lex", "no_context", "plain", BASE)
# Each comparison switches from the second group to the first.
PAIRS = tuple(("main", key) for key in GROUPS[1:])
SECONDARY = tuple((key, BASE) for key in GROUPS[1:-1])
DRAWS = 10000
BOOT_SEED = 20261215


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"重复字段 {key}")
        obj[key] = value
    return obj


def result_path(root, name, seed):
    rel = Path(f"{name}_seed{seed}") / "final.json"
    own = root / rel
    if name == BASE and not own.exists():
        sibling = root.parent.parent / "d3_cl_2x2" / "runs" / rel
        if sibling.is_file():
            return sibling
    return own


def vector(row, key):
    data = row[key]
    if not isinstance(data, list) or not data or any(
        type(v) is not int or v < 0 or (key in ("labels", "preds", "has_image") and v > 1)
        for v in data
    ):
        raise ValueError(f"{key} 必须是非空的非负整数列表，标签、预测和配图标记限 0/1")
    return np.asarray(data, dtype=np.int64)


def read_run(path, name, seed):
    try:
        row = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
        experiment = "d3_cl_2x2" if name == BASE else "d3_fulltext_v2"
        if not isinstance(row, dict) or row["experiment"] != experiment or row["source"] != "trained":
            raise ValueError("实验版本或来源不符")
        if row["variant"] != name or type(row["seed"]) is not int or row["seed"] != seed:
            raise ValueError("组名或种子和目录不符")
        if (row["local_enabled"] is not False or type(row["lambda_cl"]) not in (float, int)
                or row["lambda_cl"] != 0):
            raise ValueError("应关闭 OT 关系分支和对比学习")
        if type(row["best_epoch"]) is not int or row["best_epoch"] < 1:
            raise ValueError("最佳轮次应为正整数")
        keys = ["train_hash", "sample_hash"] + ([] if name == BASE else ["cache_id"])
        for key in keys:
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"缺少 {key} 指纹")
        if not isinstance(row["protocol"], dict) or not row["protocol"]:
            raise ValueError("缺少共同实验设置")
        row["protocol"] = json.dumps(row["protocol"], sort_keys=True, allow_nan=False)
        keys = ["labels", "preds"] + ([] if name == BASE else ["tail_len", "has_image"])
        for key in keys:
            row[key] = vector(row, key)
            if len(row[key]) != len(row["labels"]):
                raise ValueError(f"{key} 和标签数量不一致")
        return row
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"{path} 读取或校验失败，{exc}") from exc


def load_runs(root, seeds, groups=None):
    paths = {s: {k: result_path(root, k, s) for k in GROUPS} for s in seeds}
    if groups is None:
        groups = [k for k in GROUPS if all(paths[s][k].is_file() for s in seeds)]
        if not groups:
            raise ValueError(f"在 {root} 未找到所有指定种子均完成的实验")
        omitted = [k for k in GROUPS if k not in groups]
        if omitted:
            print("未在所有种子完成，略过 " + "、".join(omitted))
    runs = {}
    common = {}
    for seed in seeds:
        runs[seed] = {}
        for name in groups:
            path = paths[seed][name]
            row = read_run(path, name, seed)
            if name == BASE:
                print(f"基线只读 {path.parent.parent.parent.name}/runs/{path.parent.name}/final.json")
            keys = ["train_hash", "sample_hash", "protocol", "labels"]
            if name != BASE:
                keys.extend(("cache_id", "tail_len", "has_image"))
            for key in keys:
                value = row.get(key)
                if not np.array_equal(common.setdefault(key, value), value):
                    raise ValueError(f"{name} seed={seed} 的 {key} 与其他结果不一致，不能配对")
            runs[seed][name] = row
    return runs


def paired_scores(labels, preds):
    """Rows are the point estimate followed by joint paired bootstrap draws.

    Encode each sample by its label and up to five predictions. Resample indices
    once per draw for every group, then count the bit patterns in small blocks.
    Adding another completed group leaves the original pair's draws unchanged.
    """
    codes = labels.astype(np.int64, copy=True)
    for index, pred in enumerate(preds.values(), 1):
        codes |= pred.astype(np.int64) << index
    n = len(labels)
    width = 1 << (len(preds) + 1)
    draws = np.empty((DRAWS + 1, width), dtype=np.int64)
    draws[0] = np.bincount(codes, minlength=width)
    rng = np.random.default_rng(BOOT_SEED)
    for start in range(1, DRAWS + 1, 128):
        block = draws[start:start + 128]
        idx = rng.integers(n, size=(len(block), n), dtype=np.int32)
        offset = np.arange(len(block))[:, None] * width
        block[:] = np.bincount((codes[idx] + offset).ravel(), minlength=block.size).reshape(block.shape)
    patterns = np.arange(width)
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


def report_strata(rows, first, second, fixed, broken):
    info = rows[second if first == BASE else first]
    tail = info["tail_len"] > 0
    image = info["has_image"] == 1
    y = info["labels"]
    masks = [("有后文有图", tail & image), ("有后文缺图", tail & ~image), ("无后文", ~tail)]
    for caption, mask in masks:
        n = int(mask.sum())
        if not n:
            print(f"    {caption}  n=0")
            continue
        nf, nb = int(fixed[mask].sum()), int(broken[mask].sum())
        positives = int(y[mask].sum())

        def f1(name):
            p = rows[name]["preds"][mask]
            return 2 * (p & y[mask]).sum() / (positives + p.sum())

        df = f"{100 * (f1(first) - f1(second)):+.4f}" if positives else "无正例"
        print(f"    {caption}  n={n}  Fake={positives}  ΔAcc {100*(nf-nb)/n:+.4f}"
              f"  ΔFake-F1 {df}  纠正 {nf}  改错 {nb}")


def report_seed(seed, rows, detail=False):
    y = next(iter(rows.values()))["labels"]
    preds = {key: row["preds"] for key, row in rows.items()}
    scores = paired_scores(y, preds)
    print(f"seed={seed}  样本 {len(y)} 条  Fake=1  左组减右组，差值单位为百分点")
    for key, row in rows.items():
        acc, f1 = scores[key][0]
        print(f"  {key:<12} 最佳轮次 {row['best_epoch']}  Acc {acc:.4%}  Fake-F1 {f1:.4%}")
    candidates = PAIRS + SECONDARY if detail or "main" not in rows else PAIRS
    pairs = [(a, b) for a, b in candidates if a in rows and b in rows]
    if not pairs and len(rows) == 2:
        pairs = [tuple(rows)]
    result = {}
    for first, second in pairs:
        label = f"{first} − {second}"
        delta = 100 * (scores[first] - scores[second])
        result[label] = delta[0]
        a, b = preds[first] == y, preds[second] == y
        fixed, broken = a & ~b, ~a & b
        print(f"  {label:<19} ΔAcc {delta[0, 0]:+.4f}  ΔFake-F1 {delta[0, 1]:+.4f}"
              f"  纠正 {fixed.sum()}  改错 {broken.sum()}")
        if detail:
            lo, hi = np.percentile(delta[1:], (2.5, 97.5), axis=0)
            print(f"    配对 95% 区间  ΔAcc [{lo[0]:+.4f}, {hi[0]:+.4f}]"
                  f"  ΔFake-F1 [{lo[1]:+.4f}, {hi[1]:+.4f}]")
            report_strata(rows, first, second, fixed, broken)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Global_noCL 与全文实验的逐样本配对比较")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--groups", nargs="+", choices=GROUPS, help="默认比较所有指定种子均完成的组")
    parser.add_argument("--detail", action="store_true", help="显示各对区间和有无后文、配图的分层变化")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("种子应互不重复，范围为 0 至 4294967295")
    if args.groups and len(set(args.groups)) != len(args.groups):
        parser.error("组名重复")
    try:
        runs = load_runs(args.root.resolve(), args.seeds, args.groups)
    except ValueError as exc:
        parser.error(str(exc))
    results = [report_seed(seed, rows, args.detail) for seed, rows in runs.items()]
    if len(results) > 1 and results[0]:
        print(f"{len(results)} 个配对种子的平均差值 ± 种子间样本标准差，不合并重复样本")
        for key in results[0]:
            values = np.stack([r[key] for r in results])
            avg, sd = values.mean(0), values.std(0, ddof=1)
            print(f"  {key}  ΔAcc {avg[0]:+.4f} ± {sd[0]:.4f}"
                  f"  ΔFake-F1 {avg[1]:+.4f} ± {sd[1]:.4f}")
    if results[0] and args.detail:
        print(f"各种子内按样本配对重采样 {DRAWS} 次，种子 {BOOT_SEED}。百分位区间不含训练波动。")
    elif results[0]:
        print("加 --detail 查看配对区间、分组和各消融相对基线的差值。")
    print("test_* 已按 Fake-F1 选模，结果仅供探索。未校正选模、事件关联或多重比较。")


if __name__ == "__main__":
    main()
