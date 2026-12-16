"""Check Global_noCL truncation on Weibo train files only. No GPU or training."""
import argparse
from pathlib import Path
from statistics import median

import pandas as pd


LIMIT = 77
DATA = "/mnt/data/xuxiaobao/weibo"
CLIP = "/home/xuxiaobao/data/chinese_clip_model"


def measure(csv_path, tokenizer, budget):
    frame = pd.read_csv(csv_path, usecols=["clean_text", "img_path"])
    texts = frame["clean_text"].fillna("[NO_TEXT]").astype(str).tolist()
    paths = frame["img_path"].fillna("").astype(str).tolist()
    result = []
    for start in range(0, len(texts), 128):
        batch = texts[start:start + 128]
        raw = tokenizer(batch, add_special_tokens=False, padding=False,
                        truncation=False, verbose=False)["input_ids"]
        clipped = tokenizer(batch, padding=False, truncation=True,
                            max_length=LIMIT, verbose=False)["input_ids"]
        for index, (ids, actual) in enumerate(zip(raw, clipped), start):
            if tokenizer.build_inputs_with_special_tokens(ids[:budget]) != actual:
                raise RuntimeError("实际分词方式与按右侧截断的假设不一致，请先核对分词器。")
            path = paths[index].strip()
            present = path.lower() != "null" and bool(path) and Path(path).name != "image_place.jpg"
            result.append((max(0, len(ids) - budget), present))
    return result


def report(name, rows):
    total = len(rows)
    if not total:
        print(f"{name}  无样本")
        return
    tails = [count for count, _ in rows if count > 0]
    usable = sum(1 for count, present in rows if count >= 16 and present)
    mid = median(tails) if tails else 0
    print(f"{name}  截断 {len(tails)}/{total} ({len(tails)/total:.1%})  "
          f"被截部分中位数 {mid:g} token  有配图路径且后文≥16 token {usable}/{total} ({usable/total:.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(DATA))
    parser.add_argument("--clip", default=CLIP)
    args = parser.parse_args()
    from transformers import ChineseCLIPProcessor
    tokenizer = ChineseCLIPProcessor.from_pretrained(args.clip, local_files_only=True).tokenizer
    budget = LIMIT - tokenizer.num_special_tokens_to_add(pair=False)
    if budget <= 0 or tokenizer.truncation_side != "right":
        raise ValueError("需要核对本地 tokenizer 的特殊符号数和截断方向。")
    print(f"仅训练集  输入上限 {LIMIT} token  正文容量 {budget} token")
    combined = []
    for group, name in [("rumor", "谣言"), ("nonrumor", "非谣言")]:
        rows = measure(args.data / f"train_{group}_data.csv", tokenizer, budget)
        report(name, rows)
        combined.extend(rows)
    report("合计", combined)


if __name__ == "__main__":
    main()
