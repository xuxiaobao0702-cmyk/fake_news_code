"""Cache segmented Chinese-CLIP text and cross-fitted lexical predictions."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from baseline import ChineseCLIPModel, ChineseCLIPProcessor, CHINESE_CLIP_PATH, sample_digest, set_seed
from fulltext_data import CACHE, DATA, VERSION, fingerprint, read_split
from lexical import lexical_scores


def windows(ids, stops, limit=40, overlap=8):
    # Every token is covered. A short overlap keeps context at the boundary.
    if not 0 <= overlap < limit // 2:
        raise ValueError("Invalid window overlap")
    if not ids:
        yield []
        return
    start = 0
    while True:
        end = min(len(ids), start + limit)
        if end < len(ids):
            for i in range(end, start + limit // 2, -1):
                if ids[i - 1] in stops:
                    end = i
                    break
        yield ids[start:end]
        if end == len(ids):
            break
        start = end - overlap


def tokenize_all(texts, tok):
    limit = 77 - tok.num_special_tokens_to_add(pair=False)
    if limit < 40 or tok.truncation_side != "right":
        raise ValueError("分词器与主干不符。")
    stops = set(tok.convert_tokens_to_ids(list("。！？，!?；;，,")))
    stops.discard(tok.unk_token_id)
    blocks, ptr, tail_len, keys = [], [0], [], []
    for start in range(0, len(texts), 128):
        batch = texts[start:start+128]
        ids = tok(batch, add_special_tokens=False, truncation=False, padding=False,
                  verbose=False)["input_ids"]
        visible = tok(batch, truncation=True, max_length=77, padding=False)["input_ids"]
        for raw, cut in zip(ids, visible):
            if tok.build_inputs_with_special_tokens(raw[:limit]) != cut:
                raise ValueError("截断方式不一致。")
            keys.append(hashlib.sha256(np.asarray(cut, dtype="<i4").tobytes()).hexdigest())
            blocks.extend(tok.build_inputs_with_special_tokens(w) for w in windows(raw, stops))
            ptr.append(len(blocks))
            tail_len.append(max(0, len(raw)-limit))
    return blocks, np.array(ptr, dtype=np.int64), tail_len, keys


def vectors(out):
    if not torch.is_tensor(out):
        out = out.pooler_output
    if out.ndim != 2 or out.shape[-1] != 512 or not torch.isfinite(out).all():
        raise ValueError("需要 Chinese-CLIP 的 512 维投影向量。")
    return F.normalize(out.float(), dim=-1).cpu().numpy()


def encode_text(model, tok, blocks, batch, device):
    encoded = np.empty((len(blocks), 512), dtype=np.float32)
    for j in range(0, len(blocks), batch):
        x = tok.pad({"input_ids": blocks[j:j + batch]}, padding=True,
                    return_attention_mask=True, return_tensors="pt")
        y = model.get_text_features(input_ids=x["input_ids"].to(device),
                                    attention_mask=x["attention_mask"].to(device))
        values = vectors(y)
        encoded[j:j + len(values)] = values
    return encoded


def read_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB").resize((224, 224))


def photo_flags(paths, place):
    placeholder = read_rgb(place).tobytes() if place.is_file() else None
    seen = {}
    for path in paths:
        if path is None or str(path).strip() in ("", "Null") or Path(path) == place:
            if placeholder is None:
                raise FileNotFoundError(place)
            yield 0
            continue
        if path not in seen:
            seen[path] = int(read_rgb(path).tobytes() != placeholder)
        yield seen[path]


@torch.no_grad()
def build_cache(train, test, model, proc, place, batch, device):
    model.eval()
    texts, labels, groups, lengths, flags = [], [], [], [], []
    matrix, offsets = [], [0]
    for ds, name in ((train, "train"), (test, "test")):
        text, paths, targets = zip(*(ds[i] for i in range(len(ds))))
        if name == "train":
            labels = list(targets)
        blocks, ptr, sizes, keys = tokenize_all(text, proc.tokenizer)
        matrix.append(encode_text(model, proc.tokenizer, blocks, batch, device))
        offsets.extend((ptr[1:] + offsets[-1]).tolist())
        texts.extend(text)
        groups.extend(keys)
        lengths.extend(sizes)
        flags.extend(photo_flags(paths, place))
        print(f"{name} 句段编码完成，{len(ds)} 条。", flush=True)
    print("按相同前文分组，只用训练折拟合字符短语分类器。", flush=True)
    lexical = lexical_scores(texts, labels, groups, seed=123)
    values = dict(version=np.array(VERSION), n_train=np.array(len(train)),
                  train_hash=np.array(sample_digest(train)), sample_hash=np.array(sample_digest(test)),
                  segments=np.concatenate(matrix), offsets=np.array(offsets, dtype=np.int64),
                  tail_len=np.array(lengths, dtype=np.int32), has_image=np.array(flags, dtype=np.uint8),
                  lex=np.asarray(lexical, dtype=np.float32))
    values["cache_id"] = np.array(fingerprint(values))
    return values


def write_cache(path, values):
    # Build under a unique name. A concurrent job cannot overwrite an existing cache.
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("xb") as handle:
        np.savez_compressed(handle, **values)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32, help="仅离线编码批大小")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch 必须为正")
    if CACHE.exists():
        raise SystemExit(f"已有缓存 {CACHE}，没有改动。数据与模型未变时请直接运行训练。")
    set_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ChineseCLIPProcessor.from_pretrained(CHINESE_CLIP_PATH, local_files_only=True)
    train, test = [read_split(DATA, name, proc) for name in ("train", "test")]
    print(f"一次性准备全文特征，设备 {device}。", flush=True)
    model = ChineseCLIPModel.from_pretrained(CHINESE_CLIP_PATH, local_files_only=True).to(device)
    cache = build_cache(train, test, model, proc, DATA / "image_place.jpg", args.batch, device)
    write_cache(CACHE, cache)
    print(f"已生成 {CACHE.name}，无需重复准备。")


if __name__ == "__main__":
    main()
