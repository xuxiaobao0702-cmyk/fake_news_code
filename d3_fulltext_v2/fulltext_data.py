"""Shared Weibo input ordering, metadata and feature-cache checks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline import RumorDataset, sample_digest

ROOT = Path(__file__).resolve().parent
DATA = Path("/mnt/data/xuxiaobao/weibo")
PLACE = DATA / "image_place.jpg"
CACHE = ROOT / "fulltext_v2.npz"
VERSION = "fulltext-2.0"
GROUPS = ("main", "no_lex", "no_context", "plain")


def read_split(root, split, processor):
    # The order, NaN handling and label conversion are those of Global_noCL.
    frame = pd.concat([pd.read_csv(str(root / f"{split}_{part}_data.csv"))
                       for part in ("rumor", "nonrumor")])
    return RumorDataset(frame, processor)


def fingerprint(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        item = np.ascontiguousarray(arrays[key])
        h.update(json.dumps((key, str(item.dtype), item.shape)).encode())
        h.update(item.tobytes())
    return h.hexdigest()


def load_checked(path, train, test):
    with np.load(path, allow_pickle=False) as archive:
        values = {k: archive[k] for k in archive.files}
    cid = str(values.pop("cache_id"))
    if cid != fingerprint(values) or str(values["version"]) != VERSION:
        raise ValueError("缓存损坏或版本不符，请重新生成。")
    if (str(values["train_hash"]) != sample_digest(train)
            or str(values["sample_hash"]) != sample_digest(test)
            or int(values["n_train"]) != len(train)):
        raise ValueError("数据内容或排列顺序与缓存不符，请重新生成。")
    size = len(train) + len(test)
    for key in ("tail_len", "has_image", "lex"):
        if values[key].shape != (size,) or not np.isfinite(values[key]).all():
            raise ValueError(f"缓存字段 {key} 校验失败。")
    p, v = values["offsets"], values["segments"]
    if (p.shape != (size + 1,) or p.dtype.kind != "i" or p[0] != 0
            or (np.diff(p) < 1).any() or p[-1] != len(v) or v.shape != (len(v), 512)
            or not np.isfinite(v).all() or not np.isin(values["has_image"], (0,1)).all()
            or (values["tail_len"] < 0).any()):
        raise ValueError("缓存形状或图片掩码不符。")
    return cid, values


def features(cache, variant):
    # No masked branch sees a replacement feature. Its input is absent.
    seg = torch.from_numpy(cache["segments"])
    bounds = cache["offsets"]
    rows = []
    for i in range(len(bounds) - 1):
        example = {}
        if variant != "no_context":
            example["segments"] = seg[bounds[i]:bounds[i+1]]
            example["photo"] = float(cache["has_image"][i])
        if variant != "no_lex":
            example["lex"] = float(cache["lex"][i])
        rows.append(example)
    return rows


class RowContext(torch.utils.data.Dataset):
    def __init__(self, dataset, extras):
        if len(dataset) != len(extras):
            raise ValueError("特征与原数据行数不一致。")
        self.dataset, self.extras = dataset, extras

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index], self.extras[index]


def add_context(collate):
    def assemble(batch):
        rows, extra = zip(*batch)
        text, image, labels = collate(rows)
        if "segments" in extra[0]:
            segments = [row["segments"] for row in extra]
            text["segments"] = torch.nn.utils.rnn.pad_sequence(segments, batch_first=True)
            width = text["segments"].shape[1]
            text["mask"] = torch.arange(width)[None,:] < torch.tensor([len(s) for s in segments])[:,None]
            text["photo"] = torch.tensor([row["photo"] for row in extra], dtype=torch.float32)
        if "lex" in extra[0]:
            text["lex"] = torch.tensor([row["lex"] for row in extra], dtype=torch.float32)
        return text, image, labels
    return assemble
