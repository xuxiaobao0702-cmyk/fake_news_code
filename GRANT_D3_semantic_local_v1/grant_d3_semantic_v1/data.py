"""Data adapters recovered from the user's saved Chinese-CLIP experiment.

Weibo uses clean_text/img_path/label CSV columns.  MR2 uses a dictionary of
caption/image_path/label records; class 2 is excluded exactly as in the source.
Weibo follows the user's D3 protocol: all train rows train the model, and the
test CSVs are the per-epoch selection set and the final reporting set.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


MR2_LANGUAGE_RANGES = {
    "train": {"zh": (0, 6405), "en": (6406, 11183)},
    "val": {"zh": (0, 713), "en": (714, 1308)},
    "test": {"zh": (729, 1307), "en": (0, 728)},
}


@dataclass(frozen=True)
class NewsSample:
    sample_id: str
    text: str
    image_path: str
    label: int


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def samples_sha256(samples):
    """Hashes IDs/text/labels/resolved paths, not the image pixel bytes."""
    records = [asdict(sample) for sample in samples]
    encoded = json.dumps(records, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def class_counts(samples):
    return {"real_0": sum(x.label == 0 for x in samples),
            "fake_1": sum(x.label == 1 for x in samples)}


def _label(value, source):
    try:
        numeric = float(value)
        result = int(numeric)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid label in {}: {!r}".format(source, value)) from exc
    if not math.isfinite(numeric) or numeric != result or result not in (0, 1, 2):
        raise ValueError("Expected integer label 0/1 (MR2 also allows 2), got {!r} in {}"
                         .format(value, source))
    return result


def _image_path(value, root):
    raw = "" if value is None else str(value).strip()
    if raw.lower() in ("", "null", "none", "nan"):
        return ""
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path(root) / path
    return str(path.resolve())


def read_weibo(root, split, image_root=None):
    root = Path(root).expanduser().resolve()
    image_root = Path(image_root).expanduser().resolve() if image_root else root
    files = [root / (split + "_rumor_data.csv"),
             root / (split + "_nonrumor_data.csv")]
    samples = []
    for path in files:
        if not path.is_file():
            raise FileNotFoundError("Missing Weibo CSV: {}".format(path))
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"clean_text", "img_path", "label"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError("{} requires CSV columns {}. Found {}".format(
                    path, sorted(required), reader.fieldnames))
            for index, row in enumerate(reader):
                identifier = "weibo/{}:{}".format(path.name, index)
                label = _label(row["label"], identifier)
                if label not in (0, 1):
                    raise ValueError("Weibo label must be 0 or 1: {}".format(identifier))
                text = (row["clean_text"] or "").strip() or "[NO_TEXT]"
                samples.append(NewsSample(identifier, text,
                    _image_path(row["img_path"], image_root), label))
    return samples, files


def read_mr2(root, split, language="all", image_root=None):
    if language not in ("all", "zh", "en"):
        raise ValueError("mr2_language must be all, zh, or en")
    root = Path(root).expanduser().resolve()
    image_root = Path(image_root).expanduser().resolve() if image_root else root
    path = root / ("dataset_items_" + split + ".json")
    with path.open("r", encoding="utf-8-sig") as stream:
        records = json.load(stream)
    if not isinstance(records, dict):
        raise ValueError("MR2 JSON must be keyed by numeric sample IDs: {}".format(path))
    samples = []
    for key, record in records.items():
        numeric_id = int(key)
        identifier = "mr2/{}/{}".format(split, key)
        label = _label(record["label"], identifier)
        if label == 2:
            continue
        if language != "all":
            low, high = MR2_LANGUAGE_RANGES[split][language]
            if not low <= numeric_id <= high:
                continue
        text = str(record.get("caption") or "").strip() or "[NO_TEXT]"
        samples.append(NewsSample(identifier, text,
            _image_path(record.get("image_path"), image_root), label))
    return samples, [path]


def validate_images(samples, drop_missing=False, placeholder_path=None):
    if placeholder_path:
        placeholder_path = str(Path(placeholder_path).expanduser().resolve())
        if not Path(placeholder_path).is_file():
            raise FileNotFoundError("Explicit placeholder image does not exist: {}".format(placeholder_path))
    good, missing = [], []
    for sample in samples:
        if sample.image_path and Path(sample.image_path).is_file():
            good.append(sample)
        else:
            missing.append({"sample_id": sample.sample_id, "label": sample.label,
                            "image_path": sample.image_path,
                            "action": "placeholder" if placeholder_path else "drop" if drop_missing else "error"})
            if placeholder_path:
                good.append(NewsSample(sample.sample_id, sample.text, placeholder_path, sample.label))
                missing[-1]["replacement_image"] = placeholder_path
    if missing and not drop_missing and not placeholder_path:
        examples = "\n".join("  {}: {}".format(row["sample_id"],
            row["image_path"] or "<empty>") for row in missing[:10])
        raise FileNotFoundError(
            "{} samples have missing images. No placeholder was substituted.\n{}\n"
            "Fix paths, explicitly use --missing-image-policy placeholder, or "
            "use --drop-missing-images (which changes the evaluation population). "
            "Every replacement/exclusion is recorded."
            .format(len(missing), examples))
    if not good:
        raise ValueError("No usable samples remain after checking image paths")
    return good, missing


def load_splits(args, include_test=False):
    """Use Weibo train/test selection as in D3; preserve MR2's supplied splits.

    For Weibo, val and test refer to the same test-CSV rows and are always
    loaded. include_test controls extra test loading only for MR2.
    """
    source_files, excluded = [], {}
    missing_policy = getattr(args, "missing_image_policy", "error")
    placeholder = getattr(args, "placeholder_image", None) if missing_policy == "placeholder" else None
    drop_missing = args.drop_missing_images or missing_policy == "drop"
    if args.dataset == "weibo":
        train, files = read_weibo(args.weibo_root, "train", args.image_root)
        source_files.extend(files)
        train, excluded["train"] = validate_images(train, drop_missing, placeholder)
        test, files = read_weibo(args.weibo_root, "test", args.image_root)
        source_files.extend(files)
        test, excluded["test"] = validate_images(test, drop_missing, placeholder)
        val = test
        policy = "uploaded D3 Weibo protocol: full train CSVs for training; test CSVs for epoch selection and final reporting"
        data_protocol = "weibo_train_test_selection"
        test_loaded = True
    else:
        train, files = read_mr2(args.mr2_root, "train", args.mr2_language, args.image_root)
        source_files.extend(files)
        val, files = read_mr2(args.mr2_root, "val", args.mr2_language, args.image_root)
        source_files.extend(files)
        train, excluded["train"] = validate_images(train, drop_missing, placeholder)
        val, excluded["val"] = validate_images(val, drop_missing, placeholder)
        test = []
        if include_test:
            test, files = read_mr2(args.mr2_root, "test", args.mr2_language, args.image_root)
            source_files.extend(files)
            test, excluded["test"] = validate_images(test, drop_missing, placeholder)
        policy = "provided MR2 train/val/test files; label 2 excluded; labels 0/1 retained"
        data_protocol = "mr2_provided_splits"
        test_loaded = include_test
    if any(len({sample.label for sample in subset}) != 2 for subset in (train, val)):
        raise ValueError("Both training and validation sets must contain labels 0 and 1")
    manifest = {
        "protocol": policy,
        "data_protocol": data_protocol,
        "selection_uses_test": args.dataset == "weibo",
        "training_holdout_created": False,
        "dataset": args.dataset,
        "mr2_language": args.mr2_language if args.dataset == "mr2" else None,
        "split_seed": None,
        "val_fraction": None,
        "train_sample_ids": [sample.sample_id for sample in train],
        "val_sample_ids": [sample.sample_id for sample in val],
        "sample_hashes": {"train": samples_sha256(train), "val": samples_sha256(val)},
        "counts": {"train": {"n": len(train), **class_counts(train)},
                   "val": {"n": len(val), **class_counts(val)}},
        "source_files": [{"path": str(path), "sha256": file_sha256(path)} for path in source_files],
        "missing_image_policy": missing_policy,
        "missing_image_actions": excluded,
        "excluded_missing_images": excluded if drop_missing else {},
        "test_loaded": test_loaded,
        "hash_scope": "source metadata files and ordered sample IDs/text/labels/resolved paths; not image pixels",
    }
    if test_loaded:
        manifest["test_sample_ids"] = [sample.sample_id for sample in test]
        manifest["sample_hashes"]["test"] = samples_sha256(test)
        manifest["counts"]["test"] = {"n": len(test), **class_counts(test)}
    identity = {"train": manifest["sample_hashes"]["train"],
                "val": manifest["sample_hashes"]["val"]}
    manifest["split_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {"train": train, "val": val, "test": test}, manifest


class NewsDataset:
    def __init__(self, samples):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class NewsCollator:
    """Top-level, picklable collator. No train/validation augmentation mismatch."""
    def __init__(self, processor, max_length=77):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, samples):
        import torch
        from PIL import Image
        images = []
        for sample in samples:
            try:
                with Image.open(sample.image_path) as image:
                    # Same explicit square resize as the recovered experiment.
                    images.append(image.convert("RGB").resize((224, 224)))
            except Exception as exc:
                raise RuntimeError("Cannot decode image for {}: {}".format(
                    sample.sample_id, sample.image_path)) from exc
        text_inputs = self.processor(text=[sample.text for sample in samples],
            return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        image_inputs = self.processor(images=images, return_tensors="pt")
        return {"text_inputs": dict(text_inputs), "image_inputs": dict(image_inputs),
                "labels": torch.tensor([sample.label for sample in samples], dtype=torch.long),
                "sample_ids": [sample.sample_id for sample in samples]}
