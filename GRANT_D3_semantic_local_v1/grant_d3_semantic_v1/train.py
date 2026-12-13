"""Train/evaluate semantic local evidence experiments based on the uploaded D3.

Weibo follows the uploaded D3 protocol: the complete train CSVs train the model,
and test CSVs select checkpoints each epoch and supply the final report. MR2
retains its supplied train/validation/test sets. No accuracy is promised.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from data import NewsCollator, NewsDataset, file_sha256, load_splits


FORMAT = "grant_d3_semantic_v1"
DEFAULT_CLIP = "/home/xuxiaobao/data/chinese_clip_model"
DEFAULT_WEIBO = "/mnt/data/xuxiaobao/weibo"
DEFAULT_MR2 = "/home/xuxiaobao/data/MR2数据集"
VARIANT_NAMES = ("main", "no_ot", "no_context", "no_compare", "mean_pool",
                 "no_local", "plain_local", "d3_stats")
DATA_FIELDS = ("dataset", "weibo_root", "mr2_root", "mr2_language", "image_root",
               "drop_missing_images",
               "missing_image_policy", "placeholder_image")


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def source_hashes():
    root = Path(__file__).resolve().parent
    names = ("train.py", "data.py", "model.py", "local_evidence.py", "d3_reference.py")
    return {name: file_sha256(root / name) for name in names if (root / name).is_file()}


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_seed(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def metrics_from_predictions(labels, predictions):
    if not labels or len(labels) != len(predictions):
        raise ValueError("Metrics require equally sized nonempty label/prediction arrays")
    result = {"acc": sum(y == p for y, p in zip(labels, predictions)) / len(labels),
              "n": len(labels)}
    for value, name in ((0, "real"), (1, "fake")):
        tp = sum(y == value and p == value for y, p in zip(labels, predictions))
        fp = sum(y != value and p == value for y, p in zip(labels, predictions))
        fn = sum(y == value and p != value for y, p in zip(labels, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result[name + "_precision"] = precision
        result[name + "_recall"] = recall
        result[name + "_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[name + "_support"] = tp + fn
    result["macro_f1"] = (result["real_f1"] + result["fake_f1"]) / 2
    return result


def resolve_data_args(args, saved=None):
    saved = saved or {}
    defaults = {"dataset": "weibo", "weibo_root": DEFAULT_WEIBO,
                "mr2_root": DEFAULT_MR2, "mr2_language": "all", "image_root": None,
                "drop_missing_images": False, "missing_image_policy": "error",
                "placeholder_image": "/mnt/data/xuxiaobao/weibo/image_place.jpg"}
    for name in DATA_FIELDS:
        current = getattr(args, name, None)
        if current is None:
            setattr(args, name, saved.get(name, defaults[name]))
    if args.drop_missing_images:
        if args.missing_image_policy == "placeholder":
            raise ValueError("drop_missing_images conflicts with placeholder policy")
        args.missing_image_policy = "drop"
    elif args.missing_image_policy == "drop":
        args.drop_missing_images = True
    # Accepted only for compatibility with previous command lines; no splitting
    # is performed, and recorded arguments reflect that this value is unused.
    args.split_seed = None
    for name in ("weibo_root", "mr2_root", "image_root", "placeholder_image"):
        value = getattr(args, name)
        if value:
            setattr(args, name, str(Path(value).expanduser().resolve()))


def make_model_config(args):
    from model import ModelConfig
    return ModelConfig(clip_path=args.clip_path, variant=args.variant,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        ot_reg=args.ot_reg, ot_max_iter=args.ot_max_iter, ot_tol=args.ot_tol,
        local_dim=args.local_dim, local_out=args.local_out,
        window_size=args.window_size, prior_mix=args.prior_mix,
        match_tau=args.match_tau, dropout=args.dropout,
        image_projection=args.image_projection, ot_checkpoint=not args.no_ot_checkpoint,
        legacy_padding=args.legacy_padding)


def make_loader(samples, processor, args, training=False):
    import torch
    if training and (args.batch_size < 2 or len(samples) < 2):
        raise ValueError("Training requires batch_size >= 2 and at least two samples (classifier BatchNorm)")
    generator = torch.Generator().manual_seed(args.seed)
    # Preserve all partial batches of size >= 2. Only a singleton remainder is
    # dropped, because the recovered classifier contains training BatchNorm.
    drop_singleton = training and len(samples) >= args.batch_size and len(samples) % args.batch_size == 1
    return torch.utils.data.DataLoader(NewsDataset(samples),
        batch_size=args.batch_size, shuffle=training, num_workers=args.num_workers,
        collate_fn=NewsCollator(processor, args.max_length),
        pin_memory=str(args.device).startswith("cuda"),
        worker_init_fn=worker_seed, generator=generator, drop_last=drop_singleton)


def move_batch(batch, device):
    return ({key: value.to(device, non_blocking=True)
             for key, value in batch["text_inputs"].items()},
            {key: value.to(device, non_blocking=True)
             for key, value in batch["image_inputs"].items()},
            batch["labels"].to(device, non_blocking=True))


def forward_loss(model, batch, device, label_smoothing, lambda_cl):
    import torch
    import torch.nn.functional as F
    text_inputs, image_inputs, labels = move_batch(batch, device)
    output = model(text_inputs, image_inputs)
    logits = output["logits"]
    if logits.ndim != 2 or logits.shape != (labels.numel(), 2):
        raise RuntimeError("Expected logits [batch,2], got {}".format(tuple(logits.shape)))
    classification_loss = F.cross_entropy(logits.float(), labels,
                                         label_smoothing=label_smoothing)
    alignment_loss = logits.new_zeros(())
    if lambda_cl:
        # Preserve the uploaded D3 loss and its learnable temperature exactly.
        # Model outputs Et/Ev are already normalized by the D3 global path.
        text = output["global_text"].float()
        image = output["global_image"].float()
        temperature = output["temperature"]
        similarities = text @ image.t() / temperature.float()
        target = torch.arange(labels.numel(), device=labels.device)
        alignment_loss = F.cross_entropy(similarities, target)
    loss = classification_loss + lambda_cl * alignment_loss
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Non-finite loss; aborting rather than logging invalid results")
    return loss, classification_loss, alignment_loss, logits, labels


def evaluate(model, loader, device, label_smoothing=0.1):
    import torch
    import torch.nn.functional as F
    model.eval()
    total_loss, total_n, labels_all, preds_all, rows = 0.0, 0, [], [], []
    with torch.no_grad():
        for batch in loader:
            text_inputs, image_inputs, labels = move_batch(batch, device)
            output = model(text_inputs, image_inputs)
            logits = output["logits"].float()
            if logits.shape != (labels.numel(), 2) or not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Invalid evaluation logits")
            loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
            probabilities = torch.softmax(logits, dim=-1)[:, 1]
            predictions = logits.argmax(dim=-1)
            total_loss += float(loss) * labels.numel()
            total_n += labels.numel()
            y_list, pred_list = labels.cpu().tolist(), predictions.cpu().tolist()
            prob_list = probabilities.cpu().tolist()
            labels_all.extend(y_list)
            preds_all.extend(pred_list)
            for sample_id, y, prediction, probability in zip(
                    batch["sample_ids"], y_list, pred_list, prob_list):
                rows.append({"sample_id": sample_id, "label": y,
                             "prediction": prediction, "fake_probability": probability})
    metrics = metrics_from_predictions(labels_all, preds_all)
    metrics["loss"] = total_loss / total_n
    return metrics, rows


def write_predictions(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sample_id", "label", "prediction", "fake_probability"))
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_write(path, payload):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_test_report(directory, checkpoint_path, payload, config, manifest,
                      metrics, predictions, automatic=False):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Evaluation output already exists: {}. Choose a fresh --save-dir."
                              .format(directory))
    directory.mkdir(parents=True, exist_ok=True)
    write_predictions(directory / "test_predictions.csv", predictions)
    selection_uses_test = bool(payload.get("selection_uses_test",
                                           manifest.get("selection_uses_test", False)))
    report = {"format": FORMAT, "variant": config.variant, "seed": payload["seed"],
              "checkpoint": str(checkpoint_path), "checkpoint_sha256": file_sha256(checkpoint_path),
              "selected_epoch": payload["epoch"], "selected_val_metrics": payload["val_metrics"],
              "selection_metric": payload.get("selection_metric", "fake_f1"),
              "data_protocol": manifest.get("data_protocol"),
              "selection_uses_test": selection_uses_test,
              "test_metrics": metrics, "split_id": manifest["split_id"],
              "test_sample_hash": manifest["sample_hashes"]["test"],
              "source_hashes_at_training": payload.get("source_hashes"),
              "source_hashes_at_evaluation": source_hashes(), "created_at": timestamp(),
              "test_evaluated": True,
              "checkpoint_selection_used_test": selection_uses_test,
              "automatic_after_training": automatic}
    json_write(directory / "test_metrics.json", report)
    json_write(directory / "evaluation_manifest.json", manifest)
    return report


def pick_device(args):
    import torch
    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.amp and not args.device.startswith("cuda"):
        raise ValueError("--amp is supported only for CUDA in this runner")
    return torch.device(args.device)


def output_directory(args, mode):
    if args.save_dir:
        return Path(args.save_dir).expanduser().resolve()
    language = "_" + args.mr2_language if args.dataset == "mr2" else ""
    suffix = "_smoke" if mode == "smoke" else ""
    return Path("runs_d3_semantic") / (args.dataset + language) / (
        "{}_seed{}{}".format(args.variant, args.seed, suffix))


def run_training(args):
    import torch
    import transformers
    from model import GRANTSemanticModel
    resolve_data_args(args)
    seed_everything(args.seed)
    device = pick_device(args)
    directory = output_directory(args, args.mode)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Output directory is not empty: {}. Choose a fresh --save-dir."
                              .format(directory))
    directory.mkdir(parents=True, exist_ok=True)
    splits, manifest = load_splits(args, include_test=False)
    selection_uses_test = bool(manifest.get("selection_uses_test", False))
    selection_name = "test" if selection_uses_test else "validation"
    test_evaluated = False
    model_config = make_model_config(args)
    processor = transformers.ChineseCLIPProcessor.from_pretrained(
        args.clip_path, local_files_only=True)
    model = GRANTSemanticModel(model_config).to(device)
    parameters = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    lora = [param for name, param in parameters if "lora" in name.lower()]
    other = [param for name, param in parameters if "lora" not in name.lower()]
    groups = []
    if other:
        groups.append({"params": other, "lr": args.lr})
    if lora:
        groups.append({"params": lora, "lr": 2 * args.lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    train_loader = make_loader(splits["train"], processor, args, training=True)
    val_loader = make_loader(splits["val"], processor, args)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    def lr_multiplier(step):
        if warmup_steps and step < warmup_steps:
            return float(step) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    run_config = {
        "format": FORMAT, "created_at": timestamp(), "arguments": vars(args),
        "model_config": dataclasses.asdict(model_config),
        "data_args": {name: getattr(args, name) for name in DATA_FIELDS},
        "max_length": args.max_length, "label_smoothing": args.label_smoothing,
        "source_hashes": source_hashes(), "split_id": manifest["split_id"],
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "parameters": {"total": sum(p.numel() for p in model.parameters()),
                       "trainable": sum(p.numel() for _, p in parameters),
                       "lora": sum(p.numel() for p in lora)},
        "training_loader": {"batch_size": args.batch_size,
                            "drop_last": train_loader.drop_last,
                            "drop_policy": "only a final singleton batch is dropped for BatchNorm",
                            "dropped_count_per_epoch": len(splits["train"]) % args.batch_size
                                if train_loader.drop_last else 0,
                            "validation_and_test_drop_last": False},
        "selection_metric": args.select_metric,
        "selection": "maximum {} {}; first epoch wins exact ties".format(selection_name, args.select_metric),
        "data_protocol": manifest.get("data_protocol"),
        "selection_uses_test": selection_uses_test,
        "checkpoint_selection_used_test": selection_uses_test,
        "test_evaluated": False,
        "data_protocol_note": "Weibo uses complete train CSVs and test CSVs for epochwise checkpoint selection, "
                              "as requested in the original D3 protocol. MR2 uses its supplied validation split.",
        "loss": "D3 CE(label_smoothing={}) + {} * paired alignment with learnable temperature".format(
            args.label_smoothing, args.lambda_cl),
        "gradient_clipping": args.grad_clip if args.grad_clip > 0 else "disabled (D3 default)",
        "initial_temperature": float(model.temperature.detach().cpu()),
    }
    json_write(directory / "run_config.json", run_config)
    json_write(directory / "split_manifest.json", manifest)
    print("{} | variant={} | seed={} | split={} | device={}".format(
        args.mode, args.variant, args.seed, manifest["split_id"][:12], device), flush=True)
    print("Samples: {} | Trainable parameters: {:,}".format(
        manifest["counts"], run_config["parameters"]["trainable"]), flush=True)
    if train_loader.drop_last:
        print("Training drops one shuffled singleton sample per epoch for BatchNorm; "
              "validation/test retain every sample.", flush=True)
    if args.lambda_cl:
        print("D3 paired alignment is ON with learnable temperature; keep lambda_cl fixed across controls.", flush=True)
    if args.dataset == "weibo":
        print("Weibo D3 protocol: all train CSV samples train the model; test CSVs select "
              "the best checkpoint each epoch. selection_uses_test=True", flush=True)
    best_score, best_epoch, patience, history, best_metrics = -math.inf, 0, 0, [], None
    start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum, ce_sum, cl_sum, n = 0.0, 0.0, 0.0, 0
            labels_all, preds_all = [], []
            for step, batch in enumerate(train_loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=args.amp):
                    loss, ce, cl, logits, labels = forward_loss(model, batch, device,
                        args.label_smoothing, args.lambda_cl)
                if step == 1:
                    diagnostics = getattr(model, "last_ot_diagnostics", None)
                    if diagnostics:
                        print("First-batch OT diagnostics: " + json.dumps(
                            diagnostics, ensure_ascii=False, sort_keys=True), flush=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    norm = torch.nn.utils.clip_grad_norm_(
                        [p for _, p in parameters], args.grad_clip, error_if_nonfinite=True)
                else:
                    grad_norms = [p.grad.detach().float().norm(2) for _, p in parameters if p.grad is not None]
                    norm = torch.stack(grad_norms).norm(2) if grad_norms else loss.new_zeros(())
                    if not bool(torch.isfinite(norm)):
                        raise FloatingPointError("Non-finite gradient norm; D3 gradient clipping remains disabled")
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                batch_n = labels.numel()
                n += batch_n
                loss_sum += float(loss.detach()) * batch_n
                ce_sum += float(ce.detach()) * batch_n
                cl_sum += float(cl.detach()) * batch_n
                labels_all.extend(labels.detach().cpu().tolist())
                preds_all.extend(logits.detach().argmax(-1).cpu().tolist())
                if step == 1 or step % args.log_every == 0:
                    print("Epoch {}/{} step {}/{} loss={:.5f} grad_norm={:.4f}".format(
                        epoch, args.epochs, step, len(train_loader), float(loss.detach()), float(norm)), flush=True)
                if args.mode == "smoke" and step >= args.smoke_steps:
                    report = {"status": "passed", "kind": "real-data forward/backward smoke only",
                              "steps": step, "examples": n, "loss": loss_sum / n,
                              "trainable_parameters_with_grad": sum(p.grad is not None for _, p in parameters),
                              "peak_cuda_mb": torch.cuda.max_memory_allocated(device) / 1024 ** 2
                                  if device.type == "cuda" else None,
                              "wall_seconds": time.time() - start,
                              "test_evaluated": False, "checkpoint_written": False,
                              "data_protocol": manifest.get("data_protocol"),
                              "selection_uses_test": selection_uses_test,
                              "checkpoint_selection_used_test": False}
                    report["last_ot_diagnostics"] = getattr(model, "last_ot_diagnostics", None)
                    report["temperature"] = float(model.temperature.detach().cpu())
                    report["alignment_loss"] = cl_sum / n
                    json_write(directory / "smoke_report.json", report)
                    print(json.dumps(report, ensure_ascii=False), flush=True)
                    return
            if args.mode == "smoke":
                raise ValueError("smoke_steps exceeds the number of batches in the training set")
            train_metrics = metrics_from_predictions(labels_all, preds_all)
            train_metrics.update(loss=loss_sum / n, classification_loss=ce_sum / n,
                                 alignment_loss=cl_sum / n)
            val_metrics, val_predictions = evaluate(model, val_loader, device, args.label_smoothing)
            if selection_uses_test:
                test_evaluated = True
                if not run_config["test_evaluated"]:
                    run_config["test_evaluated"] = True
                    json_write(directory / "run_config.json", run_config)
            epoch_row = {"epoch": epoch, "wall_seconds": time.time() - start,
                         "temperature": float(model.temperature.detach().cpu()),
                         **{"train_" + key: value for key, value in train_metrics.items()},
                         **{"val_" + key: value for key, value in val_metrics.items()}}
            history.append(epoch_row)
            with (directory / "history.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(epoch_row))
                writer.writeheader()
                writer.writerows(history)
            print("{} epoch={} acc={:.4f} macro_f1={:.4f} fake_f1={:.4f} loss={:.5f}".format(
                "TEST-SELECTION" if selection_uses_test else "VALID", epoch,
                val_metrics["acc"], val_metrics["macro_f1"],
                val_metrics["fake_f1"], val_metrics["loss"]), flush=True)
            if val_metrics[args.select_metric] > best_score:
                best_score, best_epoch, patience = val_metrics[args.select_metric], epoch, 0
                best_metrics = dict(val_metrics)
                payload = {"format": FORMAT, "state_dict": model.state_dict(),
                           "model_config": dataclasses.asdict(model_config),
                           "data_args": run_config["data_args"], "max_length": args.max_length,
                           "label_smoothing": args.label_smoothing,
                           "source_hashes": run_config["source_hashes"],
                           "split_id": manifest["split_id"], "epoch": epoch,
                           "seed": args.seed, "val_metrics": val_metrics,
                           "selection_metric": args.select_metric,
                           "data_protocol": manifest.get("data_protocol"),
                           "selection_uses_test": selection_uses_test,
                           "checkpoint_selection_used_test": selection_uses_test,
                           "temperature": float(model.temperature.detach().cpu()),
                           "test_evaluated": test_evaluated}
                checkpoint_write(directory / "best_model.pt", payload)
                write_predictions(directory / "best_val_predictions.csv", val_predictions)
                json_write(directory / "best_val_metrics.json", {"epoch": epoch, **val_metrics})
            else:
                patience += 1
            if args.patience > 0 and patience >= args.patience:
                print("Early stop: {} {} did not improve for {} epochs".format(
                    selection_name, args.select_metric, patience), flush=True)
                break
        final_temperature = float(model.temperature.detach().cpu())
        automatic_report = None
        if args.dataset == "weibo":
            checkpoint_path = (directory / "best_model.pt").resolve()
            best_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_payload["state_dict"], strict=True)
            test_metrics, test_predictions = evaluate(model, val_loader, device, args.label_smoothing)
            automatic_report = write_test_report(directory / "final_test", checkpoint_path,
                best_payload, model_config, manifest, test_metrics, test_predictions, automatic=True)
            test_evaluated = True
            print("FINAL TEST (best checkpoint, same test selection set): " +
                  json.dumps(test_metrics, ensure_ascii=False, sort_keys=True), flush=True)
        json_write(directory / "summary.json", {"format": FORMAT, "status": "complete",
            "variant": args.variant, "seed": args.seed, "split_id": manifest["split_id"],
            "epochs_run": epoch, "best_epoch": best_epoch, "selection_metric": args.select_metric,
            "best_val_score": best_score, "best_val_macro_f1": best_metrics["macro_f1"],
            "best_val_fake_f1": best_metrics["fake_f1"],
            "best_val_metrics": best_metrics,
            "initial_temperature": run_config["initial_temperature"],
            "final_temperature": final_temperature,
            "data_protocol": manifest.get("data_protocol"),
            "selection_uses_test": selection_uses_test,
            "checkpoint_selection_used_test": selection_uses_test,
            "wall_seconds": time.time() - start, "test_evaluated": test_evaluated,
            "automatic_test_evaluation": automatic_report is not None,
            "final_test_metrics": automatic_report["test_metrics"] if automatic_report else None,
            "final_test_report": str((directory / "final_test" / "test_metrics.json").resolve())
                if automatic_report else None,
            "checkpoint": str((directory / "best_model.pt").resolve()),
            "peak_cuda_mb": torch.cuda.max_memory_allocated(device) / 1024 ** 2
                if device.type == "cuda" else None})
        if automatic_report:
            print("Training complete. Weibo best-checkpoint test report: {}".format(
                directory / "final_test" / "test_metrics.json"), flush=True)
        else:
            print("Training complete. Test not evaluated. Checkpoint: {}".format(directory / "best_model.pt"), flush=True)
    except BaseException as exc:
        json_write(directory / "failure.json", {"status": "failed", "type": type(exc).__name__,
            "message": str(exc), "wall_seconds": time.time() - start,
            "data_protocol": manifest.get("data_protocol"),
            "selection_uses_test": selection_uses_test,
            "checkpoint_selection_used_test": selection_uses_test,
            "test_evaluated": test_evaluated})
        raise


def run_evaluation(args):
    import torch
    import transformers
    from model import GRANTSemanticModel, ModelConfig
    if not args.checkpoint:
        raise ValueError("--checkpoint is required with --mode evaluate")
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("Only checkpoints produced by this experiment package can be evaluated")
    resolve_data_args(args, payload["data_args"])
    args.seed = payload["seed"]
    args.max_length = payload.get("max_length", 77)
    seed_everything(args.seed)
    device = pick_device(args)
    splits, manifest = load_splits(args, include_test=True)
    if manifest["split_id"] != payload["split_id"]:
        raise ValueError("Training/selection data identity differs from the checkpoint. "
                         "Restore the original files, paths and split settings before evaluating.")
    config_dict = dict(payload["model_config"])
    if args.clip_path != DEFAULT_CLIP:
        config_dict["clip_path"] = args.clip_path
    config = ModelConfig(**config_dict)
    processor = transformers.ChineseCLIPProcessor.from_pretrained(config.clip_path, local_files_only=True)
    model = GRANTSemanticModel(config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    loader = make_loader(splits["test"], processor, args)
    directory = Path(args.save_dir).expanduser().resolve() if args.save_dir else checkpoint_path.parent / "final_test"
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Evaluation output already exists: {}. Choose a fresh --save-dir."
                              .format(directory))
    metrics, predictions = evaluate(model, loader, device, payload.get("label_smoothing", 0.1))
    report = write_test_report(directory, checkpoint_path, payload, config, manifest,
                               metrics, predictions)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def add_argument(parser, name, **kwargs):
    flags = ["--" + name.replace("_", "-")]
    if "_" in name:
        flags.append("--" + name)
    parser.add_argument(*flags, dest=name, **kwargs)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_argument(parser, "mode", choices=("train", "evaluate", "smoke"), default="train")
    add_argument(parser, "variant", choices=VARIANT_NAMES, default="main")
    add_argument(parser, "dataset", choices=("weibo", "mr2"), default=None,
                 help="Default: weibo during training; saved dataset during evaluation")
    add_argument(parser, "weibo_root", default=None, help="Default: " + DEFAULT_WEIBO)
    add_argument(parser, "mr2_root", default=None, help="Default: " + DEFAULT_MR2)
    add_argument(parser, "mr2_language", choices=("all", "zh", "en"), default=None)
    add_argument(parser, "image_root", default=None, help="Root for relative image paths only")
    add_argument(parser, "split_seed", type=int, default=None, help=argparse.SUPPRESS)
    add_argument(parser, "drop_missing_images", action="store_true", default=None)
    add_argument(parser, "missing_image_policy", choices=("error", "drop", "placeholder"), default=None,
                 help="Default error. placeholder explicitly reproduces old missing-image handling; actions are logged")
    add_argument(parser, "placeholder_image", default=None,
                 help="Default: /mnt/data/xuxiaobao/weibo/image_place.jpg")
    add_argument(parser, "clip_path", default=DEFAULT_CLIP)
    add_argument(parser, "save_dir", default=None)
    add_argument(parser, "checkpoint", default=None)
    add_argument(parser, "device", default=None)
    add_argument(parser, "batch_size", type=int, default=32)
    add_argument(parser, "epochs", type=int, default=25)
    add_argument(parser, "patience", type=int, default=12)
    add_argument(parser, "select_metric", choices=("fake_f1", "macro_f1"), default="fake_f1",
                 help="D3 default: fake_f1; keep the same selection rule across all variants")
    add_argument(parser, "lr", type=float, default=1e-5)
    add_argument(parser, "weight_decay", type=float, default=0.01)
    add_argument(parser, "warmup_ratio", type=float, default=0.1)
    add_argument(parser, "label_smoothing", type=float, default=0.1)
    add_argument(parser, "lambda_cl", type=float, default=0.1,
                 help="Uploaded D3 default 0.1 with learnable temperature; hold fixed in architectural ablations")
    add_argument(parser, "grad_clip", type=float, default=0.0,
                 help="0 disables clipping as in D3; positive values explicitly enable max-norm clipping")
    add_argument(parser, "seed", type=int, default=123)
    add_argument(parser, "num_workers", type=int, default=0)
    add_argument(parser, "max_length", type=int, default=77)
    add_argument(parser, "amp", action="store_true", help="Optional CUDA mixed precision; default full precision")
    add_argument(parser, "log_every", type=int, default=20)
    add_argument(parser, "smoke_steps", type=int, default=1)
    add_argument(parser, "lora_rank", type=int, default=8)
    add_argument(parser, "lora_alpha", type=float, default=16.0)
    add_argument(parser, "ot_reg", type=float, default=0.1,
                 help="Uploaded D3 CLI default is 0.1; if original runs explicitly used 0.002, pass it to every variant")
    add_argument(parser, "ot_max_iter", type=int, default=500)
    add_argument(parser, "ot_tol", type=float, default=1e-3)
    add_argument(parser, "local_dim", type=int, default=64)
    add_argument(parser, "local_out", type=int, default=32)
    add_argument(parser, "window_size", type=int, default=3)
    add_argument(parser, "prior_mix", type=float, default=0.1)
    add_argument(parser, "match_tau", type=float, default=0.07)
    add_argument(parser, "dropout", type=float, default=0.1)
    add_argument(parser, "image_projection", choices=("legacy",), default="legacy",
                 help="Preserve the uploaded D3 image projection in every variant")
    add_argument(parser, "no_ot_checkpoint", action="store_true")
    add_argument(parser, "legacy_padding", action="store_true",
                 help="Only for D3 equivalence checks; normal experiments use the common corrected PAD mask")
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.batch_size < 1 or args.epochs < 1 or args.smoke_steps < 1 or args.log_every < 1:
        raise ValueError("batch_size, epochs, smoke_steps and log_every must be positive")
    if args.mode in ("train", "smoke") and args.batch_size < 2:
        raise ValueError("train/smoke batch_size must be >= 2 because the classifier uses BatchNorm")
    if args.lr <= 0 or args.grad_clip < 0 or not 0 <= args.warmup_ratio < 1:
        raise ValueError("Invalid optimizer hyperparameters")
    if not 0 <= args.label_smoothing < 1 or args.lambda_cl < 0:
        raise ValueError("Invalid loss weights")
    if args.mode == "evaluate":
        run_evaluation(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
