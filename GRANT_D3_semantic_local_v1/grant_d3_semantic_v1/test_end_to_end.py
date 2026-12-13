"""Synthetic D3-based end-to-end check using a real, tiny Hugging Face model.

Creates random Chinese-CLIP weights, a short tokenizer vocabulary, images and
Weibo-format CSVs in TemporaryDirectory. It trains on all 20 train examples and
uses the same six test examples for epochwise selection and the final report,
following the requested original D3 protocol. It then repeats evaluation.

This checks execution and protocol implementation, NOT real-data accuracy or scientific
effectiveness. No pretrained download, real news dataset, or GPU is required.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_random_model(folder):
    import torch
    from transformers import (BertTokenizer, ChineseCLIPConfig,
        ChineseCLIPImageProcessor, ChineseCLIPModel, ChineseCLIPProcessor,
        ChineseCLIPTextConfig, ChineseCLIPVisionConfig)
    folder.mkdir(parents=True)
    torch.manual_seed(20261213)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(
        "这是一张图片新闻红色蓝车在水中路上人员救助测试样本0123456789")
    vocab = list(dict.fromkeys(vocab))
    (folder / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(folder / "vocab.txt"), do_lower_case=True)
    image_processor = ChineseCLIPImageProcessor(size={"height": 224, "width": 224},
        crop_size={"height": 224, "width": 224})
    processor = ChineseCLIPProcessor(image_processor=image_processor, tokenizer=tokenizer)
    processor.save_pretrained(str(folder))
    text = ChineseCLIPTextConfig(vocab_size=len(vocab), hidden_size=32,
        num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
        max_position_embeddings=128, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0)
    vision = ChineseCLIPVisionConfig(hidden_size=32, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=64, image_size=224, patch_size=32)
    config = ChineseCLIPConfig(text_config=text.to_dict(), vision_config=vision.to_dict(),
                              projection_dim=512)
    model = ChineseCLIPModel(config)
    model.save_pretrained(str(folder))
    return {"text_hidden": 32, "vision_hidden": 32, "text_layers": 1,
            "vision_layers": 1, "projection_dim": 512, "image_size": 224,
            "patch_size": 32, "weights": "random; not pretrained"}


def create_csvs(root, split, samples_per_class):
    from PIL import Image, ImageDraw
    for label, name in ((0, "nonrumor"), (1, "rumor")):
        rows = []
        for index in range(samples_per_class):
            image_path = root / ("{}_{}_{}.png".format(split, label, index))
            image = Image.new("RGB", (224, 224),
                              (30 + index * 7, 60 + label * 70, 90 + index * 3))
            draw = ImageDraw.Draw(image)
            draw.rectangle((10 + index, 20, 80 + index, 110),
                           fill=(160 + label * 40, 40 + index * 5, 30))
            image.save(image_path)
            rows.append({"clean_text": "这是一张测试新闻图片，红色车在路上，样本{}".format(index),
                         "img_path": image_path.name, "label": label})
        csv_path = root / ("{}_{}_data.csv".format(split, name))
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("clean_text", "img_path", "label"))
            writer.writeheader()
            writer.writerows(rows)


def execute(command, environment):
    result = subprocess.run(command, env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=240)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError("Subprocess failed with exit {}: {}".format(result.returncode, command))
    return result.stdout


def run(report_path):
    import torch
    import transformers
    package = Path(__file__).resolve().parent
    start = time.time()
    environment = dict(os.environ)
    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    checks = []
    with tempfile.TemporaryDirectory(prefix="grant_d3_synthetic_e2e_") as temporary:
        root = Path(temporary)
        model_path = root / "tiny_chinese_clip"
        fixture = root / "weibo"
        fixture.mkdir()
        model_info = create_random_model(model_path)
        create_csvs(fixture, "train", 10)
        create_csvs(fixture, "test", 3)
        assert len(list(fixture.glob("train_*_data.csv"))) == 2
        assert len(list(fixture.glob("test_*_data.csv"))) == 2
        train_dir, eval_dir = root / "train_output", root / "evaluation_output"
        training_command = [sys.executable, str(package / "train.py"), "--mode", "train",
            "--variant", "main", "--dataset", "weibo", "--weibo-root", str(fixture),
            "--clip-path", str(model_path), "--save-dir", str(train_dir),
            "--epochs", "2", "--batch-size", "2", "--device", "cpu",
            "--num-workers", "0", "--seed", "123",
            "--ot-reg", "0.1", "--ot-tol", "0.001", "--ot-max-iter", "500",
            "--log-every", "1"]
        print("Running two-epoch synthetic training with the original Weibo train/test protocol...", flush=True)
        training_output = execute(training_command, environment)
        config = read_json(train_dir / "run_config.json")
        manifest = read_json(train_dir / "split_manifest.json")
        summary = read_json(train_dir / "summary.json")
        with (train_dir / "history.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        checkpoint = train_dir / "best_model.pt"
        assert checkpoint.is_file()
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        auto_dir = train_dir / "final_test"
        auto_report = read_json(auto_dir / "test_metrics.json")
        auto_manifest = read_json(auto_dir / "evaluation_manifest.json")
        with (auto_dir / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
            auto_predictions = list(csv.DictReader(stream))
        assert summary["status"] == "complete" and summary["epochs_run"] == 2
        for metadata in (config, summary, checkpoint_data, auto_report):
            assert metadata["test_evaluated"] is True
            assert metadata["selection_uses_test"] is True
            assert metadata["checkpoint_selection_used_test"] is True
            assert metadata["data_protocol"] == "weibo_train_test_selection"
        assert manifest["test_loaded"] is True and manifest["selection_uses_test"] is True
        assert manifest["training_holdout_created"] is False
        assert manifest["data_protocol"] == "weibo_train_test_selection"
        assert manifest["split_seed"] is None and manifest["val_fraction"] is None
        assert len(manifest["train_sample_ids"]) == 20 and len(manifest["val_sample_ids"]) == 6
        assert manifest["val_sample_ids"] == manifest["test_sample_ids"]
        assert manifest["sample_hashes"]["val"] == manifest["sample_hashes"]["test"]
        assert manifest["counts"]["train"]["n"] == 20
        assert manifest["counts"]["val"]["n"] == manifest["counts"]["test"]["n"] == 6
        assert not (set(manifest["train_sample_ids"]) & set(manifest["val_sample_ids"]))
        assert "First-batch OT diagnostics:" in training_output
        assert "TEST-SELECTION epoch=1" in training_output and "TEST-SELECTION epoch=2" in training_output
        assert "FINAL TEST (best checkpoint, same test selection set)" in training_output
        assert config["arguments"]["split_seed"] is None
        assert not {"val_manifest", "val_fraction", "split_seed"} & set(config["data_args"])
        assert not {"val_manifest", "val_fraction"} & set(config["arguments"])
        assert config["format"] == summary["format"] == "grant_d3_semantic_v1"
        assert config["arguments"]["lambda_cl"] == 0.1
        assert config["arguments"]["grad_clip"] == 0.0
        assert config["arguments"]["label_smoothing"] == 0.1
        assert config["selection_metric"] == summary["selection_metric"] == "fake_f1"
        assert config["model_config"]["ot_reg"] == 0.1
        assert config["model_config"]["legacy_padding"] is False
        assert "d3_reference.py" in config["source_hashes"]
        assert len(history) == 2
        for row in history:
            alignment_loss = float(row["train_alignment_loss"])
            classification_loss = float(row["train_classification_loss"])
            total_loss = float(row["train_loss"])
            assert math.isfinite(alignment_loss) and alignment_loss > 0
            assert math.isclose(total_loss, classification_loss + 0.1 * alignment_loss,
                                rel_tol=1e-5, abs_tol=1e-6)
            assert int(row["train_n"]) == 20 and int(row["val_n"]) == 6
        alignment_loss = sum(float(row["train_alignment_loss"]) for row in history) / len(history)
        best_row = max(history, key=lambda row: float(row["val_fake_f1"]))
        expected_best_epoch = int(best_row["epoch"])
        assert summary["best_epoch"] == checkpoint_data["epoch"] == auto_report["selected_epoch"] == expected_best_epoch
        assert summary["best_val_score"] == float(best_row["val_fake_f1"])
        assert auto_report["selected_val_metrics"]["n"] == 6
        assert auto_report["test_metrics"] == auto_report["selected_val_metrics"]
        assert summary["automatic_test_evaluation"] is True
        assert summary["final_test_metrics"] == auto_report["test_metrics"]
        assert auto_report["automatic_after_training"] is True
        assert auto_manifest["split_id"] == manifest["split_id"]
        initial_temperature = float(config["initial_temperature"])
        final_temperature = float(summary["final_temperature"])
        assert math.isfinite(final_temperature)
        assert abs(final_temperature - initial_temperature) > 1e-9
        assert float(history[-1]["temperature"]) == final_temperature
        checks.extend(["real HF tiny Chinese-CLIP and local processor load",
                       "main variant forward/backward/optimizer for two epochs",
                       "all 20 original train examples are used for training; no training holdout is created",
                       "the same six test examples serve as the epochwise selection and final evaluation set",
                       "test sample IDs, hashes and counts are present and identical to the selection set",
                       "unused split_seed is null and removed holdout arguments are absent",
                       "first-batch Sinkhorn diagnostics printed",
                       "best checkpoint epoch matches the highest Fake-F1 over the six selection/test examples",
                       "configuration, checkpoint and summary explicitly record selection_uses_test=True",
                       "training reloads the best checkpoint and automatically writes final_test artifacts",
                       "uploaded-D3 defaults: OT epsilon 0.1, CE smoothing 0.1, CL weight 0.1, no gradient clipping",
                       "nonzero alignment loss contributes 0.1 times its value to total training loss",
                       "learnable temperature changes during optimization",
                       "normal experiment uses corrected PAD mask and records D3 source hash"])
        evaluation_command = [sys.executable, str(package / "train.py"), "--mode", "evaluate",
            "--checkpoint", str(checkpoint), "--device", "cpu", "--batch-size", "2",
            "--save-dir", str(eval_dir)]
        print("Repeating evaluation of the selected checkpoint into a separate output directory...", flush=True)
        execute(evaluation_command, environment)
        report = read_json(eval_dir / "test_metrics.json")
        eval_manifest = read_json(eval_dir / "evaluation_manifest.json")
        with (eval_dir / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        assert report["variant"] == "main" and report["selected_epoch"] == expected_best_epoch
        assert report["format"] == "grant_d3_semantic_v1" and report["selection_metric"] == "fake_f1"
        assert report["checkpoint_selection_used_test"] is True and report["test_evaluated"] is True
        assert report["selection_uses_test"] is True
        assert report["data_protocol"] == "weibo_train_test_selection"
        assert report["automatic_after_training"] is False
        assert report["split_id"] == manifest["split_id"] == eval_manifest["split_id"]
        assert report["test_metrics"]["n"] == len(predictions) == 6
        assert {int(row["label"]) for row in predictions} == {0, 1}
        assert all(0 <= float(row["fake_probability"]) <= 1 for row in predictions)
        assert len({row["sample_id"] for row in predictions}) == 6
        assert report["test_metrics"] == auto_report["test_metrics"]
        assert predictions == auto_predictions
        assert read_json(auto_dir / "test_metrics.json") == auto_report
        checks.extend(["strict checkpoint reload with saved ModelConfig",
                       "manual evaluation reproduces the training/selection data identity",
                       "test metrics and six finite per-sample predictions written",
                       "automatic final evaluation and manual reevaluation produce identical metrics and predictions",
                       "manual reevaluation into a new directory preserves the automatic final_test report"])
        result = {"status": "passed", "package": "grant_d3_semantic_v1",
                  "test_type": "D3-based synthetic end-to-end execution only",
                  "not_a_performance_result": True, "real_news_data_used": False,
                  "pretrained_weights_used": False, "gpu_used": False,
                  "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "wall_seconds": time.time() - start, "model": model_info,
                  "data_protocol": "weibo_train_test_selection",
                  "protocol_change": "Restored the requested original D3 protocol: complete train data and epochwise test selection.",
                  "selection_uses_test": True, "checkpoint_selection_used_test": True,
                  "training_holdout_created": False,
                  "train_examples": 20, "selection_examples": 6, "test_examples": 6,
                  "selection_and_test_same_examples": True,
                  "epochs": 2, "best_epoch": expected_best_epoch,
                  "batch_size": 2, "ot_reg": 0.1, "ot_tol": 0.001,
                  "lambda_cl": 0.1, "label_smoothing": 0.1, "grad_clip": 0.0,
                  "selection_metric": "fake_f1",
                  "train_alignment_loss": alignment_loss,
                  "initial_temperature": initial_temperature,
                  "final_temperature": final_temperature,
                  "temperature_change": final_temperature - initial_temperature,
                  "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                  "checks": checks,
                  "source_hashes": {name: source_sha256(package / name) for name in (
                      "model.py", "local_evidence.py", "d3_reference.py", "data.py",
                      "train.py", "run_experiments.py", "test_end_to_end.py")},
                  "temporary_artifacts_retained": False,
                  "reproduce": "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python test_end_to_end.py"}
    report_path = Path(report_path).resolve()
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = ["# D3-based synthetic end-to-end validation", "", "Status: **PASS**.", "",
        "Tested package: `grant_d3_semantic_v1`, based on the user's uploaded D3 source. "
        "This report is a fresh test of this package, not a reuse of prototype results.", "",
        "This checks code execution, checkpoint reload and the requested original D3 Weibo protocol. "
        "It does not measure real-news accuracy or establish the method's effectiveness.", "",
        "The test used random tiny Chinese-CLIP weights (one text and one vision layer, "
        "hidden size 32, projection size 512), a local tokenizer/processor, all 20 training "
        "examples and 6 test examples. The same 6 test examples select the best checkpoint "
        "each epoch and supply its final evaluation. No training holdout is created. "
        "Two epochs, batch size 2, CPU, OT epsilon 0.1 "
        "and tolerance 0.001. D3 defaults were retained: CE label smoothing 0.1, "
        "alignment weight 0.1, learned temperature, no gradient clipping, and selection "
        "by test Fake-F1. Both train and test CSVs exist from the start. "
        "Training automatically reloads the selected best checkpoint and writes `final_test`. "
        "Manual reevaluation produced identical metrics and per-sample predictions.", "",
        "Protocol metadata explicitly records `weibo_train_test_selection` and "
        "`selection_uses_test=True`; this replaces the earlier holdout behavior at the user's request.", "",
        "The alignment loss was nonzero and its weighted contribution was checked. "
        "The temperature changed from {:.9f} to {:.9f} during training.".format(
            initial_temperature, final_temperature), "",
        "Reproduce:", "", "```bash", result["reproduce"], "```", "",
        "Checks:", ""] + ["- " + check for check in checks] + ["",
        "Temporary images, model weights, data and checkpoints are deleted automatically. "
        "The JSON report records code hashes and package versions.", ""]
    report_path.with_suffix(".md").write_text("\n".join(markdown), encoding="utf-8")
    print("PASS: {} end-to-end checks. Synthetic metrics are not performance evidence. Report: {}".format(
          len(checks), report_path), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-path", default=str(Path(__file__).resolve().parent / "TEST_REPORT_E2E.json"))
    run(parser.parse_args().report_path)
