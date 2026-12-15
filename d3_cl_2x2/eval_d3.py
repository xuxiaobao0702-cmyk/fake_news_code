"""Evaluate a trusted best_model.pth saved by the original D3 script.

    python eval_d3.py /path/to/best_model.pth --seed 123

No training or checkpoint selection. A matching state_dict alone cannot
prove the original training protocol or distinguish parameter-free pooling.
"""
import argparse
from collections.abc import Mapping
import inspect
import json
from pathlib import Path
import warnings

import torch

import train
from run import lock_run


def load_original(model, path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    else:
        warnings.warn("当前 PyTorch 不支持 weights_only，请仅使用自己保存的可信 D3 权重。")
    weights = torch.load(path, **kwargs)
    if not isinstance(weights, Mapping) or not weights or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in weights.items()
    ):
        raise ValueError("需要原 D3 保存的纯 state_dict，请检查 best_model.pth 的来源。")
    model.load_state_dict(weights, strict=True)


def evaluate(options, out):
    args = train.parse_args([
        "--variant", "d3", "--fusion_mode", "tot", "--dataset", "weibo",
        "--batch_size", "32", "--seed", str(options.seed), "--ot_reg", "0.002",
        "--disc_tau", "0.07", "--save_dir", str(out),
    ])
    train.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = train.ChineseCLIPProcessor.from_pretrained(
        train.CHINESE_CLIP_PATH, local_files_only=True
    )
    model = train.StableCLIPModel(num_classes=2, fusion_mode=args.fusion_mode,
                                  lora_rank=args.lora_rank)
    train.configure_variant(model, "d3")
    load_original(model, options.checkpoint)
    model.ot_reg = args.ot_reg
    model.disc_tau = model.discrepancy_ran.tau = args.disc_tau
    model.to(device)
    frame = train.pd.concat([
        train.pd.read_csv("/mnt/data/xuxiaobao/weibo/test_rumor_data.csv"),
        train.pd.read_csv("/mnt/data/xuxiaobao/weibo/test_nonrumor_data.csv"),
    ])
    dataset = train.RumorDataset(frame, processor)
    loader = train.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                              collate_fn=train.get_collate_fn(processor, augment=False),
                              num_workers=0)
    # Use the training program's exact sample fingerprint and prediction schema.
    # A raw state_dict carries no original selection score or training settings.
    record = train.make_record(args, dataset, options.epoch, None)
    record.update(source="historical_checkpoint", training_protocol_verified=False,
                  protocol_scope="reference_and_evaluation_only",
                  checkpoint_name=options.checkpoint.name)
    scores = train.validate(model, loader, device, record=record)
    record["reevaluated_fake_f1"] = float(scores["fake_f1"])
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description="仅复评自己保存的原始 D3 最佳权重")
    parser.add_argument("checkpoint", type=Path, help="原 D3 纯 state_dict 文件")
    parser.add_argument("--seed", type=int, default=123, help="按历史记录填写种子，默认 123")
    parser.add_argument("--epoch", type=int, help="已知最佳轮次时填写，未知留空")
    options = parser.parse_args(argv)
    if not options.checkpoint.is_file():
        parser.error(f"未找到权重文件 {options.checkpoint}")
    if not 0 <= options.seed < 2**32:
        parser.error("seed 须在 0 到 4294967295 之间")
    if options.epoch is not None and options.epoch < 1:
        parser.error("epoch 从 1 开始，未知时省略")
    out = Path(__file__).resolve().parent / "runs" / f"d3_seed{options.seed}"
    target = out / "final.json"
    out.parent.mkdir(exist_ok=True)
    with (out.parent / f".{out.name}.lock").open("a+b") as handle:
        lock_run(handle)
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"已有实验文件，未覆盖 {out}")
        print("仅复评原 D3 权重。无法从权重验证历史训练设置及选模流程，请核对原日志。")
        record = evaluate(options, out)
        payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
        out.mkdir(exist_ok=True)
        tmp = out / "final.json.tmp"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(target)
    print(f"历史 D3 复评结果已保存到 {target}")


if __name__ == "__main__":
    main()
