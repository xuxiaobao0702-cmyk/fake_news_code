"""Context experiments, reusing the exact Global_noCL backbone and epoch routines."""
import argparse
import os
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

import baseline
from baseline import (CHINESE_CLIP_PATH, ChineseCLIPProcessor, set_seed,
                      train_one_epoch, validate, save_log, get_collate_fn)
from fulltext_model import ContextModel
from fulltext_data import CACHE, DATA, GROUPS, RowContext, read_split, add_context, load_checked, features


def make_record(args, val_dataset, best_epoch, best_val_f1, train_dataset, cache_id, cache):
    import copy
    options = copy.copy(args)
    options.variant = "global_nocl"
    record = baseline.make_record(options, val_dataset, best_epoch, best_val_f1, train_dataset)
    n = len(train_dataset)
    record.update(experiment="d3_fulltext_v2", variant=args.variant, cache_id=cache_id,
                  has_image=cache["has_image"][n:].astype(int).tolist(),
                  tail_len=cache["tail_len"][n:].astype(int).tolist())
    return record


def main(args):
    if (args.variant not in GROUPS or args.dataset != "weibo" or args.lambda_cl != 0.0
            or args.fusion_mode != "tot" or args.augment):
        raise ValueError("本实验使用微博 Global_noCL，关闭数据增强。")
    if not CACHE.is_file():
        raise SystemExit("找不到特征缓存，先执行 python prepare.py。")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"随机种子: {args.seed}")

    processor = ChineseCLIPProcessor.from_pretrained(
        CHINESE_CLIP_PATH,
        local_files_only=True
    )
    num_classes = 2
    model = ContextModel(num_classes=num_classes, fusion_mode=args.fusion_mode, lora_rank=args.lora_rank).to(device)

    model.add_branch(args.variant)

    # LoRA参数数量统计
    lora_params = sum(p.numel() for n, p in model.named_parameters() if 'lora' in n and p.requires_grad)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA参数量: {lora_params/1024:.1f}K | 总可训练: {total_trainable/1024:.1f}K")

    train_dataset = read_split(DATA, "train", processor)
    val_dataset = read_split(DATA, "test", processor)
    cache_id, cache = load_checked(CACHE, train_dataset, val_dataset)
    extra = features(cache, args.variant)
    n = len(train_dataset)
    collate_fn = add_context(get_collate_fn(processor, augment=args.augment))
    train_loader = DataLoader(RowContext(train_dataset, extra[:n]), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(RowContext(val_dataset, extra[n:]), batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn, num_workers=0)

    # LoRA参数用稍大lr，其余用小lr
    if args.fusion_mode == 'tot':
        lora_params_list = [p for n, p in model.named_parameters() if 'lora' in n]
        other_params = [p for n, p in model.named_parameters() if 'lora' not in n and p.requires_grad]
        optimizer = optim.AdamW([
            {'params': other_params, 'lr': args.lr},
            {'params': lora_params_list, 'lr': args.lr * 2},
        ], weight_decay=args.weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(num_training_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )

    best_epoch = None
    best_val_f1 = 0.0
    best_val_acc = 0.0
    best_val_prec = 0.0
    best_val_rec = 0.0
    patience_counter = 0
    best_model_path = os.path.join(args.save_dir, "best_model.pth")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"[{args.variant}] Et + Ev + 全文分支（无 OT 关系分支） | lambda_cl = {args.lambda_cl:g}")

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, optimizer, scheduler, loss_fn, device,
            args.lambda_cl, epoch
        )

        val_metrics = validate(model, val_loader, device)

        val_acc = val_metrics["acc"]
        val_prec = val_metrics["fake_precision"]
        val_rec = val_metrics["fake_recall"]
        val_f1 = val_metrics["fake_f1"]

        if val_f1 > best_val_f1:
            best_epoch = epoch
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_val_prec = val_prec
            best_val_rec = val_rec
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"→ 保存最佳模型 (F1={best_val_f1:.4f}) 到 {best_model_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"早停触发！连续 {args.patience} 个epoch无提升")
                break

    epochs_run = epoch

    # ===== 最终测试集评估 =====
    print("\n" + "="*50)
    print("加载最佳模型，在测试集上评估...")
    print("="*50)
    if best_epoch is None:
        raise RuntimeError("Original Fake-F1 criterion selected no checkpoint for this run.")
    model.load_state_dict(torch.load(best_model_path))
    model.to(device)

    test_loader_to_use = val_loader
    record = make_record(args, val_dataset, best_epoch, best_val_f1, train_dataset, cache_id, cache)
    test_metrics = validate(model, test_loader_to_use, device, record=record)
    if record is not None:
        path = os.path.join(args.save_dir, "final.json")
        with open(path + ".tmp", "w", encoding="utf-8") as fp:
            json.dump(record, fp, ensure_ascii=False, allow_nan=False)
        os.replace(path + ".tmp", path)

    print(f"\n[最终测试] Overall Acc: {test_metrics['acc']:.4f}")
    print(
        f"[最终测试] Real(0) | "
        f"Prec: {test_metrics['real_precision']:.4f} | "
        f"Rec: {test_metrics['real_recall']:.4f} | "
        f"F1: {test_metrics['real_f1']:.4f} | "
        f"Support: {test_metrics['real_support']}"
    )
    print(
        f"[最终测试] Fake(1) | "
        f"Prec: {test_metrics['fake_precision']:.4f} | "
        f"Rec: {test_metrics['fake_recall']:.4f} | "
        f"F1: {test_metrics['fake_f1']:.4f} | "
        f"Support: {test_metrics['fake_support']}"
    )

    # 保存日志
    save_log(args, best_val_f1, best_val_acc, best_val_prec, best_val_rec, epochs_run, total_trainable)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Global_noCL + full-text fusion")

    parser.add_argument("--batch_size", type=int, default=32, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-5, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--epochs", type=int, default=25, help="训练轮数")
    parser.add_argument("--patience", type=int, default=12, help="早停")
    parser.add_argument("--lambda_cl", type=float, default=None, help="固定为 0")
    parser.add_argument("--fusion_mode", type=str, default='tot',
                        choices=['tot'],
                        help="D3 实验固定使用 tot")
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA秩大小")
    parser.add_argument(
        "--ot_reg", type=float, default=0.002,
        help="Sinkhorn 正则强度（只作用于 tot 路径）。本实验默认 0.002；"
             "OT 重校准实验传 --ot_reg 0.002（诊断显示它能去掉近均匀退化）"
    )
    parser.add_argument(
        "--disc_tau", type=float, default=0.07,
        help="D版本 DiscrepancyRAN 中语义相似分布 P = softmax(cos(t,v)/tau) 的温度 τ，"
             "默认 0.07（与 model.temperature 同量级）"
    )
    parser.add_argument("--augment", action="store_true", help="数据增强")
    parser.add_argument("--seed", type=int, default=123, help="随机种子")
    parser.add_argument("--dataset", type=str, default='weibo',
                        choices=['weibo'],
                        help="仅微博")
    parser.add_argument(
        "--mr2_language",
        type=str,
        default="all",
        choices=["all", "zh", "en"],
        help=(
            "MR2语言子集："
            "all=中英文混合，"
            "zh=MR2-C中文，"
            "en=MR2-E英文"
        )
    )
    parser.add_argument("--save_dir", type=str, required=True, help="模型保存目录")

    parser.add_argument("--variant", choices=GROUPS, default="main")
    args = parser.parse_args(argv)
    expected = 0.0
    if args.lambda_cl is not None and args.lambda_cl != expected:
        parser.error(f"{args.variant} requires --lambda_cl {expected:g}")
    args.lambda_cl = expected
    return args


if __name__ == "__main__":
    main(parse_args())
