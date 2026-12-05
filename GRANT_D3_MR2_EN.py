"""GRANT D3 on the binary English subset of MR2.

The landmark projection and discrepancy module come from the Weibo D3
baseline (source MD5: 33c3656c493b10c2345853f7f3c76240).

Usage on the training server:
    python GRANT_D3_MR2_EN.py --check-data
    python -u GRANT_D3_MR2_EN.py --seed 123

Use --english-splits if the three JSON files were already filtered to English.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms


DEFAULT_DATA_ROOT = "/home/xuxiaobao/data/MR2数据集"
DEFAULT_CLIP_PATH = "/home/xuxiaobao/data/clip_model"


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.zeros(rank, in_dim))
        self.lora_b = nn.Parameter(torch.zeros(out_dim, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x):
        return (x @ self.lora_a.t() @ self.lora_b.t()) * self.scaling


class LoRALinear(nn.Module):
    def __init__(self, original_linear, rank=8, alpha=16):
        super().__init__()
        self.original = original_linear
        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False
        self.lora = LoRALayer(original_linear.in_features, original_linear.out_features, rank, alpha)

    def forward(self, x):
        return self.original(x) + self.lora(x)


def apply_lora_to_clip(clip, rank=8, alpha=16):
    for encoder in (clip.text_model.encoder, clip.vision_model.encoder):
        for layer in encoder.layers:
            attention = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(attention, name, LoRALinear(getattr(attention, name), rank, alpha))
    return clip


class OTKernelProjection(nn.Module):
    """
    将每个文本 token 和图像 patch 投影到由可学习地标构成的关系空间。

    输入：
        text_tokens:  [B, Nt, 512]
        image_tokens: [B, Nv, 512]

    输出：
        t_rkhs: [B, Nt, 32]
        v_rkhs: [B, Nv, 32]
    """

    def __init__(self, dim=512, num_landmarks=32):
        super().__init__()

        # 32个可学习的跨模态关系地标
        self.landmarks = nn.Parameter(
            torch.randn(num_landmarks, dim)
        )

        # 控制软分配分布的集中程度
        self.scale = nn.Parameter(
            torch.tensor(2.0)
        )

    def forward(self, text_tokens, image_tokens):

        # 对地标和输入特征进行归一化，
        # 后续内积等价于余弦相似度
        landmarks = F.normalize(
            self.landmarks,
            p=2,
            dim=-1
        )

        text_tokens = F.normalize(
            text_tokens,
            p=2,
            dim=-1
        )

        image_tokens = F.normalize(
            image_tokens,
            p=2,
            dim=-1
        )

        # 每个文本token与32个地标之间的相似度
        # [B, Nt, 512] @ [512, 32]
        # -> [B, Nt, 32]
        text_logits = torch.matmul(
            text_tokens,
            landmarks.t()
        ) * self.scale

        # 每个图像patch与32个地标之间的相似度
        # [B, Nv, 512] @ [512, 32]
        # -> [B, Nv, 32]
        image_logits = torch.matmul(
            image_tokens,
            landmarks.t()
        ) * self.scale

        # 每个token/patch在32个地标上的软分配
        t_rkhs = F.softmax(
            text_logits,
            dim=-1
        )

        v_rkhs = F.softmax(
            image_logits,
            dim=-1
        )

        return t_rkhs, v_rkhs


# ===========================
# TOT创新2: 关系异常模块（D版本）
# ===========================
class DiscrepancyRAN(nn.Module):
    """D版本：用"运输分布 vs 语义相似分布"的差异重新定义关系异常。

    A版本的旧RAN（TopologyReasoning）用 T 做图到文更新 + 边卷积，本质上只看到
    "OT把哪些patch搬给了哪个词元"；本模块改成直接度量 OT 运输分布 Q 与
    语义相似分布 P 之间的不一致 D = |Q - P|：

        P_nm = softmax_m( cos(t_n, v_m) / τ )     语义上词元 n 该关注哪个patch
        Q_nm = T_nm / (Σ_m' T_nm' + δ)            OT 实际上把词元 n 运到了哪个patch
        D_nm = |Q_nm - P_nm|                      两者的逐边差异（关系异常强度）

    每个文本词元提取4个标量。D−c（完整版）：
        [ Σ_m D_nm C_nm ;  max_m D_nm C_nm ;  JS(Q_n || P_n) ;  Σ_m Q_nm C_nm ]
    即"差异有多大 × 差异发生处的代价有多高"、"最大单边差异"、
    "两个分布整体形状差多少"、"实际运输本身的代价"。

    D3（本文件，w/o Cost-Aware Discrepancy）—— 保留关系差异、去掉代价加权：
        [ ½ Σ_m D_nm ;  max_m D_nm ;  JS(Q_n || P_n) ;  0 ]
    验证"只检测关系分布差异是否足够，还是需要结合匹配代价来突出
    '差异大且语义匹配困难'的异常连接"。½·Σ_m D_nm 即 TV(Q_n‖P_n)。
    4 维形状与 feature_mlp 输入保持不变，参数量与 D−c 相同。

    再经 per-token MLP(4→32) + Mean/Max 双池化 + 读出层，得到 32 维 h^r，
    与 A 版本的 h^r 维度一致（D−c 中分类器输入为 [Et;Ev;h_r] = 1056，不含标量 c_i）。
    """

    def __init__(self, ffn_dim=4, hidden=64, out_dim=32, tau=0.07, delta=1e-8):
        super().__init__()
        self.tau = tau
        self.delta = delta
        # 每个文本词元的4个差异特征 → 32维
        self.feature_mlp = nn.Sequential(
            nn.Linear(ffn_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim),
        )
        # Mean + Max 拼接后（64）读出到 32 维，保持 h^r 与 A 版本同维度
        self.readout = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim), nn.LayerNorm(out_dim),
        )

    def forward(self, t_tokens, v_tokens, transport_T, cost):
        """t_tokens [Nt,512], v_tokens [Nv,512], transport_T [Nt,Nv], cost [Nt,Nv]

        D3：签名与 D−c 一致（保持调用点不变），但 cost 在本版本**未被使用**。
        """
        eps = 1e-8

        # P：语义相似度分布（按 patch 维 softmax）
        t_norm = F.normalize(t_tokens, dim=-1)
        v_norm = F.normalize(v_tokens, dim=-1)
        similarity = torch.mm(t_norm, v_norm.transpose(0, 1))       # [Nt, Nv]
        P = F.softmax(similarity / self.tau, dim=-1)

        # Q：OT 运输分布（行归一化；T 来自 Sinkhorn，不参与求导）
        Q = transport_T / (
            transport_T.sum(dim=-1, keepdim=True) + self.delta
        )

        # D：逐边差异
        D = (Q - P).abs()                                           # [Nt, Nv]

        # 特征1/2：只取差异本身，不再用代价 C 加权（D3 的唯一改动）
        # ½·Σ_m Δ_nm 即全变差距离 TV(Q_n, P_n)，与 JS 同为归一化的分布距离
        feat_disc_sum = 0.5 * D.sum(dim=-1, keepdim=True)           # ½Σ_m Δ_nm = TV(Q_n‖P_n)
        feat_disc_max = D.max(dim=-1, keepdim=True).values          # max_m Δ_nm

        # 特征3：JS 散度（两个分布整体形状的差异）—— 本消融保留
        # JS(Q||P) = 0.5*KL(Q||M) + 0.5*KL(P||M), M = (Q+P)/2
        M = 0.5 * (Q + P)
        kl_qm = (Q * (torch.log(Q + eps) - torch.log(M + eps))).sum(dim=-1, keepdim=True)
        kl_pm = (P * (torch.log(P + eps) - torch.log(M + eps))).sum(dim=-1, keepdim=True)
        feat_js = 0.5 * (kl_qm + kl_pm)

        # 特征4：恒 0（原为 Σ_m Q_nm C_nm）。保留这一维使 token_feat 仍是 [Nt,4]，
        #   feature_mlp 的输入维度与参数量与 D−c 完全一致（4,767,172），
        #   但该列恒为 0 ⇒ 其对应权重列的梯度恒为 0，实际等价于只喂 3 维。
        feat_transport = torch.zeros_like(feat_disc_max)            # D3: 恒 0

        token_feat = torch.cat(
            [feat_disc_sum, feat_disc_max, feat_js, feat_transport], dim=-1
        )                                                           # [Nt, 4]

        # D3：cost 不再出现在本模块任何一项里。注意地标投影**不会**因此冻结：
        # POT 的 sinkhorn_log 是可导的（实测 grad_fn=ExpBackward0），
        # 故 loss → h_r → D=|Q−P| → Q=T/ΣT → T → cost → ot_kernel 这条路仍在
        # （实测把 T.detach() 后地标梯度变为 None）。被去掉的是"cost 直接进特征"
        # 这条（ΣD·C 与 ΣQ·C），地标仍照常训练。

        token_emb = self.feature_mlp(token_feat)                    # [Nt, 32]
        pooled = torch.cat(
            [token_emb.mean(dim=0), token_emb.max(dim=0).values], dim=-1
        )                                                           # [64]
        out = self.readout(pooled)                                  # [32]
        return out


class MR2Dataset(Dataset):
    # English ID ranges from D3's existing merged MR2 splits.
    ENGLISH_IDS = {"train": (6406, 11183), "val": (714, 1308), "test": (0, 728)}

    def __init__(self, data_root, split, english_splits=False):
        path = data_root / f"dataset_items_{split}.json"
        with path.open(encoding="utf-8-sig") as file:
            rows = json.load(file)
        if not isinstance(rows, dict):
            raise ValueError(f"{path} must contain a mapping from sample ID to record.")

        if not english_splits:
            start, end = self.ENGLISH_IDS[split]
            expected_ids = [str(index) for index in range(start, end + 1)]
            missing_ids = [sample_id for sample_id in expected_ids if sample_id not in rows]
            if missing_ids:
                raise ValueError(
                    f"{path}: missing {len(missing_ids)} IDs from the merged D3 "
                    f"English range {start}–{end}. If these JSON files already contain "
                    "only English records, rerun with --english-splits."
                )
            english_ids = set(expected_ids)
            rows = {key: value for key, value in rows.items() if key in english_ids}

        self.samples = []
        for sample_id, row in rows.items():
            label = int(row["label"])
            if label == 2:
                continue
            if label not in (0, 1):
                raise ValueError(f"{path}: unexpected label {label} for ID {sample_id}.")
            self.samples.append((row["caption"] or "[NO_TEXT]", data_root / row["image_path"], label))

        counts = Counter(label for _, _, label in self.samples)
        if not counts[0] or not counts[1]:
            raise ValueError(f"{path}: the selected English split must contain both labels. Found {dict(counts)}.")

        # Surface potential dataset mismatches without using a text heuristic to select records.
        cjk_heavy = sum(
            sum("\u3400" <= char <= "\u9fff" for char in caption)
            > sum(char.isascii() and char.isalpha() for char in caption)
            for caption, _, _ in self.samples
        )
        missing_image_count = 0
        first_missing_image = None
        for _, image_path, _ in self.samples:
            if not image_path.is_file():
                missing_image_count += 1
                if first_missing_image is None:
                    first_missing_image = image_path
        print(
            f"[MR2-English] {split}: selected={len(rows)} | binary={len(self.samples)} | "
            f"real={counts[0]} | fake={counts[1]} | CJK-heavy={cjk_heavy} | "
            f"missing_images={missing_image_count}"
        )
        if 2 * cjk_heavy > len(self.samples):
            raise ValueError(f"{path}: most selected captions look Chinese. Check the split and its ID order.")
        if first_missing_image is not None:
            raise FileNotFoundError(f"{path}: first missing image: {first_missing_image}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class GrantD3(nn.Module):
    def __init__(self, clip, lora_rank, ot_reg, disc_tau):
        super().__init__()
        from ot.bregman import sinkhorn_log

        if clip.config.projection_dim != 512:
            raise ValueError(f"Expected a CLIP projection dimension of 512, got {clip.config.projection_dim}.")
        self.sinkhorn_log = sinkhorn_log
        for parameter in clip.parameters():
            parameter.requires_grad = False
        self.clip = apply_lora_to_clip(clip, rank=lora_rank, alpha=16)

        self.attention = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.norm_text = nn.LayerNorm(512)
        self.norm_image = nn.LayerNorm(512)
        self.image_proj = nn.Linear(clip.config.vision_config.hidden_size, 512)
        self.temperature = nn.Parameter(torch.tensor(0.07))
        self.ot_kernel = OTKernelProjection(dim=512, num_landmarks=32)
        self.discrepancy_ran = DiscrepancyRAN(tau=disc_tau)
        self.ot_reg = ot_reg
        self.classifier = nn.Sequential(
            nn.Linear(1056, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 2),
        )

    def forward(self, text_input, image_input):
        text_outputs = self.clip.text_model(
            input_ids=text_input["input_ids"],
            attention_mask=text_input["attention_mask"],
        )
        image_outputs = self.clip.vision_model(pixel_values=image_input["pixel_values"])
        ht = F.normalize(self.clip.text_projection(text_outputs.pooler_output), dim=-1)
        hv = F.normalize(self.clip.visual_projection(image_outputs.pooler_output), dim=-1)

        text_tokens = F.normalize(self.clip.text_projection(text_outputs.last_hidden_state[:, 1:, :]), dim=-1)
        image_tokens = F.normalize(self.image_proj(image_outputs.last_hidden_state[:, 1:, :]), dim=-1)
        mask_t = text_input["attention_mask"][:, 1:].bool()

        text_local, image_local = [], []
        for t_i, v_i, valid in zip(text_tokens, image_tokens, mask_t):
            t_i, v_i = t_i.unsqueeze(0), v_i.unsqueeze(0)
            htv, _ = self.attention(t_i, v_i, v_i)
            # Preserve the submitted D3 cross-attention protocol for this benchmark comparison.
            hvt, _ = self.attention(v_i, t_i, t_i)
            weights = valid[None, :, None].to(t_i.dtype)
            text_local.append((((t_i + htv) * weights).sum(dim=1) / weights.sum().clamp(min=1)).squeeze(0))
            image_local.append((v_i + hvt).mean(dim=1).squeeze(0))

        Et = F.normalize(self.norm_text(ht + torch.stack(text_local)), dim=-1)
        Ev = F.normalize(self.norm_image(hv + torch.stack(image_local)), dim=-1)
        text_aug = F.normalize(text_tokens + Et.unsqueeze(1), dim=-1)
        image_aug = F.normalize(image_tokens + Ev.unsqueeze(1), dim=-1)

        relation_features = []
        for t_i, v_i, valid in zip(text_aug, image_aug, mask_t):
            t_i = t_i[valid]
            text_mass, image_mass = self.ot_kernel(t_i.unsqueeze(0), v_i.unsqueeze(0))
            cost = torch.cdist(text_mass.squeeze(0).float(), image_mass.squeeze(0).float(), p=2)
            cost = cost / (cost.max().detach() + 1e-8)
            a = torch.ones(cost.size(0), device=cost.device) / cost.size(0)
            b = torch.ones(cost.size(1), device=cost.device) / cost.size(1)
            T = self.sinkhorn_log(a, b, cost, reg=self.ot_reg, numItermax=500, stopThr=1e-3).float()
            relation_features.append(self.discrepancy_ran(t_i, v_i, T, cost))

        h_r = torch.stack(relation_features)
        logits = self.classifier(torch.cat([Et, Ev, h_r], dim=-1))
        return logits, Et, Ev, h_r


def get_collate_fn(processor, image_size, max_length, augment=False):
    transform = None
    if augment:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        ])

    def collate(batch):
        texts, image_paths, labels = zip(*batch)
        text_inputs = processor(
            text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_length
        )
        images = []
        for path in image_paths:
            with Image.open(path) as source_image:
                img = source_image.convert("RGB").resize((image_size, image_size))
            images.append(transform(img) if transform else img)
        image_inputs = processor(images=images, return_tensors="pt")
        return text_inputs, image_inputs, torch.tensor(labels, dtype=torch.long)

    return collate


def calculate_metrics(all_labels, all_preds):
    # labels=[0, 1] 保证第0项始终对应real，第1项对应fake
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels,
        all_preds,
        labels=[0, 1],
        average=None,
        zero_division=0
    )

    return {
        "acc": accuracy_score(all_labels, all_preds),

        "real_precision": precision[0],
        "real_recall": recall[0],
        "real_f1": f1[0],
        "real_support": int(support[0]),

        "fake_precision": precision[1],
        "fake_recall": recall[1],
        "fake_f1": f1[1],
        "fake_support": int(support[1]),
    }


# -------------------------------
# 训练与验证
# -------------------------------
def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device, lambda_cl, epoch):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for text_input, image_input, labels in loader:
        text_input = {k: v.to(device) for k, v in text_input.items()}
        image_input = {k: v.to(device) for k, v in image_input.items()}
        labels = labels.to(device)

        logits, Et, Ev, _ = model(text_input, image_input)
        ce_loss = loss_fn(logits, labels)

        sim_matrix = torch.mm(Et, Ev.t()) / model.temperature
        labels_cl = torch.arange(Et.size(0), device=device)
        Lcl = F.cross_entropy(sim_matrix, labels_cl)

        loss = ce_loss + lambda_cl * Lcl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_labels)
    metrics = calculate_metrics(all_labels, all_preds)

    print(
        f"[Train] Epoch {epoch} | "
        f"Loss: {avg_loss:.4f} | Acc: {metrics['acc']:.4f}"
    )
    print(
        f"        Real(0) | "
        f"Prec: {metrics['real_precision']:.4f} | "
        f"Rec: {metrics['real_recall']:.4f} | "
        f"F1: {metrics['real_f1']:.4f} | "
        f"Support: {metrics['real_support']}"
    )
    print(
        f"        Fake(1) | "
        f"Prec: {metrics['fake_precision']:.4f} | "
        f"Rec: {metrics['fake_recall']:.4f} | "
        f"F1: {metrics['fake_f1']:.4f} | "
        f"Support: {metrics['fake_support']}"
    )

    # 保持main中的原有接收方式不变
    return avg_loss, metrics["acc"], metrics["fake_f1"]


def validate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for text_input, image_input, labels in loader:
            text_input = {k: v.to(device) for k, v in text_input.items()}
            image_input = {k: v.to(device) for k, v in image_input.items()}
            labels = labels.to(device)

            logits, _, _, _ = model(text_input, image_input)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    metrics = calculate_metrics(all_labels, all_preds)

    print(f"[Valid] Acc: {metrics['acc']:.4f}")
    print(
        f"        Real(0) | "
        f"Prec: {metrics['real_precision']:.4f} | "
        f"Rec: {metrics['real_recall']:.4f} | "
        f"F1: {metrics['real_f1']:.4f} | "
        f"Support: {metrics['real_support']}"
    )
    print(
        f"        Fake(1) | "
        f"Prec: {metrics['fake_precision']:.4f} | "
        f"Rec: {metrics['fake_recall']:.4f} | "
        f"F1: {metrics['fake_f1']:.4f} | "
        f"Support: {metrics['fake_support']}"
    )

    return metrics


# -------------------------------


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main(args):
    data_root = Path(args.data_root)
    datasets = {
        split: MR2Dataset(data_root, split, english_splits=args.english_splits)
        for split in ("train", "val", "test")
    }
    if args.check_data:
        return

    from transformers import CLIPModel, CLIPProcessor, get_cosine_schedule_with_warmup

    if args.batch_size < 2:
        raise ValueError("--batch-size must be at least 2 for the D3 classifier's BatchNorm.")
    if args.epochs < 1 or args.patience < 1 or args.ot_reg <= 0 or args.disc_tau <= 0:
        raise ValueError("Epochs, patience, OT regularization, and discrepancy temperature must be positive.")

    save_dir = Path(args.save_dir or f"./checkpoints/grant_d3_mr2e_clip_seed{args.seed}")
    best_model_path = save_dir / "best_model.pth"
    if best_model_path.exists():
        raise FileExistsError(f"{best_model_path} already exists. Use a new --save-dir for this run.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPModel.from_pretrained(args.clip_path, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(args.clip_path, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    model = GrantD3(clip, args.lora_rank, args.ot_reg, args.disc_tau).to(device)
    image_size = clip.config.vision_config.image_size
    patch_size = clip.config.vision_config.patch_size
    max_length = min(77, clip.config.text_config.max_position_embeddings)
    print(
        f"[GRANT D3 | MR2-English] CLIP={args.clip_path} | image={image_size} | "
        f"patch={patch_size} | seed={args.seed} | device={device} | "
        f"ot_reg={args.ot_reg:g} | disc_tau={args.disc_tau:g}"
    )

    train_collate = get_collate_fn(processor, image_size, max_length, augment=args.augment)
    eval_collate = get_collate_fn(processor, image_size, max_length)
    train_loader = DataLoader(
        datasets["train"], batch_size=args.batch_size, shuffle=True, collate_fn=train_collate,
        drop_last=(len(datasets["train"]) % args.batch_size == 1),
    )
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size, collate_fn=eval_collate)
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size, collate_fn=eval_collate)

    adapter_params, other_params = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (adapter_params if "lora" in name else other_params).append(parameter)
    optimizer = optim.AdamW(
        [{"params": other_params, "lr": args.lr}, {"params": adapter_params, "lr": args.lr * 2}],
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    training_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(training_steps * 0.1), training_steps)

    save_dir.mkdir(parents=True, exist_ok=True)
    best_val = None
    wait = 0
    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, args.lambda_cl, epoch)
        val = validate(model, val_loader, device)
        if best_val is None or val["fake_f1"] > best_val["fake_f1"]:
            best_val = val
            wait = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"[Checkpoint] epoch={epoch} | val_fake_f1={val['fake_f1']:.4f} | {best_model_path}")
        else:
            wait += 1
            if wait >= args.patience:
                break

    # Load this run's state dict and evaluate the held-out MR2 test split once.
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test = validate(model, test_loader, device)
    print(f"[最终测试] Overall Acc: {test['acc']:.4f}")
    for name, label in (("real", 0), ("fake", 1)):
        print(
            f"[最终测试] {name.title()}({label}) | Prec: {test[f'{name}_precision']:.4f} | "
            f"Rec: {test[f'{name}_recall']:.4f} | F1: {test[f'{name}_f1']:.4f} | "
            f"Support: {test[f'{name}_support']}"
        )
    with (save_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(
            {"model": "GRANT-D3", "dataset": "MR2-English-binary", "settings": vars(args),
             "clip_patch_size": patch_size, "split_counts": {key: len(value) for key, value in datasets.items()},
             "best_validation": best_val, "test": test, "epochs_trained": epoch},
            file, ensure_ascii=False, indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRANT D3 on MR2-English (binary)")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--clip-path", default=DEFAULT_CLIP_PATH)
    parser.add_argument("--english-splits", action="store_true", help="Input JSON files already contain only English.")
    parser.add_argument("--check-data", action="store_true", help="Validate language selection and image paths, then exit.")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lambda-cl", type=float, default=0.1)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--ot-reg", "--ot_reg", type=float, default=0.002)
    parser.add_argument("--disc-tau", "--disc_tau", type=float, default=0.07)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--save-dir", "--save_dir")
    main(parser.parse_args())
