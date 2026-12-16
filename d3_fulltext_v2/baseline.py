"""Original D3 with two controlled factors: the OT relation branch and CL."""
import hashlib
import os
import json
import math
import time
import random
import argparse
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import ot
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import ChineseCLIPProcessor, ChineseCLIPModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import get_cosine_schedule_with_warmup
import torchvision.transforms as transforms
import numpy as np

# Chinese-CLIP 模型目录（Hugging Face格式）
CHINESE_CLIP_PATH = "/home/xuxiaobao/data/chinese_clip_model"


# ===========================
# LoRA: 低秩适配CLIP
# ===========================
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


def apply_lora_to_chinese_clip(clip, rank=8, alpha=16):
    """对Chinese-CLIP文本和视觉编码器的Q/K/V/O注入LoRA。"""

    # 中文文本编码器：BERT结构
    for layer in clip.text_model.encoder.layer:
        layer.attention.self.query = LoRALinear(
            layer.attention.self.query, rank, alpha
        )
        layer.attention.self.key = LoRALinear(
            layer.attention.self.key, rank, alpha
        )
        layer.attention.self.value = LoRALinear(
            layer.attention.self.value, rank, alpha
        )
        layer.attention.output.dense = LoRALinear(
            layer.attention.output.dense, rank, alpha
        )

    # 视觉编码器：ViT结构
    for layer in clip.vision_model.encoder.layers:
        layer.self_attn.q_proj = LoRALinear(
            layer.self_attn.q_proj, rank, alpha
        )
        layer.self_attn.k_proj = LoRALinear(
            layer.self_attn.k_proj, rank, alpha
        )
        layer.self_attn.v_proj = LoRALinear(
            layer.self_attn.v_proj, rank, alpha
        )
        layer.self_attn.out_proj = LoRALinear(
            layer.self_attn.out_proj, rank, alpha
        )

    return clip


# ===========================
# TOT创新1: OT核投影（创建32个科学习地标点，把文本和图像token投影到这32个地标点，输出：每个token到地标的软分配权重分布。比喻：把100个单词用32个“主题词”来概括表达。）
# ===========================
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

        # Q：OT 运输分布（行归一化；保留 Sinkhorn 计算图）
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


# ===========================
# 数据预处理
# ===========================
def preprocess_data(text, image_path, processor):
    if not text or not isinstance(text, str) or text.strip() == "":
        text = "[NO_TEXT]"
    text_input = processor(text=text, return_tensors="pt", truncation=True, max_length=77)
    if image_path == "Null" or not image_path:
        place = r"/mnt/data/xuxiaobao/weibo/image_place.jpg"
        image = Image.open(place).convert("RGB").resize((224, 224))
    else:
        image = Image.open(image_path).convert("RGB").resize((224, 224))
    image_input = processor(images=image, return_tensors="pt")
    return text_input, image_input


# -------------------------------
# 数据集类
# -------------------------------
class RumorDataset(Dataset):
    def __init__(self, dataframe, processor):
        self.dataframe = dataframe
        self.processor = processor

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        text = row["clean_text"] if pd.notna(row["clean_text"]) else "[NO_TEXT]"
        image_path = row["img_path"] if pd.notna(row["img_path"]) and row["img_path"] != "Null" else None
        label = int(row["label"])
        return text, image_path, label


# -------------------------------
# MR2数据集类
# -------------------------------
class MR2Dataset(Dataset):
    # 各split中中文(MR2-C)和英文(MR2-E)的编号范围（按实际数据标定）
    LANGUAGE_RANGES = {
        "train": {"zh": (0, 6405), "en": (6406, 11183)},
        "val": {"zh": (0, 713), "en": (714, 1308)},
        "test": {"zh": (729, 1307), "en": (0, 728)},
    }

    def __init__(self, json_path, img_root, processor, split="train", language="all"):
        self.processor = processor
        self.img_root = img_root
        with open(json_path, "r") as f:
            raw = json.load(f)

        if language not in ["all", "zh", "en"]:
            raise ValueError(
                f"未知语言设置：{language}，"
                f"应为 all、zh 或 en"
            )

        self.samples = []

        for sample_key, sample in raw.items():
            sample_id = int(sample_key)
            label = int(sample["label"])

            # 只保留label 0和1，删除不可验证类别2
            if label == 2:
                continue

            # 根据编号范围筛选中文或英文
            if language != "all":
                start_id, end_id = self.LANGUAGE_RANGES[split][language]

                if not (start_id <= sample_id <= end_id):
                    continue

            self.samples.append({
                "sample_id": sample_id,
                "caption": sample["caption"],
                "image_path": sample["image_path"],
                "label": label,
            })

        language_name = {
            "all": "中英文混合",
            "zh": "中文MR2-C",
            "en": "英文MR2-E",
        }[language]

        print(
            f"[MR2Dataset] split={split} | "
            f"language={language_name} | "
            f"samples={len(self.samples)}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        text = (
            sample["caption"]
            if sample["caption"]
            else "[NO_TEXT]"
        )

        image_path = os.path.join(
            self.img_root,
            sample["image_path"]
        )

        label = sample["label"]

        return text, image_path, label


# -------------------------------
# Consistency
# -------------------------------
class Consistency(nn.Module):
    def __init__(self, dim=512, views=2, num_cls=2):
        super().__init__()
        self.views = views
        self.num_cls = num_cls
        self.cls_token = nn.Parameter(torch.zeros(1, num_cls, dim))
        self.QW = nn.Linear(dim, dim * views)
        self.FW = nn.ModuleList([nn.Linear(dim, dim) for _ in range(views)])
        self.FW2 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(views)])
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, *datas):
        Qs = self.QW(self.cls_token).chunk(self.views, dim=-1)
        sims, Vs = [], []
        for i in range(self.views):
            Q = Qs[i]
            F1 = self.FW[i](datas[i])
            F2 = self.FW2[i](datas[i])
            sim = F.cosine_similarity(Q, F1.unsqueeze(1), dim=-1)
            sims.append(sim)
            Vs.append(F2.unsqueeze(1))
        sims = torch.stack(sims, dim=1)
        Vs = torch.stack(Vs, dim=1)
        fused = (sims.unsqueeze(-1) * Vs).sum(dim=1)
        return fused, sims


# -------------------------------
# StableCLIPModel (with LoRA + transport cost)
# -------------------------------
class StableCLIPModel(nn.Module):
    def __init__(self, num_classes=2, fusion_mode='original', lora_rank=8):
        super().__init__()
        self.num_classes = num_classes
        self.fusion_mode = fusion_mode
        self.clip = ChineseCLIPModel.from_pretrained(
            CHINESE_CLIP_PATH,
            local_files_only=True
        )

        # 启动检查：打印CLIP配置
        print(f"CLIP类型: {type(self.clip).__name__}")
        print(f"CLIP路径: {CHINESE_CLIP_PATH}")
        print(f"文本隐藏维度: {self.clip.config.text_config.hidden_size}")
        print(f"视觉隐藏维度: {self.clip.config.vision_config.hidden_size}")
        print(f"投影维度: {self.clip.config.projection_dim}")
        print(f"Patch size: {self.clip.config.vision_config.patch_size}")

        # 冻结所有CLIP参数
        for p in self.clip.parameters():
            p.requires_grad = False

        # LoRA: 解冻所有Attention层的低秩适配器
        if fusion_mode in ('tot', 'lora'):
            self.clip = apply_lora_to_chinese_clip(self.clip, rank=lora_rank, alpha=16)
            # LoRA参数默认requires_grad=True（因为nn.Parameter默认需要梯度）
            # 但仍需确保原始linear的bias可能已经require_grad=False
            # 这里不做额外操作，因为LoRALinear里已经设了requires_grad=False

            # LoRA注入完整性检查
            lora_linear_count = sum(
                1 for module in self.clip.modules()
                if isinstance(module, LoRALinear)
            )
            expected_lora_count = (
                len(self.clip.text_model.encoder.layer)
                + len(self.clip.vision_model.encoder.layers)
            ) * 4
            print(
                f"LoRALinear数量: {lora_linear_count}, "
                f"预期数量: {expected_lora_count}"
            )
            if lora_linear_count != expected_lora_count:
                raise RuntimeError(
                    f"LoRA注入不完整：实际{lora_linear_count}，"
                    f"预期{expected_lora_count}"
                )

        self.attention = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.norm_text = nn.LayerNorm(512)
        self.norm_image = nn.LayerNorm(512)
        text_hidden_dim = self.clip.config.text_config.hidden_size
        vision_hidden_dim = self.clip.config.vision_config.hidden_size
        projection_dim = self.clip.config.projection_dim

        if projection_dim != 512:
            raise ValueError(
                f"Expected Chinese-CLIP projection_dim=512, got {projection_dim}"
            )

        self.image_proj = nn.Linear(vision_hidden_dim, 512)
        self.consistency = Consistency(dim=512, views=2, num_cls=num_classes)
        self.temperature = nn.Parameter(torch.tensor(0.07))

        # TOT级联模块
        if fusion_mode == 'tot':
            self.ot_kernel = OTKernelProjection(dim=512, num_landmarks=32)
            # D版本：旧RAN（TopologyReasoning）替换为 DiscrepancyRAN，
            # tau 由 --disc_tau 注入（默认 0.07，与 model.temperature 一致）
            self.discrepancy_ran = DiscrepancyRAN(tau=0.07)
            # 最终特征: Et(512) + Ev(512) + topo(32) = 1056
            # D−c：删除全局代价标量 c_i = <T,C>，分类器不再看到它。
            # D3 仅用代价构造 T，分类器使用 TV、Peak 与 JS 的聚合输出。
            cls_in_dim = 512 + 512 + 32
        elif fusion_mode == 'original':
            cls_in_dim = 2057
        else:  # lora模式（同original结构，但加了LoRA）
            cls_in_dim = 2057

        self.classifier = nn.Sequential(
            nn.Linear(cls_in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, self.num_classes)
        )

        # 保留原构造初值，训练与复评入口在运行前显式设置 ot_reg。
        self.ot_reg = 0.1

        # D版本：语义相似分布 P 的温度 τ，由 --disc_tau 注入（默认 0.07）
        self.disc_tau = 0.07
        if hasattr(self, "discrepancy_ran"):
            self.discrepancy_ran.tau = self.disc_tau

    def forward(self, text_input, image_input, return_extra_loss=False,
                intervention="normal", hr_mean=None, cost_mean=None,
                return_internal=False):
        """干预参数只用于事后的推理诊断，默认值保证训练行为与之前完全一致：
            intervention="normal" -> 走原路径，不做任何修改。
          可用取值（只作用于 tot 路径，即分类器输入 [Et;Ev;h_r] = 1056）：
            "normal" / "hr_shuffle" / "hr_const" / "cost_shuffle" / "cost_const"
          hr_mean [32] / cost_mean [1] 由训练集统计得到，供 *_const 使用。
          return_internal=True 时额外返回 cost_feats，便于收集训练集均值。
        """
        text_feat = self.clip.get_text_features(**text_input)
        image_feat = self.clip.get_image_features(**image_input)
        ht = F.normalize(text_feat, dim=-1)
        hv = F.normalize(image_feat, dim=-1)

        # token特征（提前提取，供样本级交叉注意力使用；Chinese-CLIP文本token 768维→text_projection映射到512，图像patch自动196个）
        text_model_inputs = {
            "input_ids": text_input["input_ids"],
            "attention_mask": text_input["attention_mask"],
        }
        if "token_type_ids" in text_input:
            text_model_inputs["token_type_ids"] = text_input["token_type_ids"]

        text_outputs = self.clip.text_model(**text_model_inputs)
        image_outputs = self.clip.vision_model(pixel_values=image_input["pixel_values"])

        text_tokens_raw = text_outputs.last_hidden_state[:, 1:, :]
        image_tokens_raw = image_outputs.last_hidden_state[:, 1:, :]

        text_tokens = self.clip.text_projection(text_tokens_raw)
        image_tokens = self.image_proj(image_tokens_raw)

        text_tokens = F.normalize(text_tokens, dim=-1)
        image_tokens = F.normalize(image_tokens, dim=-1)

        # 首次前向传播打印一次shape
        if not hasattr(self, "_shape_checked"):
            print(f"ht shape: {tuple(ht.shape)}")
            print(f"hv shape: {tuple(hv.shape)}")
            print(f"text_tokens shape: {tuple(text_tokens.shape)}")
            print(f"image_tokens shape: {tuple(image_tokens.shape)}")

            assert ht.size(-1) == 512
            assert hv.size(-1) == 512
            assert text_tokens.size(-1) == 512
            assert image_tokens.size(-1) == 512

            self._shape_checked = True

        # 文本padding mask：去掉[CLS]后与text_tokens逐位置对齐，[真实token|EOS]=1，[PAD]=0
        mask_t = text_input["attention_mask"][:, 1:]

        # 步骤1: 样本级（局部）交叉注意力：每样本独立，本样本文本token ↔ 本样本图像token，不跨batch。
        # 原版是 attention(ht, hv, hv)，ht.unsqueeze(0) 会把整个batch拼成一条序列，样本之间互相"偷看"；
        # 这里逐样本在token级做交叉注意力，mask加权池化后作为粗对齐特征，再与CLIP全局特征ht/hv相加做残差。
        Et_local_list, Ev_local_list = [], []
        for i in range(text_tokens.size(0)):
            t_i = text_tokens[i].unsqueeze(0)    # [1, Nt, 512]
            v_i = image_tokens[i].unsqueeze(0)   # [1, Nv, 512]
            htv, _ = self.attention(t_i, v_i, v_i)   # 文本token以本样本图像token为key/value
            hvt, _ = self.attention(v_i, t_i, t_i)   # 图像token以本样本文本token为key/value
            m_i = mask_t[i].float().unsqueeze(0).unsqueeze(-1)   # [1, Nt, 1]
            Et_local_list.append((((t_i + htv) * m_i).sum(dim=1) / m_i.sum().clamp(min=1)).squeeze(0))   # [512]
            Ev_local_list.append((v_i + hvt).mean(dim=1).squeeze(0))   # [512]
        Et_local = torch.stack(Et_local_list, dim=0)  # [B, 512]
        Ev_local = torch.stack(Ev_local_list, dim=0)  # [B, 512]
        Et = self.norm_text(ht + Et_local)
        Ev = self.norm_image(hv + Ev_local)
        Et = F.normalize(Et, p=2, dim=-1)
        Ev = F.normalize(Ev, p=2, dim=-1)

        if not getattr(self, "local_enabled", True):
            # Same global path, including both directions of cross-attention.
            # No landmarks, transport or discrepancy features enter this group.
            if intervention != "normal":
                raise ValueError("No local branch to intervene on")
            logits = self.classifier(torch.cat([Et, Ev], dim=-1))
            if return_internal:
                return logits, Et, Ev, None, None
            return logits, Et, Ev, None

        # ============ TOT级联路径 ============
        if self.fusion_mode == 'tot':
            t_aug = text_tokens + Et.unsqueeze(1)
            v_aug = image_tokens + Ev.unsqueeze(1)
            t_aug = F.normalize(t_aug, dim=-1)
            v_aug = F.normalize(v_aug, dim=-1)

            topo_feats, cost_feats = [], []
            for i in range(t_aug.size(0)):
                # 只保留有效文本token（删除Padding）。
                # 必须在进入OT拓扑分支之前删除：仅把Padding置零不够，
                # OT仍会把全零节点计入文本边缘分布 a = 1/N_t。
                valid_mask = text_input["attention_mask"][i, 1:].bool()
                t_i = t_aug[i][valid_mask]
                v_i = v_aug[i]  # 图像patch数量由ViT-B/16动态得到（196个），无需去Padding

                # OT核投影（只针对有效文本节点）
                t_rkhs_i, v_rkhs_i = self.ot_kernel(t_i.unsqueeze(0), v_i.unsqueeze(0))

                cost = torch.cdist(t_rkhs_i[0].float(), v_rkhs_i[0].float(), p=2)
                cost = cost / (cost.max().detach() + 1e-8)

                a = torch.ones(cost.size(0), device=cost.device) / cost.size(0)
                b = torch.ones(cost.size(1), device=cost.device) / cost.size(1)
                # reg 由 --ot_reg 注入（self.ot_reg），不再硬编码
                T = ot.bregman.sinkhorn_log(
                    a, b, cost, reg=self.ot_reg, numItermax=500, stopThr=1e-3
                )
                T = T.float()

                # D版本：关系异常模块吃 (t_i, v_i, T, cost)，输出32维 h^r
                # （A版本这里是 self.topology(t_i, v_i, T)，只吃 T 不吃 cost）
                topo = self.discrepancy_ran(t_i, v_i, T, cost)
                topo_feats.append(topo)

                # 运输成本作为显式不一致特征
                transport_cost = (T * cost).sum()
                cost_feats.append(transport_cost)

            topo_feats = torch.stack(topo_feats, dim=0)
            # D−c：c_i 仍然照常计算（供日志诊断），但不再拼进分类器输入
            cost_feats = torch.stack(cost_feats, dim=0).unsqueeze(-1)  # [B, 1]

            # ===== 推理干预（只在 intervention != "normal" 时生效，训练不受影响） =====
            # D−c 已把 c_i 从分类器输入里删掉，所以 cost_* 两种干预无意义，只保留 hr_*
            if intervention == "hr_shuffle":
                perm = torch.randperm(topo_feats.size(0), device=topo_feats.device)
                topo_feats = topo_feats[perm]
            elif intervention == "hr_const":
                assert hr_mean is not None, "hr_const 需要传入训练集 h_r 均值"
                topo_feats = hr_mean.to(topo_feats.device).expand_as(topo_feats)
            elif intervention != "normal":
                raise ValueError(f"未知 intervention: {intervention}")

            # D−c：分类器输入 = [Et ; Ev ; h_r]，不再包含标量 c_i
            final_feat = torch.cat([Et, Ev, topo_feats], dim=-1)  # [B, 1056]
            assert final_feat.size(-1) == 1056
            logits = self.classifier(final_feat)
            if return_internal:
                return logits, Et, Ev, topo_feats, cost_feats
            return logits, Et, Ev, topo_feats

        # ============ original / lora 路径（保持原版逻辑） ============
        local_text, local_image, ot_stats = [], [], []
        for i in range(text_tokens.size(0)):
            t_i = text_tokens[i][mask_t[i] > 0]
            v_i = image_tokens[i]
            cost = torch.cdist(t_i, v_i, p=2)
            cost = cost / (cost.max().detach() + 1e-8)
            a = torch.ones(t_i.size(0), device=t_i.device) / t_i.size(0)
            b = torch.ones(v_i.size(0), device=v_i.device) / v_i.size(0)
            # original/lora 基线路径：保持 reg=0.1 不变（--ot_reg 只作用于 tot 路径，
            # 以免改动基线融合方式的行为、破坏与既有实验的可比性）
            T = ot.bregman.sinkhorn_log(a, b, cost, reg=0.1, numItermax=500, stopThr=1e-3)
            T = T.float()

            entropy_per_token = -(T * torch.log(T + 1e-8)).sum(dim=1)
            max_match_per_token = T.max(dim=1)[0]
            stats_i = torch.stack([
                entropy_per_token.mean(), entropy_per_token.max(), entropy_per_token.std(),
                max_match_per_token.mean(), max_match_per_token.min(), max_match_per_token.std(),
                (T * cost).sum(), T.view(-1).var(), (max_match_per_token < 0.1).float().mean()
            ])
            ot_stats.append(stats_i)

            v_align = torch.matmul(T, v_i)
            h_local, _ = self.attention(t_i.unsqueeze(0), v_align.unsqueeze(0), v_align.unsqueeze(0))
            t_local = (t_i + h_local.squeeze(0)).mean(dim=0)
            v_local = v_align.mean(dim=0)
            local_text.append(t_local)
            local_image.append(v_local)

        local_text = F.normalize(torch.stack(local_text, dim=0), dim=-1)
        local_image = F.normalize(torch.stack(local_image, dim=0), dim=-1)
        ot_stats = torch.stack(ot_stats, dim=0)

        fused, sims = self.consistency(Et, Ev)
        global_feat = torch.cat([Et, Ev], dim=-1)
        local_feat = torch.cat([local_text, local_image], dim=-1)
        final_feat = torch.cat([global_feat, local_feat, ot_stats], dim=-1)

        logits = self.classifier(final_feat)
        return logits, Et, Ev, ot_stats


# -------------------------------
# collate_fn
# -------------------------------
def get_collate_fn(processor, augment=False):
    transform = None
    if augment:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0))
        ])

    def collate(batch):
        texts, image_paths, labels = zip(*batch)
        text_inputs = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77)
        images = []
        for path in image_paths:
            if path is None:
                img = Image.open(r"/mnt/data/xuxiaobao/weibo/image_place.jpg").convert("RGB")
            else:
                img = Image.open(path).convert("RGB")
            img = img.resize((224, 224))
            if transform:
                img = transform(img)
            images.append(img)
        image_inputs = processor(images=images, return_tensors="pt", padding=True)
        labels = torch.tensor(labels, dtype=torch.long)
        return text_inputs, image_inputs, labels

    return collate


# -------------------------------
# 统一指标计算：同时输出 real(0) 与 fake(1) 两类指标
# -------------------------------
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

        if lambda_cl == 0.0:
            loss = ce_loss
        else:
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

    avg_loss = total_loss / len(loader.dataset)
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


def validate(model, loader, device, record=None):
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

    if record is not None:
        record["labels"] = [int(x) for x in all_labels]
        record["preds"] = [int(x) for x in all_preds]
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
# 日志记录
# -------------------------------
LOG_FILE = "experiment_log.json"

def save_log(args, best_val_f1, best_val_acc, best_val_prec, best_val_rec, epochs_run, total_trainable):
    log_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fusion_mode": args.fusion_mode,
        "lora_rank": args.lora_rank,
        "hyperparams": {
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "patience": args.patience,
            "lambda_cl": args.lambda_cl,
            "augment": args.augment,
        },
        "results": {
            "best_f1": round(best_val_f1, 4),
            "best_acc": round(best_val_acc, 4),
            "best_prec": round(best_val_prec, 4),
            "best_rec": round(best_val_rec, 4),
            "epochs_trained": epochs_run,
        },
        "model_info": {
            "trainable_params_k": round(total_trainable / 1024, 1),
        }
    }

    # 读取已有日志，追加，再写回
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                logs = json.load(f)
        except:
            logs = []

    logs.append(log_entry)
    # 按f1降序排序，方便比较
    logs.sort(key=lambda x: x["results"]["best_f1"], reverse=True)

    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)

    print(f"\n📋 日志已保存到 {LOG_FILE}")
    print(f"当前排名: 在 {len(logs)} 次实验中排名第 "
          f"{sum(1 for l in logs if l['results']['best_f1'] > best_val_f1) + 1}")


# -------------------------------
# 主函数
# -------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# (local branch enabled, contrastive loss weight)
VARIANTS = {
    "d3": (True, 0.1),
    "global": (False, 0.1),
    "d3_nocl": (True, 0.0),
    "global_nocl": (False, 0.0),
}


def configure_variant(model, variant):
    if model.fusion_mode != "tot" or variant not in VARIANTS:
        raise ValueError("This experiment requires the D3 tot backbone.")
    if hasattr(model, "local_enabled"):
        raise RuntimeError("Configure a newly initialized model exactly once.")
    model.local_enabled, weight = VARIANTS[variant]
    if not model.local_enabled:
        # Start from the very same seeded D3 as the local arm. Remove the two
        # modules and only their input columns. No additional random draws.
        del model.ot_kernel
        del model.discrepancy_ran
        first = model.classifier[0]
        assert first.in_features == 1056 and first.weight.shape == (512, 1056)
        first.weight = nn.Parameter(first.weight[:, :1024].detach().clone().contiguous())
        first.in_features = 1024
    if weight == 0.0:
        model.temperature.requires_grad_(False)


def sample_digest(dataset):
    # Hash the ordered dataset items, not the decoded images. No raw posts saved.
    digest = hashlib.sha256()
    for index in range(len(dataset)):
        digest.update(json.dumps(dataset[index], ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def make_record(args, val_dataset, best_epoch, best_val_f1, train_dataset=None):
    local, weight = VARIANTS[args.variant]
    if weight != args.lambda_cl:
        raise ValueError("CL weight does not match the run name")
    return {
        "experiment": "d3_cl_2x2", "source": "trained",
        "sample_hash": sample_digest(val_dataset),
        "train_hash": sample_digest(train_dataset) if train_dataset is not None else None,
        "variant": args.variant, "seed": args.seed, "local_enabled": local,
        "lambda_cl": weight, "best_epoch": best_epoch, "best_fake_f1": best_val_f1,
        "protocol": {k: v for k, v in vars(args).items()
                     if k not in ("variant", "seed", "save_dir", "lambda_cl")},
    }


def main(args):
    if args.lambda_cl != VARIANTS[args.variant][1]:
        raise ValueError("CL weight does not match the selected experiment")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"随机种子: {args.seed}")

    processor = ChineseCLIPProcessor.from_pretrained(
        CHINESE_CLIP_PATH,
        local_files_only=True
    )
    num_classes = 2
    model = StableCLIPModel(num_classes=num_classes, fusion_mode=args.fusion_mode, lora_rank=args.lora_rank).to(device)

    configure_variant(model, args.variant)

    # LoRA参数数量统计
    lora_params = sum(p.numel() for n, p in model.named_parameters() if 'lora' in n and p.requires_grad)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA参数量: {lora_params/1024:.1f}K | 总可训练: {total_trainable/1024:.1f}K")

    if args.dataset == "mr2":
        data_root = r"/home/xuxiaobao/data/MR2数据集"

        train_dataset = MR2Dataset(
            os.path.join(data_root, "dataset_items_train.json"),
            data_root, processor,
            split="train",
            language=args.mr2_language,
        )

        val_dataset = MR2Dataset(
            os.path.join(data_root, "dataset_items_val.json"),
            data_root, processor,
            split="val",
            language=args.mr2_language,
        )

        test_dataset = MR2Dataset(
            os.path.join(data_root, "dataset_items_test.json"),
            data_root, processor,
            split="test",
            language=args.mr2_language,
        )
    else:
        df_train = pd.concat([
            pd.read_csv(r"/mnt/data/xuxiaobao/weibo/train_rumor_data.csv"),
            pd.read_csv(r"/mnt/data/xuxiaobao/weibo/train_nonrumor_data.csv")
        ])

        df_val = pd.concat([
            pd.read_csv(r"/mnt/data/xuxiaobao/weibo/test_rumor_data.csv"),
            pd.read_csv(r"/mnt/data/xuxiaobao/weibo/test_nonrumor_data.csv")
        ])

        train_dataset = RumorDataset(df_train, processor)
        val_dataset = RumorDataset(df_val, processor)

    collate_fn = get_collate_fn(processor, augment=args.augment)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    if args.dataset == "mr2":
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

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

    if model.local_enabled:
        model.ot_reg = args.ot_reg
        print(f"OT 正则强度 reg = {args.ot_reg:g}")
        model.disc_tau = args.disc_tau
        model.discrepancy_ran.tau = args.disc_tau
        print(f"DiscrepancyRAN 温度 tau = {args.disc_tau:g}（P = softmax(cos(t,v)/tau)）")
        print(f"[{args.variant}] TV / Peak / JS | Mean + Max | lambda_cl = {args.lambda_cl:g}")
    else:
        print(f"[{args.variant}] Et + Ev（保留交叉注意力，无 OT 关系分支） | lambda_cl = {args.lambda_cl:g}")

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

    if args.dataset == "mr2":
        test_loader_to_use = test_loader
    else:
        test_loader_to_use = val_loader  # 微博没有独立测试集，用val（就是test）

    record = (make_record(args, val_dataset, best_epoch, best_val_f1, train_dataset)
              if args.dataset == "weibo" else None)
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
    parser = argparse.ArgumentParser(description="CLIP + LoRA + TOT")

    parser.add_argument("--batch_size", type=int, default=32, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-5, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--epochs", type=int, default=25, help="训练轮数")
    parser.add_argument("--patience", type=int, default=12, help="早停")
    parser.add_argument("--lambda_cl", type=float, default=None, help="与版本一致，CL 为 0.1，noCL 为 0")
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
                        choices=['weibo', 'mr2'],
                        help="weibo=微博数据 | mr2=MR2数据")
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
    parser.add_argument("--save_dir", type=str, default="./checkpoints_3", help="模型保存目录")

    parser.add_argument("--variant", choices=VARIANTS, default="d3")
    args = parser.parse_args(argv)
    expected = VARIANTS[args.variant][1]
    if args.lambda_cl is not None and args.lambda_cl != expected:
        parser.error(f"{args.variant} requires --lambda_cl {expected:g}")
    args.lambda_cl = expected
    return args


if __name__ == "__main__":
    main(parse_args())
