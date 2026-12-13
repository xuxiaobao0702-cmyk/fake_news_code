"""Verbatim model definitions extracted from the user-uploaded D3 source.

Do not treat old comments as executable configuration. In particular, the
uploaded constructor/CLI default for ot_reg is .1; .002 requires an explicit
argument. No changes are made to these extracted definitions.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import ot
from transformers import ChineseCLIPModel

CHINESE_CLIP_PATH = "/home/xuxiaobao/data/chinese_clip_model"

SOURCE_SHA256 = '38e13c8c318502197d43653e4790a1e7df888d7a951b5ee61032dc501e1edbec'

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
            # 注意这不等于删除代价矩阵 C —— C 仍用于 T=Sinkhorn(C) 和 D 模块里的
            # Σ D·C、max D·C、Σ Q·C 三项统计量。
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

        # OT 正则强度：由 --ot_reg 注入（不再硬编码）。
        # 默认保持 0.1 = 本文件历史结果（Full 模型 0.9329/0.9378/0.9369）用的值，
        # 不加参数时行为与之前完全一致；要跑 OT 重校准就显式传 --ot_reg 0.002。
        # 注意：c_i = Σ(T*cost) 本身依赖 T，reg 变小后 c_i 的分布也会跟着变。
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

