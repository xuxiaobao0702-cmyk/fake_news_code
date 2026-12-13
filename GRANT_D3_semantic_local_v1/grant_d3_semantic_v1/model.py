"""Local-branch replacement on the user's actual D3 backbone.

The original model definitions live verbatim in d3_reference.py. The global
double encoder forwards, random trainable image projection, LoRA definitions,
landmarks, POT solver and trainable contrastive temperature are retained. The
shared default correction masks PAD keys in image-to-text attention; set
legacy_padding=True to reproduce the uploaded global forward exactly.
"""
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import d3_reference as reference
from local_evidence import LocalEvidenceHead


VARIANTS = ("main", "no_ot", "no_context", "no_compare", "mean_pool",
            "no_local", "plain_local", "d3_stats")


@dataclass
class ModelConfig:
    clip_path: str = "/home/xuxiaobao/data/chinese_clip_model"
    variant: str = "main"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    ot_reg: float = 0.1
    ot_max_iter: int = 500
    ot_tol: float = 1e-3
    ot_checkpoint: bool = True
    local_dim: int = 64
    local_out: int = 32
    window_size: int = 3
    prior_mix: float = 0.1
    match_tau: float = 0.07
    dropout: float = 0.1
    image_projection: str = "legacy"
    legacy_padding: bool = False


class GRANTSemanticModel(reference.StableCLIPModel):
    def __init__(self, config: ModelConfig, clip=None):
        if config.variant not in VARIANTS:
            raise ValueError("Unknown variant: " + config.variant)
        if config.lora_rank < 1 or config.lora_alpha != 16:
            raise ValueError("Faithful D3 requires a positive LoRA rank and lora_alpha=16")
        if config.local_out != 32:
            raise ValueError("D3's unchanged classifier requires local_out=32")
        if config.image_projection != "legacy":
            raise ValueError("This D3 migration retains its original trainable image_proj")
        if config.ot_reg <= 0 or config.ot_max_iter < 1 or config.ot_tol <= 0:
            raise ValueError("Invalid POT configuration")
        # Dependency injection only: the reference constructor and its random
        # initialization order are unchanged. Construction is single-process.
        with ExitStack() as stack:
            stack.enter_context(patch.object(reference, "CHINESE_CLIP_PATH", config.clip_path))
            if clip is not None:
                stack.enter_context(patch.object(reference.ChineseCLIPModel,
                                                 "from_pretrained", return_value=clip))
            super().__init__(num_classes=2, fusion_mode="tot", lora_rank=config.lora_rank)
        self.config = config
        self.ot_reg = config.ot_reg
        self.disc_tau = config.match_tau
        self.discrepancy_ran.tau = config.match_tau
        # Add the new head AFTER the entire reference constructor. Existing
        # global/classifier weights therefore keep the reference initialization.
        self.local_head = LocalEvidenceHead(
            dim=512, hidden=config.local_dim, out_dim=32,
            window_size=config.window_size, prior_mix=config.prior_mix,
            match_tau=config.match_tau, dropout=config.dropout)
        inactive = [self.consistency]  # Unused in the source tot path as well.
        if config.variant == "d3_stats":
            inactive.append(self.local_head)
        else:
            inactive.append(self.discrepancy_ran)
        if config.variant in ("no_ot", "plain_local", "no_local"):
            inactive.append(self.ot_kernel)
        if config.variant == "no_local":
            inactive.append(self.local_head)
        if config.variant in ("mean_pool", "plain_local"):
            inactive.extend((self.local_head.mil_u, self.local_head.mil_v,
                             self.local_head.mil_w))
        for module in inactive:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.last_ot_diagnostics = {}

    def _transport(self, cost):
        """Original per-sample POT call and stopping rule, optionally checkpointed."""
        a = torch.ones(cost.size(0), device=cost.device) / cost.size(0)
        b = torch.ones(cost.size(1), device=cost.device) / cost.size(1)

        def solve(current_cost):
            plan, info = reference.ot.bregman.sinkhorn_log(
                a, b, current_cost, reg=self.ot_reg,
                numItermax=self.config.ot_max_iter, stopThr=self.config.ot_tol,
                log=True, warn=False)
            # POT's recorded error determines its convergence; abs/relative
            # marginals below are supplementary diagnostics, not a new rule.
            errors = info.get("err", [])
            last_error = (torch.as_tensor(errors[-1], device=current_cost.device).detach()
                          if errors else current_cost.new_tensor(float("inf")))
            iteration = current_cost.new_tensor(int(info.get("niter", -1)) + 1)
            return plan.float(), last_error, iteration

        if self.config.ot_checkpoint and torch.is_grad_enabled() and cost.requires_grad:
            plan, pot_error, iteration = checkpoint(
                solve, cost, use_reentrant=False, preserve_rng_state=False)
        else:
            plan, pot_error, iteration = solve(cost)
        if not bool(torch.isfinite(plan).all()):
            raise FloatingPointError("POT returned a non-finite transport plan")
        with torch.no_grad():
            row_error = (plan.sum(-1) - a).abs()
            col_error = (plan.sum(-2) - b).abs()
            converged = bool(pot_error <= self.config.ot_tol)
            diag = {
                "ot_iterations": int(iteration.item()),
                "ot_pot_error": float(pot_error),
                "ot_marginal_error": max(float(row_error.max()), float(col_error.max())),
                "ot_relative_row_error": float((row_error / a).max()),
                "ot_relative_col_error": float((col_error / b).max()),
                "ot_unconverged": int(not converged),
            }
        if not converged:
            warnings.warn(
                "POT did not meet its stopThr: error={:.6g}, tol={:.6g}, "
                "iterations={}. Epsilon was not changed.".format(
                    diag["ot_pot_error"], self.config.ot_tol, diag["ot_iterations"]),
                RuntimeWarning, stacklevel=2)
        return plan, diag

    def forward(self, text_input, image_input, return_diagnostics=False):
        # Preserve D3's first encoder pass for global CLIP features.
        text_feat = self.clip.get_text_features(**text_input)
        image_feat = self.clip.get_image_features(**image_input)
        ht, hv = F.normalize(text_feat, dim=-1), F.normalize(image_feat, dim=-1)
        # Preserve D3's second encoder pass for token/patch content. In training
        # this is not equivalent to reusing the first pass's dropout realization.
        text_model_inputs = {"input_ids": text_input["input_ids"],
                             "attention_mask": text_input["attention_mask"]}
        if "token_type_ids" in text_input:
            text_model_inputs["token_type_ids"] = text_input["token_type_ids"]
        text_outputs = self.clip.text_model(**text_model_inputs)
        image_outputs = self.clip.vision_model(pixel_values=image_input["pixel_values"])
        text_tokens = F.normalize(self.clip.text_projection(
            text_outputs.last_hidden_state[:, 1:, :]), dim=-1)
        image_tokens = F.normalize(self.image_proj(
            image_outputs.last_hidden_state[:, 1:, :]), dim=-1)
        mask_t = text_input["attention_mask"][:, 1:].bool()
        if not bool(mask_t.any(-1).all()):
            raise ValueError("Every sample needs a valid text token after CLS")

        et_local, ev_local = [], []
        for index in range(text_tokens.size(0)):
            t_i = text_tokens[index].unsqueeze(0)
            v_i = image_tokens[index].unsqueeze(0)
            htv, _ = self.attention(t_i, v_i, v_i)
            key_mask = None if self.config.legacy_padding else ~mask_t[index:index+1]
            hvt, _ = self.attention(v_i, t_i, t_i, key_padding_mask=key_mask)
            m_i = mask_t[index].float().unsqueeze(0).unsqueeze(-1)
            et_local.append((((t_i + htv) * m_i).sum(1) /
                             m_i.sum().clamp(min=1)).squeeze(0))
            ev_local.append((v_i + hvt).mean(1).squeeze(0))
        et = F.normalize(self.norm_text(ht + torch.stack(et_local)), p=2, dim=-1)
        ev = F.normalize(self.norm_image(hv + torch.stack(ev_local)), p=2, dim=-1)
        t_aug = F.normalize(text_tokens + et.unsqueeze(1), dim=-1)
        v_aug = F.normalize(image_tokens + ev.unsqueeze(1), dim=-1)
        variant = self.config.variant
        need_ot = variant not in ("no_ot", "plain_local", "no_local")
        local_features, transport_diagnostics, local_diagnostics = [], [], []
        patch_size = self.clip.config.vision_config.patch_size
        ph, pw = patch_size if isinstance(patch_size, (list, tuple)) else (patch_size, patch_size)
        height, width = image_input["pixel_values"].shape[-2:]
        grid = (height // ph, width // pw)
        for index in range(text_tokens.size(0)):
            valid = mask_t[index]
            t_i, v_i = t_aug[index][valid], v_aug[index]
            plan, cost, q = None, None, None
            if need_ot:
                # Keep the original per-sample RKHS, Euclidean cost and
                # detached per-sample max normalization.
                with torch.autocast(device_type=t_i.device.type, enabled=False):
                    tr, vr = self.ot_kernel(t_i.float().unsqueeze(0), v_i.float().unsqueeze(0))
                    cost = torch.cdist(tr[0].float(), vr[0].float(), p=2)
                    cost = cost / (cost.max().detach() + 1e-8)
                    plan, diag = self._transport(cost)
                    q = plan / (plan.sum(-1, keepdim=True) + 1e-8)
                transport_diagnostics.append(diag)
            if variant == "no_local":
                local = et.new_zeros(32)
            elif variant == "d3_stats":
                # Exact uploaded D3 head: augmented inputs, [TV,peak,JS,0],
                # 4->64->32 MLP and the original mean/max/readout.
                local = self.discrepancy_ran(t_i, v_i, plan, cost)
            else:
                # New local branch reads PRE-cross-attention content. The mask
                # uses exactly the same token subset/order as the OT rows.
                raw_t = text_tokens[index][valid].unsqueeze(0)
                raw_v = image_tokens[index:index+1]
                all_valid = torch.ones(1, raw_t.size(1), device=raw_t.device, dtype=torch.bool)
                local_batch, head_diag = self.local_head(
                    raw_t, raw_v, None if q is None else q.unsqueeze(0), all_valid, grid,
                    use_ot=need_ot,
                    use_context=variant not in ("no_context", "plain_local"),
                    use_compare=variant != "no_compare",
                    use_mil=variant not in ("mean_pool", "plain_local"),
                    return_diagnostics=return_diagnostics)
                local = local_batch.squeeze(0)
                if return_diagnostics:
                    head_diag["text_positions"] = valid.nonzero(as_tuple=False).flatten().detach()
                    local_diagnostics.append(head_diag)
            local_features.append(local)
        local = torch.stack(local_features)
        self.last_ot_diagnostics = {}
        if transport_diagnostics:
            keys = ("ot_iterations", "ot_pot_error", "ot_marginal_error",
                    "ot_relative_row_error", "ot_relative_col_error")
            self.last_ot_diagnostics = {
                key: max(item[key] for item in transport_diagnostics) for key in keys}
            self.last_ot_diagnostics["ot_mean_iterations"] = sum(
                item["ot_iterations"] for item in transport_diagnostics) / len(transport_diagnostics)
            self.last_ot_diagnostics["ot_unconverged"] = sum(
                item["ot_unconverged"] for item in transport_diagnostics)
        logits = self.classifier(torch.cat([et, ev, local.to(et.dtype)], dim=-1))
        output = {"logits": logits, "global_text": et, "global_image": ev,
                  "local": local, "temperature": self.temperature}
        if return_diagnostics:
            output["diagnostics"] = dict(self.last_ot_diagnostics)
            output["diagnostics"].update({
                "local_norm": float(local.detach().float().norm(dim=-1).mean()),
                "legacy_padding": self.config.legacy_padding,
                "local_samples": local_diagnostics})
        return output
