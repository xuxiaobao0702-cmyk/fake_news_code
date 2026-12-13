"""Lightweight local evidence head. No detector, OCR or additional labels.

Adapted ideas (not reproductions): SCAN (ECCV 2018), ESIM (ACL 2017),
gated attention MIL (ICML 2018). The OT prior and whole-window adaptation
are an experimental design, not a claim of established novelty/effectiveness.
"""
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def centered_mean(x: torch.Tensor, grid: Tuple[int, int], window: int) -> torch.Tensor:
    """[B,M,D] -> [B,M,D]; one intact clipped window per grid center.

    Border windows average only existing cells. The returned window is a
    single node; it is never split back into patches downstream.
    """
    h, w = grid
    if h * w != x.shape[1]:
        raise ValueError("Visual token count does not match the supplied grid.")
    if window < 1 or window % 2 != 1:
        raise ValueError("window must be a positive odd integer")
    if window == 1:
        return x
    z = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], h, w)
    z = F.avg_pool2d(z, window, stride=1, padding=window // 2,
                     count_include_pad=False)
    return z.flatten(2).transpose(1, 2)


def window_prior(q: torch.Tensor, grid: Tuple[int, int], window: int) -> torch.Tensor:
    """Average OT density over each window, then normalize over windows.

    Overlapping window priors are NOT themselves a balanced transport plan.
    Mean density avoids automatically favoring larger interior windows.
    """
    b, n, m = q.shape
    q_regions = centered_mean(q.reshape(b * n, m, 1), grid, window)
    q_regions = q_regions.reshape(b, n, m)
    return q_regions / q_regions.sum(-1, keepdim=True).clamp_min(1e-12)


class LocalEvidenceHead(nn.Module):
    def __init__(self, dim=512, hidden=64, out_dim=32, window_size=3,
                 prior_mix=0.1, match_tau=0.07, dropout=0.1):
        super().__init__()
        if not 0 < prior_mix <= 1:
            raise ValueError("prior_mix must be in (0,1]")
        if match_tau <= 0:
            raise ValueError("match_tau must be positive")
        self.window_size = window_size
        self.prior_mix = prior_mix
        self.match_tau = match_tau
        self.out_dim = out_dim
        # A shared map reduces modality-specific parameters. The legacy visual
        # projection still has to learn alignment; sharing does not ensure it.
        self.project = nn.Linear(dim, hidden)
        self.project_norm = nn.LayerNorm(hidden)
        self.inference = nn.Sequential(
            nn.Linear(hidden * 4, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.LayerNorm(hidden))
        self.mil_v = nn.Linear(hidden, hidden)
        self.mil_u = nn.Linear(hidden, hidden)
        self.mil_w = nn.Linear(hidden, 1, bias=False)
        self.readout = nn.Sequential(nn.Linear(hidden * 2, out_dim),
                                     nn.LayerNorm(out_dim))

    def forward(self, text, visual, q, text_mask, grid,
                use_ot=True, use_context=True, use_compare=True,
                use_mil=True, return_diagnostics=False):
        # text/visual are pre cross-attention content; q is token x patch.
        text_mask = text_mask.bool()
        if text.ndim != 3 or visual.ndim != 3:
            raise ValueError("Expected batched token tensors")
        if not bool(text_mask.any(-1).all()):
            raise ValueError("Each sample needs at least one valid text token")
        if q is not None and q.shape != (text.shape[0], text.shape[1], visual.shape[1]):
            raise ValueError("q must align exactly with the input token/patch order")
        k = self.window_size if use_context else 1
        regions = centered_mean(visual, grid, k)
        # Keep pooling of content distinct from pooling of alignment weights.
        t = self.project_norm(self.project(text))
        v = self.project_norm(self.project(regions))
        scores = torch.matmul(F.normalize(t.float(), dim=-1),
                              F.normalize(v.float(), dim=-1).transpose(1, 2))
        scores = scores / self.match_tau
        if use_ot:
            if q is None:
                raise ValueError("OT guidance requested without a transport plan")
            p = window_prior(q.float(), grid, k)
            prior = (1 - self.prior_mix) * p + self.prior_mix / p.shape[-1]
            scores = scores + prior.clamp_min(1e-12).log()
        else:
            # Uniform log prior is constant and cancels in the softmax.
            prior = torch.full_like(scores, 1.0 / scores.shape[-1])
        attn = scores.softmax(-1)
        attn = attn * text_mask.unsqueeze(-1)
        evidence = torch.matmul(attn.to(v.dtype), v)
        if use_compare:
            diff, product = (t - evidence).abs(), t * evidence
        else:
            # Same shape/parameters. This removes EXPLICIT interactions only;
            # an MLP receiving both inputs can still learn comparisons.
            diff, product = torch.zeros_like(t), torch.zeros_like(t)
        r = self.inference(torch.cat([t, evidence, diff, product], dim=-1))
        if use_mil:
            score = self.mil_w(torch.tanh(self.mil_v(r)) *
                               torch.sigmoid(self.mil_u(r))).squeeze(-1).float()
            score = score.masked_fill(~text_mask, float("-inf"))
            alpha = score.softmax(-1)
        else:
            alpha = text_mask.float() / text_mask.sum(-1, keepdim=True)
        pooled = (r * alpha.unsqueeze(-1).to(r.dtype)).sum(1)
        maximum = r.masked_fill(~text_mask.unsqueeze(-1), float("-inf")).max(1).values
        out = self.readout(torch.cat([pooled, maximum], dim=-1))
        diagnostics = {}
        if return_diagnostics:
            diagnostics = {"attention": attn.detach(), "mil_weights": alpha.detach(),
                           "window_prior": prior.detach(), "window_size": k}
        return out, diagnostics
