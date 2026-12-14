"""Per-token interaction with the image content redistributed by transport."""
import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("main", "d3", "unsigned", "plain", "capacity", "ot_stats",
            "no_landmark", "row_ot")


def norm(x):
    return F.layer_norm(x, (x.size(-1),), eps=1e-5)


def ot_features(q, cost):
    """New cost/statistics comparator. No direct P or Q-P in these statistics."""
    mean_cost = (q * cost).sum(-1, keepdim=True)
    peak = q.max(-1, keepdim=True).values
    entropy = -(q * (q + 1e-8).log()).sum(-1, keepdim=True)
    entropy = entropy / max(1., math.log(q.shape[-1]))
    return torch.cat([mean_cost, peak, entropy, torch.zeros_like(peak)], -1)


class LocalEvidence(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        if variant == "capacity":
            # A real width increase, without repeated feature columns.
            self.encode = nn.Sequential(nn.Linear(3, 628), nn.GELU(), nn.Linear(628, 32))
        else:
            self.proj = nn.Linear(512, 32, bias=False)
            self.encode = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32))
        self.readout = nn.Linear(64, 32, bias=False)
        nn.init.zeros_(self.readout.weight)

    def features(self, t, v, q, p, stats):
        if self.variant == "capacity":
            return stats[:, :3]
        # The shared projection is applied before aggregation. Preserve correspondence
        # by multiplying each token with its own region response before pooling.
        tx, vx = norm(self.proj(t)), norm(self.proj(v))
        first = norm(p @ vx)
        if self.variant in ("plain", "ot_stats"):
            second = norm(q @ vx)
        else:
            # Shared context plus a directional correction. The abs control changes
            # exactly one operator. TV attenuates unreliable near-zero contrasts.
            r = q - p
            if self.variant == "unsigned":
                r = r.abs()
            second = stats[:, :1] * norm(r @ vx)
        return torch.cat((tx * first, tx * second), dim=-1)

    def pooled(self, t, v, q, p, stats):
        z = self.encode(self.features(t, v, q, p, stats))
        # Separate scale normalization keeps the maximum from dominating the mean.
        return torch.cat((norm(z.mean(0)), norm(z.max(0).values)), dim=-1)

    def forward(self, t, v, q, p, stats):
        return self.readout(self.pooled(t, v, q, p, stats))


def configure_variant(model, variant):
    if variant not in VARIANTS or model.fusion_mode != "tot":
        raise ValueError("Use a supported variant with --fusion_mode tot")
    if hasattr(model, "variant"):
        raise RuntimeError("Configure a fresh model only once")
    model.variant = variant
    ran = model.discrepancy_ran
    ran.variant = variant
    if variant == "d3":
        return
    # Install after initialising the original classifier. The additional CPU
    # initialisation cannot shift shuffling, dropout or original parameter draws.
    with torch.random.fork_rng(devices=[]):
        branch = LocalEvidence(variant)
    ran.evidence = branch.to(next(ran.parameters()).device)
