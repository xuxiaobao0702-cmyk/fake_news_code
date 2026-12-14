"""D3 pooling over the non-padding text tokens of a single news item."""
import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("main", "no_prior", "no_norm", "attn", "d3")


def relative_scores(stats):
    """Return within-item standardized TV, Peak and JS and a bounded bias.

    JS uses natural logarithms in D3. Put all columns on the same [0, 1]
    nominal scale before adding the 0.01 standard-deviation floor.
    """
    signals = torch.cat((stats[:, :2], stats[:, 2:3] / math.log(2.0)), dim=-1)
    centered = signals - signals.mean(dim=0, keepdim=True)
    z = centered * torch.rsqrt(centered.square().mean(dim=0, keepdim=True) + 1e-4)
    # Each column can contribute at most 0.5 logit in either direction.
    # A single extreme Peak cannot swamp the other two measurements.
    bias = 0.5 * torch.tanh(z).sum(dim=-1)
    return z, bias


def mean_max(values):
    return torch.cat([values.mean(dim=0), values.max(dim=0).values], dim=-1)


def mean_weighted(values, weights, calibrate=False):
    """Mean and a focus vector. Calibrate only token-to-token variation.

    The same sample-wise scale is used for every token and channel, regardless
    of its attention score. Epsilon avoids division by tiny variances.
    """
    mean = values.mean(dim=0)
    if calibrate:
        centered = values - mean
        scale = torch.sqrt((values.square().mean() + 1e-5) /
                           (centered.square().mean() + 1e-5))
        deviation = (weights - 1.0 / values.shape[0]) @ centered
        focus = mean + scale * deviation
    else:
        focus = weights @ values
    return torch.cat([mean, focus], dim=-1)


class TokenPool(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS or variant == "d3":
            raise ValueError(variant)
        self.variant = variant
        # All four attention models see the same contextual token and D3 statistics.
        self.attention = nn.Sequential(
            nn.Linear(512 + 3, 32), nn.Tanh(), nn.Linear(32, 1, bias=False)
        )

    def forward(self, values, stats, tokens):
        z, bias = relative_scores(stats)
        context = F.layer_norm(tokens, (tokens.size(-1),))
        learned = self.attention(torch.cat([context, z], dim=-1)).squeeze(-1)
        logits = learned + bias if self.variant in ("main", "no_norm") else learned
        weights = logits.softmax(dim=0)
        calibrate = self.variant in ("main", "no_prior")
        return mean_weighted(values, weights, calibrate), weights, learned


def configure_variant(model, variant):
    if variant not in VARIANTS or model.fusion_mode != "tot":
        raise ValueError("These D3 comparisons require --fusion_mode tot and a valid variant.")
    if hasattr(model, "variant"):
        raise RuntimeError("Configure a freshly constructed model only once.")
    model.variant = variant
    if variant == "d3":
        return
    # All original parameters already exist. Restore the CPU random stream
    # so the new initialization does not change shuffling/dropout random draws.
    with torch.random.fork_rng(devices=[]):
        pool = TokenPool(variant)
    model.discrepancy_ran.pool = pool.to(next(model.parameters()).device)


def collect_diagnostic(ran, values, weights, learned):
    """Only called under no_grad after the best checkpoint has been restored."""
    base = ran.readout(mean_max(values))
    effective = weights.square().sum().reciprocal()
    diagnostics = [weights.max(), effective, effective / weights.numel()]
    alternative = raw = None
    if ran.pool.variant == "main":
        ordinary = learned.softmax(dim=0)
        alternative = ran.readout(mean_weighted(values, ordinary, True))
        raw = ran.readout(mean_weighted(values, weights, False))
        diagnostics.append(0.5 * (weights - ordinary).abs().sum())
    ran.capture.append((base, alternative, raw, torch.stack(diagnostics)))


def record_batch(model, et, ev, local, record):
    """Run only the fixed eval classifier for the counterfactual predictions."""
    ran = model.discrepancy_ran
    rows = ran.capture
    del ran.capture
    assert len(rows) == local.shape[0]
    base, ordinary, raw, diagnostics = zip(*rows)

    def predict(features):
        return model.classifier(torch.cat([et, ev, features], -1)).argmax(1).cpu().tolist()

    original = torch.stack(base)
    record["pred_mean_max"].extend(predict(original))
    if ordinary[0] is not None:
        record["pred_no_prior"].extend(predict(torch.stack(ordinary)))
        record["pred_no_norm"].extend(predict(torch.stack(raw)))
    ratios = (local - original).norm(dim=-1) / original.norm(dim=-1).clamp_min(1e-8)
    record["relative_norm"].extend(ratios.cpu().tolist())
    record["pool_diagnostics"].extend(torch.stack(diagnostics).cpu().tolist())
