"""Synthetic sensitivity to the explicit score. This is not an accuracy test."""
import numpy as np
import ot
import torch
from torch.nn import functional as F

from pooling import TokenPool, mean_weighted
from train import DiscrepancyRAN, OTKernelProjection


def tokens(n):
    local = F.normalize(torch.randn(n, 512), dim=-1)
    shared = F.normalize(torch.randn(1, 512), dim=-1)
    return F.normalize(local + shared, dim=-1)


def probe(kernel, ran, pool, n):
    t, v = tokens(n), tokens(196)
    tx, vx = kernel(t[None], v[None])
    cost = torch.cdist(tx[0], vx[0])
    cost = cost / (cost.max() + 1e-8)
    plan = ot.bregman.sinkhorn_log(torch.ones(n)/n, torch.ones(196)/196, cost,
                                   reg=.002, numItermax=500, stopThr=1e-3)
    captured = []
    handle = ran.feature_mlp.register_forward_hook(
        lambda layer, x, y: captured.append((x[0], y)))
    try:
        baseline = ran(t, v, plan, cost)
    finally:
        handle.remove()
    stats, values = captured[0]
    _, guided, logits = pool(values, stats, t)
    ordinary = logits.softmax(0)
    def sensitivity(calibrate):
        a = ran.readout(mean_weighted(values, guided, calibrate))
        b = ran.readout(mean_weighted(values, ordinary, calibrate))
        return float((a - b).norm() / baseline.norm().clamp_min(1e-8))
    return [float((guided - ordinary).abs().sum() / 2),
            float(1 / (n * guided.square().sum())), sensitivity(False), sensitivity(True)]


@torch.no_grad()
def main():
    torch.manual_seed(123)
    torch.set_num_threads(1)
    kernel, ran, pool = OTKernelProjection(), DiscrepancyRAN(), TokenPool('main')
    for n in (8, 32, 76):
        rows = [probe(kernel, ran, pool, n) for _ in range(10)]
        tv, effective, raw, adjusted = np.median(rows, axis=0)
        print(f'n={n:2d}  weight TV={tv:.4f}  effective fraction={effective:.4f}'
              f'  raw sensitivity={raw:.4%}  calibrated sensitivity={adjusted:.4%}')
    print('Random input and initial weights only. A larger response can amplify noise too.')


if __name__ == '__main__':
    main()
