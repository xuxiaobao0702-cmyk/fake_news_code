"""Controlled information test, not a fake news benchmark. Requires only torch."""
import torch
from torch.nn import functional as F
from local_relation import LocalEvidence


def stats(q, p):
    d, m = (q - p).abs(), (q + p) / 2
    js = 0.5 * (q * (q.log() - m.log()) + p * (p.log() - m.log())).sum(-1)
    return torch.stack((d.sum(-1) / 2, d.max(-1).values, js, torch.zeros_like(js)), -1)


def main():
    torch.set_num_threads(1)
    # Text vectors are orthogonal to both image vectors, making P uniform.
    # The plans exchange the patch assignment without changing either marginal.
    t, v = torch.eye(512)[:2], torch.eye(512)[2:4]
    p = (t @ v.T / .07).softmax(-1)
    q1 = torch.tensor([[.875, .125], [.125, .875]])
    q2 = q1.flip(1)
    s1, s2 = stats(q1, p), stats(q2, p)
    assert torch.equal(s1, s2)
    for name in ('main', 'unsigned', 'plain', 'capacity'):
        torch.manual_seed(123)
        branch = LocalEvidence(name)
        features = [branch.pooled(t, v, q, p, s) for q, s in ((q1, s1), (q2, s2))]
        diff = (features[0] - features[1]).norm().item()
        if name in ('main', 'plain'):
            assert diff > 1e-4
        else:
            assert diff == 0
        assert torch.allclose(branch.pooled(t, v.flip(0), q2, p, s1), features[0], atol=1e-6)
        assert torch.equal(branch(t, v, q1, p, s1), torch.zeros(32))
        # One shared training step on a synthetic target, then compare outputs.
        opt = torch.optim.AdamW(branch.parameters(), lr=1e-5, weight_decay=.01)
        target = torch.linspace(-1., 1., 32)
        F.mse_loss(branch(t, v, q1, p, s1), target).backward()
        opt.step()
        separation = (branch(t,v,q1,p,s1) - branch(t,v,q2,p,s2)).norm().item()
        assert (separation > 0) == (name in ('main', 'plain'))
        print(f'{name:9} params={sum(x.numel() for x in branch.parameters())} '
              f'pooled_distance={diff:.6g} after_one_step={separation:.6g}')
        if name in ('main', 'unsigned'):
            eq = branch.features(t, v, p, p, stats(p,p))
            assert torch.isfinite(eq).all() and eq[:, 32:].count_nonzero() == 0
    print('PASS: equal TV/Peak/JS; signed and ordinary Q/P both detect reassignment.')
    print('Only a mechanism check. Distances are not accuracy gains.')


if __name__ == '__main__':
    main()
