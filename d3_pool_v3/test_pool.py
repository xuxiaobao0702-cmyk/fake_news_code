"""Small CPU checks of the operator and its single-factor controls. Torch only."""
import torch
from torch import nn
from pooling import VARIANTS, configure_variant, mean_max, relative_scores


def make(name):
    model = nn.Module()
    model.fusion_mode = 'tot'
    model.discrepancy_ran = nn.Linear(32, 32)
    before = torch.random.get_rng_state()
    configure_variant(model, name)
    assert torch.equal(before, torch.random.get_rng_state())
    return model.discrepancy_ran.pool


def main():
    torch.set_num_threads(1)
    pools = {}
    for name in VARIANTS:
        if name != 'd3':
            torch.manual_seed(123)
            pools[name] = make(name)
    reference = pools['main'].state_dict()
    for pool in pools.values():
        state = pool.state_dict()
        assert reference.keys() == state.keys()
        assert all(torch.equal(reference[n], state[n]) for n in reference)
    print('PASS: matched initial state and RNG, extra trainable parameters per attention model',
          sum(p.numel() for p in pools['main'].parameters()))
    for length in (1, 2, 32, 76):
        for kind in ('random', 'flat', 'tiny', 'outlier'):
            x = torch.randn(length, 32)
            scores = torch.rand(length, 4)
            tokens = torch.randn(length, 512, requires_grad=True)
            if kind != 'random':
                scores.fill_(0.5)
                x.fill_(0.125)
                if kind == 'tiny':
                    scores[0,0] += 1e-6
                    x[0,0] += 1e-7
                if kind == 'outlier':
                    scores[0,1] = 1.0
                    x[0,0] = 1.0
            x.requires_grad_()
            scores.requires_grad_()
            y = {n: m(x, scores, tokens) for n,m in pools.items()}
            assert torch.equal(y['main'][1],y['no_norm'][1])
            assert torch.equal(y['attn'][1],y['no_prior'][1])
            assert all(torch.equal(r[2], y['main'][2]) for r in y.values())
            assert torch.allclose(y['attn'][0][32:], y['attn'][1] @ x)
            assert torch.allclose(y['main'][0][:32], x.mean(0))
            if length == 1 or kind == 'flat':
                assert torch.allclose(y['main'][0],mean_max(x))
            if kind == 'tiny':
                assert relative_scores(scores)[1].abs().max().item() < .001
            if kind == 'outlier':
                assert relative_scores(scores)[1].abs().max().item() <= .5
            order=torch.randperm(length)
            for n, (out,weights,_) in y.items():
                assert torch.isfinite(out).all() and (weights >= 0).all()
                assert torch.allclose(weights.sum(),torch.tensor(1.))
                shuffled=pools[n](x[order],scores[order],tokens[order])[0]
                assert torch.allclose(out,shuffled,atol=2e-6)
            sum(out.square().sum() for out,_,_ in y.values()).backward()
            assert all(torch.isfinite(v.grad).all() for v in (scores,x,tokens))
    print('PASS: single-factor controls, joint permutation, singletons, ties, tiny changes, isolated Peak and gradients.')
    a = torch.tensor([0.,.25,.75,1.])[:,None].expand(-1,32)
    b = torch.tensor([0.,.5,.5,1.])[:,None].expand(-1,32)
    assert torch.equal(mean_max(a),mean_max(b))
    t = torch.zeros(4,512)
    def result(x):
        return pools['main'](x, x[:,:4], t)[0]
    assert not torch.allclose(result(a),result(b))
    print('PASS: constructed sets with equal Mean + Max and distinct interior values can be distinguished.')
    print('Operator checks only. No real labels or training scores.')


if __name__=='__main__':
    main()
