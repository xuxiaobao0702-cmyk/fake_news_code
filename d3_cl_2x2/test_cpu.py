"""CPU integration check. Pretrained loading is replaced with a random tiny model.

Run with the original training dependencies (including POT) and no dataset:
    python test_model.py
This checks a small, random Chinese-CLIP, never accuracy or pretrained weights.
"""
import io
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import ChineseCLIPConfig, ChineseCLIPModel

import original_d3
import train


def tiny_clip(*args, **kwargs):
    config = ChineseCLIPConfig(
        text_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4,
            max_position_embeddings=16, pad_token_id=0,
        ),
        vision_config=dict(
            image_size=16, patch_size=8, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4,
        ),
        projection_dim=512,
    )
    return ChineseCLIPModel(config)


def build(module, variant=None):
    module.set_seed(123)
    with patch.object(module.ChineseCLIPModel, 'from_pretrained', side_effect=tiny_clip):
        model = module.StableCLIPModel(fusion_mode='tot', lora_rank=8).cpu()
    if variant is not None:
        train.configure_variant(model, variant)
    model.ot_reg = 0.002
    return model


def batch():
    ids = torch.tensor([[1, 7, 8, 2, 0, 0], [1, 9, 4, 5, 2, 0],
                        [1, 3, 6, 4, 9, 2], [1, 6, 2, 0, 0, 0]])
    images = torch.randn(4, 3, 16, 16, generator=torch.Generator().manual_seed(91))
    return ({'input_ids': ids, 'attention_mask': ids.ne(0).long()},
            {'pixel_values': images}, torch.tensor([1, 0, 0, 1]))


def optimizer(model):
    # One nonzero AdamW step; no warmup, so a zero-LR first step cannot mask a mismatch.
    groups = [[], []]
    for name, param in model.named_parameters():
        if param.requires_grad:
            groups[int('lora' in name)].append(param)
    return torch.optim.AdamW([{'params': groups[0], 'lr': 1e-5},
                              {'params': groups[1], 'lr': 2e-5}], weight_decay=0.01)


class OneBatch(list):
    dataset = range(4)


def step(module, model, data, weight):
    from contextlib import nullcontext
    from unittest.mock import Mock
    opt = optimizer(model)
    calls = []
    def capture(m, inputs, output):
        calls.append(tuple(t.detach().clone() if t is not None else t for t in output))
    handle = model.register_forward_hook(capture)
    mock = (patch.object(module.ot.bregman, 'sinkhorn_log',
                         side_effect=AssertionError("Unexpected OT in the global condition"))
            if not hasattr(model, 'ot_kernel') else nullcontext())
    torch.manual_seed(555)
    initial_temperature = model.temperature.detach().clone()
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    with mock:
        loss, _, _ = module.train_one_epoch(model, OneBatch([data]), opt, Mock(), criterion,
                                            'cpu', weight, 1)
    handle.remove()
    logits, et, ev, local = calls[0]
    expected = criterion(logits, data[2])
    if weight:
        expected += weight * F.cross_entropy(et @ ev.T / initial_temperature, torch.arange(4))
    assert abs(expected.item()-loss) < 1e-6
    grads = {k: p.grad for k,p in model.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(g).all() for g in grads.values())
    assert ('temperature' in grads) == bool(weight)
    if weight:
        assert grads['temperature'].abs().sum() > 0
    assert any('lora_b' in n and g.abs().sum() > 0 for n,g in grads.items())
    assert grads['attention.in_proj_weight'].abs().sum() > 0
    assert grads['classifier.0.weight'].abs().sum() > 0
    if local is not None:
        assert grads['ot_kernel.landmarks'].abs().sum() > 0
        assert grads['ot_kernel.scale'].abs().sum() > 0
    return calls[0], grads


def same(a, b):
    assert a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), name


def checks():
    data = batch()
    original = build(original_d3)
    rng = torch.random.get_rng_state().clone()
    initial = {k: p.detach().clone() for k,p in original.state_dict().items()}
    reference, ref_grads = step(original_d3, original, data, .1)
    for name in ('d3', 'd3_nocl', 'global', 'global_nocl'):
        model = build(train, name)
        assert torch.equal(rng, torch.random.get_rng_state())
        local = name.startswith('d3')
        weight = 0.0 if name.endswith('_nocl') else .1
        assert train.parse_args(['--variant',name]).lambda_cl == weight
        assert model.local_enabled == local
        assert model.temperature.requires_grad == bool(weight)
        if local:
            same(initial, model.state_dict())
        else:
            assert not hasattr(model,'ot_kernel') and not hasattr(model,'discrepancy_ran')
            expected = {k:v for k,v in initial.items()
                        if not k.startswith(('ot_kernel.', 'discrepancy_ran.'))}
            expected['classifier.0.weight'] = expected['classifier.0.weight'][:, :1024]
            same(expected, model.state_dict())
        outputs, grads = step(train, model, data, weight)
        assert (outputs[3] is not None) == local
        assert torch.equal(reference[1], outputs[1]) and torch.equal(reference[2], outputs[2])
        if local:
            assert all(torch.equal(a,b) for a,b in zip(reference,outputs))
        elif name == 'global':
            global_logits = outputs[0].clone()
        else:
            assert torch.equal(global_logits,outputs[0])
        if name == 'd3':
            same(ref_grads, grads)
            same(original.state_dict(), model.state_dict())
        model.eval()
        with torch.no_grad():
            after = model(*data[:2])[0]
            assert torch.isfinite(after).all()
            restored = build(train,name)
            restored.load_state_dict(model.state_dict(),strict=True)
            restored.eval()
            assert torch.equal(after,restored(*data[:2])[0])
        del grads,model,restored


if __name__ == "__main__":
    from contextlib import redirect_stdout
    torch.set_num_threads(1)
    with redirect_stdout(io.StringIO()):
        checks()
    print("PASS: original D3 matches logits, gradients and AdamW step exactly.")
    print("PASS: matched global weights, RNG, retained cross-attention and LoRA, no OT in global runs.")
    print("PASS: four losses, temperature gradients, POT gradients and strict state reload.")
    print("Random small Chinese-CLIP on CPU only. No real training or measured accuracy.")
