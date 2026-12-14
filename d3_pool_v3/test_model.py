"""CPU integration check. Only pretrained weight loading is replaced.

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


def backward(model, opt, data, seed):
    model.train()
    opt.zero_grad(set_to_none=True)
    torch.manual_seed(seed)  # Match dropout masks in separate forward passes.
    text, images, labels = data
    logits, et, ev, local = model(text, images)
    ce = F.cross_entropy(logits, labels, label_smoothing=0.1)
    cl = F.cross_entropy(et @ ev.T / model.temperature, torch.arange(labels.numel()))
    loss = ce + 0.1 * cl
    assert torch.isfinite(loss)
    loss.backward()
    grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    for name, grad in grads.items():
        assert torch.isfinite(grad).all(), name
    for name in ('ot_kernel.landmarks', 'ot_kernel.scale', 'classifier.0.weight'):
        assert grads[name].abs().sum() > 0, name
    assert any('lora_b' in n and g.abs().sum() > 0 for n, g in grads.items())
    return logits.detach(), local.detach(), grads


def identical(a, b):
    assert a.keys() == b.keys(), a.keys() ^ b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), name


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    return model(*data[:2])[0]


def main():
    torch.set_num_threads(1)
    data = batch()
    original = build(original_d3)
    d3 = build(train, 'd3')
    identical(original.state_dict(), d3.state_dict())
    original_names = set(dict(original.named_parameters()))
    opt_a, opt_b = optimizer(original), optimizer(d3)
    old_weight = d3.classifier[0].weight.detach().clone()
    a, local_a, grad_a = backward(original, opt_a, data, 401)
    b, local_b, grad_b = backward(d3, opt_b, data, 401)
    assert torch.equal(a, b) and torch.equal(local_a, local_b)
    identical(grad_a, grad_b)
    opt_a.step()
    opt_b.step()
    assert not torch.equal(old_weight, d3.classifier[0].weight)
    identical(original.state_dict(), d3.state_dict())
    assert torch.equal(evaluate(original, data), evaluate(d3, data))
    print('PASS: strict D3 = source (initial state, logits, local features, gradients, '
          'AdamW update, eval logits).')
    del original, d3, opt_a, opt_b, grad_a, grad_b

    model = build(train, 'main')
    added = {n: p for n, p in model.named_parameters() if n not in original_names}
    assert added, 'No extra branch parameters'
    initial = {n: p.detach().clone() for n, p in added.items()}
    opt = optimizer(model)
    active = set()
    for seed in (401, 402):
        _, _, grads = backward(model, opt, data, seed)
        active.update(n for n in added if n in grads and grads[n].abs().sum() > 0)
        opt.step()
    assert active and any(not torch.equal(initial[n], added[n]) for n in active)
    reference = evaluate(model, data)
    assert torch.isfinite(reference).all()
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = build(train, 'main')
    restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True),
                             strict=True)
    assert torch.equal(reference, evaluate(restored, data))
    print(f'PASS: main, real POT backward, nonzero landmark/LoRA and '
          f'{len(active)}/{len(added)} new parameter tensor gradients, exact reload logits.')
    print('Synthetic CPU check only. No pretrained weights or real news samples.')


if __name__ == '__main__':
    main()
