"""Smoke test for all variants and the Weibo train/selection/reload pipeline.

Uses tiny, synthetic data and random weights. Never opens the real dataset.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

import train
from test_model import tiny_clip, build, batch, optimizer


def variants():
    data = batch()
    for name in train.VARIANTS:
        with contextlib.redirect_stdout(io.StringIO()):
            model = build(train, name)
            model.train()
            opt = optimizer(model)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                logits = model(*data[:2])[0]
                assert torch.isfinite(logits).all()
                F.cross_entropy(logits, data[2], label_smoothing=.1).backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                assert model.ot_kernel.landmarks.grad is not None and model.ot_kernel.landmarks.grad.abs().sum() > 0
                opt.step()
            if name != 'd3':
                assert all(p.grad is not None and p.grad.abs().sum() > 0
                           for p in model.discrepancy_ran.pool.parameters()), name
            record = dict(pred_mean_max=[], pred_no_prior=[], pred_no_norm=[], relative_norm=[], pool_diagnostics=[])
            train.validate(model, [data], 'cpu', record)
            assert record['labels'] == data[2].tolist()
            assert len(record['preds']) == len(data[2])
            if name != 'd3':
                assert len(record['pred_mean_max']) == len(data[2])
                assert max(record['relative_norm']) > 0
                assert len(record['pool_diagnostics']) == len(data[2])
                assert not hasattr(model.discrepancy_ran, 'capture')
            if name == 'main':
                for mode in ('no_prior', 'no_norm'):
                    model.discrepancy_ran.pool.variant = mode
                    with torch.no_grad():
                        alternate = model(*data[:2])[0].argmax(1).tolist()
                    assert alternate == record['pred_' + mode]
            if name != 'd3':
                del model.discrepancy_ran.pool
                with torch.no_grad():
                    switched = model(*data[:2])[0].argmax(1).tolist()
                assert switched == record['pred_mean_max']
        print('PASS: forward, backward and final diagnostics', name)


class Processor:
    def __call__(self, text=None, images=None, **kwargs):
        if text is not None:
            ids = torch.tensor([[1, 2 + int(t), 6, 2] for t in text])
            return {'input_ids': ids, 'attention_mask': ids.ne(0).long()}
        assert all(img.size == (224, 224) for img in images)
        return {'pixel_values': torch.ones(len(images), 3, 16, 16)}


def protocol(tmp):
    opened, csvs, epochs = [], [], []
    def frame(path):
        csvs.append(Path(path).name)
        label = int('nonrumor' not in path)
        offset = 10 if 'test_' in path else 0
        return pd.DataFrame({'clean_text': [str(offset + 2 * label + i) for i in range(2)],
                             'img_path': [None, 'Null'], 'label': [label, label]})

    def image(path):
        opened.append(path)
        return Image.new('RGB', (16, 16))

    def validate(*args, **kwargs):
        scores = real_validate(*args, **kwargs)
        epochs.append(scores.copy())
        return scores

    def create(*args, **kwargs):
        model = tiny_clip()
        return model

    real_validate = train.validate
    args = argparse.Namespace(variant='main', dataset='weibo', fusion_mode='tot', lora_rank=8,
                              batch_size=32, seed=123, ot_reg=.002, disc_tau=.07, lr=1e-5,
                              weight_decay=.01, patience=12, epochs=2, lambda_cl=.1,
                              augment=False, mr2_language='all', save_dir=str(tmp))
    stdout = io.StringIO()
    with contextlib.ExitStack() as stack:
        for obj, field, func in [(train.ChineseCLIPModel, 'from_pretrained', create),
                                 (train.ChineseCLIPProcessor, 'from_pretrained', lambda *a, **kw: Processor()),
                                 (train.pd, 'read_csv', frame), (train.Image, 'open', image),
                                 (train, 'validate', validate)]:
            stack.enter_context(patch.object(obj, field, side_effect=func))
        stack.enter_context(patch.object(train, 'LOG_FILE', str(tmp/'experiment_log.json')))
        stack.enter_context(contextlib.redirect_stdout(stdout))
        train.main(args)
    assert csvs == [f'{split}_{part}_data.csv' for split in ['train','test']
                    for part in ['rumor','nonrumor']]
    assert len(opened) == 20 and set(opened) == {'/mnt/data/xuxiaobao/weibo/image_place.jpg'}
    assert len(epochs) == 3 and (tmp/'best_model.pth').is_file()
    row = json.loads((tmp/'final.json').read_text(encoding='utf-8'))
    best = max(range(2), key=lambda i: epochs[i]['fake_f1'])
    assert row['best_epoch'] == best + 1 and epochs[-1] == epochs[best]
    assert row['labels'] == [1,1,0,0] and len(row['pred_mean_max']) == 4
    assert row['best_fake_f1'] == epochs[-1]['fake_f1']
    import compare
    readback = compare.read_run(tmp.parent, 'main', 123)
    compare.report_run(readback)
    for marker in ['[Train] Epoch', '[Valid] Acc', '保存最佳模型', '[最终测试] Overall Acc']:
        assert marker in stdout.getvalue()
    print('PASS: all train/test rows, placeholder, Fake-F1 selection, reload and final.json.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    variants()
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)/'main_seed123'
        out.mkdir()
        protocol(out)
