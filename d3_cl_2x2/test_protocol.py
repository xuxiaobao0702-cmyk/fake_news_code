"""Synthetic Weibo pipeline smoke check. Does not open real CSVs or weights."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import pandas as pd
from PIL import Image
import torch

import compare
import eval_d3
import run
import train
from test_cpu import tiny_clip


class Processor:
    def __call__(self, text=None, images=None, **kwargs):
        if text is not None:
            ids = torch.tensor([[1, 2 + int(t), 6, 2] for t in text])
            return {'input_ids': ids, 'attention_mask': ids.ne(0).long()}
        assert all(img.size == (224, 224) for img in images)
        return {'pixel_values': torch.ones(len(images), 3, 16, 16)}


def smoke(root):
    opened, csvs, scores = [], [], []

    def frame(path):
        csvs.append(Path(path).name)
        label = int('nonrumor' not in path)
        offset = 10 if 'test_' in path else 0
        return pd.DataFrame({'clean_text': [str(offset + 2 * label + i) for i in range(2)],
                             'img_path': [None, 'Null'], 'label': [label, label]})

    def image(path):
        opened.append(path)
        return Image.new('RGB', (16, 16))

    original_validate = train.validate
    def validate(*args, **kwargs):
        result = original_validate(*args, **kwargs)
        scores.append(result.copy())
        return result

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=False))
        for obj, field, func in [(train.ChineseCLIPModel, 'from_pretrained', tiny_clip),
                                 (train.ChineseCLIPProcessor, 'from_pretrained', lambda *a, **kw: Processor()),
                                 (train.pd, 'read_csv', frame), (train.Image, 'open', image),
                                 (train, 'validate', validate)]:
            stack.enter_context(patch.object(obj, field, side_effect=func))
        for name in train.VARIANTS:
            opened.clear()
            csvs.clear()
            scores.clear()
            out = root / 'runs' / f'{name}_seed123'
            out.mkdir(parents=True)
            args = train.parse_args(['--variant', name, '--epochs', '2', '--save_dir', str(out)])
            log = io.StringIO()
            with patch.object(train, 'LOG_FILE', str(out / 'experiment_log.json')), contextlib.redirect_stdout(log):
                train.main(args)
            assert csvs == [f'{split}_{part}_data.csv' for split in ['train','test']
                            for part in ['rumor','nonrumor']]
            assert len(opened) == 20 and set(opened) == {'/mnt/data/xuxiaobao/weibo/image_place.jpg'}
            assert len(scores) == 3 and (out/'best_model.pth').is_file()
            assert run.valid_result(out, name, 123, args.lambda_cl)
            record = json.loads((out/'final.json').read_text(encoding='utf-8'))
            best = max(range(2), key=lambda i: scores[i]['fake_f1'])
            assert record['best_epoch'] == best + 1 and scores[-1] == scores[best]
            assert record['labels'] == [1,1,0,0]
            assert record['best_fake_f1'] == scores[-1]['fake_f1']
            assert record['sample_hash'] != record['train_hash']
            for marker in ['[Train] Epoch', '[Valid] Acc', '保存最佳模型', '[最终测试] Overall Acc']:
                assert marker in log.getvalue()
            print('PASS: train, test selection, placeholder, reload and record', name)

        with patch.object(sys, 'argv', ['compare.py', '--root', str(root/'runs')]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                compare.main()
            assert '交互' in output.getvalue() and '95%' in output.getvalue()

        trained = root / 'runs' / 'd3_seed123'
        (root/'replay').mkdir()
        with patch.object(eval_d3, '__file__', str(root/'replay'/'eval_d3.py')):
            with contextlib.redirect_stdout(io.StringIO()):
                eval_d3.main([str(trained/'best_model.pth')])
        cached = root / 'replay' / 'runs' / 'd3_seed123'
        assert run.valid_result(cached, 'd3', 123, .1)
        first = compare.read_run(trained.parent, 'd3', 123)
        replay = compare.read_run(cached.parent, 'd3', 123)
        assert (first['preds'] == replay['preds']).all()
        assert first['sample_hash'] == replay['sample_hash'] and replay['train_hash'] is None
        print('PASS: joint comparison, historical state_dict replay, sample fingerprints.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(directory))
