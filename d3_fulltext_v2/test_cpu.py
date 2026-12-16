"""Tiny random models and synthetic Chinese posts only. No external data or GPU."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import (BertTokenizerFast, ChineseCLIPConfig, ChineseCLIPModel,
                          ChineseCLIPProcessor, ChineseCLIPImageProcessor)

import baseline as base
import compare
import fulltext_data as data
import prepare
import train
from fulltext_model import ContextModel


def tiny_clip(*args, **kwargs):
    cfg = ChineseCLIPConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4,
                         max_position_embeddings=80, pad_token_id=0),
        vision_config=dict(image_size=16, patch_size=8, hidden_size=32,
                           intermediate_size=64, num_hidden_layers=1,
                           num_attention_heads=4),
        projection_dim=512)
    return ChineseCLIPModel(cfg)


def fixture(root):
    file = root / "vocab.txt"
    file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n中\n文\n图\n新\n。\n甲\n乙\n云\n", encoding="utf8")
    tok = BertTokenizerFast(vocab_file=str(file))
    img = ChineseCLIPImageProcessor(size={"height": 16, "width": 16}, crop_size={"height": 16, "width": 16})
    proc = ChineseCLIPProcessor(image_processor=img, tokenizer=tok)
    texts = ["中"*75, "文"*76, "图"*75 + "新"*16, "甲"*75 + "乙"*42 + "。" + "新"*70,
             "乙"*87, "云"*129, "文"*98, "图"*50]
    for k in range(6):
        Image.new("RGB", (18, 16), color=(30*k, 90+k, 180-28*k)).save(root / f"{k}.jpg")
    place = root / "image_place.jpg"
    Image.new("RGB", (16, 16), (128, 128, 128)).save(place)
    (root / "copy.jpg").write_bytes(place.read_bytes())
    paths = [str(root / f"{i}.jpg") for i in range(5)] + [None, "Null", str(root / "copy.jpg")]
    for split in ("train", "test"):
        for label, name in [(1, "rumor"), (0, "nonrumor")]:
            pd.DataFrame({"clean_text": texts, "img_path": paths, "label": label}).to_csv(
                root / f"{split}_{name}_data.csv", index=False)
    return proc


def cache_check(root, proc, a, b, cache):
    base.set_seed(123)
    values = prepare.build_cache(a, b, tiny_clip(), proc, root / "image_place.jpg", 5, "cpu")
    assert values["tail_len"][:8].tolist() == [0, 1, 16, 113, 12, 54, 23, 0]
    assert values["has_image"][:8].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert np.allclose(np.linalg.norm(values["segments"], axis=1), 1)
    words = list(range(251))
    blocks = list(prepare.windows(words, {30, 88, 100, 101, 210}))
    assert all(len(b)<=40 for b in blocks)
    assert blocks[0]+sum([b[8:] for b in blocks[1:]], [])==words
    assert np.allclose(values["lex"][:len(a)], values["lex"][len(a):])
    prepare.write_cache(cache, values)
    try:
        prepare.write_cache(cache, values)
        raise AssertionError("overwritten cache")
    except FileExistsError:
        pass
    _, store = data.load_checked(cache, a, b)
    try:
        data.load_checked(cache, a, list(reversed(list(b))))
        raise AssertionError("accepted a different order")
    except ValueError:
        pass
    return store


def model_check(a, proc, store):
    indexes = [0, 1, 5, 9]
    rows = [a[i] for i in indexes]
    text, img, y = base.get_collate_fn(proc)(rows)
    base.set_seed(123)
    original = base.StableCLIPModel(fusion_mode="tot")
    base.configure_variant(original, "global_nocl")
    rng = torch.get_rng_state()
    base_logits = original(text, img)[0]
    F.cross_entropy(base_logits, y, label_smoothing=.1).backward()
    initial = None
    for name in data.GROUPS:
        base.set_seed(123)
        model = ContextModel(fusion_mode="tot")
        model.add_branch(name)
        assert torch.equal(rng, torch.get_rng_state())
        assert hasattr(model,"lex_head")== (name!="no_lex")
        assert hasattr(model,"context_head")== (name!="no_context")
        if initial is None:
            initial = {k:v.clone() for k,v in model.state_dict().items()}
        if name=="plain":
            assert model.state_dict().keys()==initial.keys()
        assert all(torch.equal(v, initial[k]) for k,v in model.state_dict().items())
        feats = data.features(store, name)
        ds = data.RowContext(a, feats[:len(a)])
        tx, im, labs = data.add_context(base.get_collate_fn(proc))([ds[i] for i in indexes])
        assert torch.equal(labs,y) and torch.equal(text["input_ids"],tx["input_ids"])
        assert ("lex" in tx)==(name!="no_lex") and ("segments" in tx)==(name!="no_context")
        if "lex" in tx:
            # Exercise an informative lexical score even when the duplicated
            # synthetic texts have equal labels in the two training classes.
            tx["lex"] = torch.tensor([1.,-2.,.8,-1.])
        trainer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        logits, et, ev, _ = model(tx, im)
        assert torch.equal(logits, base_logits)
        F.cross_entropy(logits, y, label_smoothing=.1).backward()
        for k, p in original.named_parameters():
            if p.grad is not None:
                assert torch.equal(p.grad, dict(model.named_parameters())[k].grad), k
        if "lex" in tx:
            assert model.lex_head.gain[-1].weight.grad.abs().sum() > 0
        if "segments" in tx:
            assert model.context_head.readout[-1].weight.grad.abs().sum() > 0
        trainer.step()
        trainer.zero_grad()
        F.cross_entropy(model(tx,im)[0], y).backward()
        for param in model.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
        if "lex" in tx:
            assert model.lex_head.gain[0].weight.grad.abs().sum() > 0
        if "segments" in tx:
            assert model.context_head.attend.weight.grad.abs().sum() > 0
            hx = model.context_head
            z = tx["segments"].clone()
            mask, photo = tx["mask"], tx["photo"]
            assert photo[2] == 0 and not mask.all()
            v = ev.clone()
            before = hx(et, v, z, mask, photo)
            z[~mask] = 999.
            v[2] += 100.
            assert torch.equal(before, hx(et, v, z, mask, photo))
            hx.conditional = not hx.conditional
            assert not torch.equal(before, hx(et, v, z, mask, photo))


def pipeline(root):
    proc = fixture(root)
    a, b = [data.read_split(root, x, proc) for x in ("train", "test")]
    cache = root / "cache.npz"
    store = cache_check(root, proc, a, b, cache)
    image_open, read_csv = Image.open, pd.read_csv
    def opening(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) == data.PLACE:
            path = root / "image_place.jpg"
        return image_open(path, *args, **kwargs)

    def frames(path, *args, **kwargs):
        return read_csv(root / Path(path).name, *args, **kwargs)

    with contextlib.ExitStack() as stack:
        for obj, attr, replacement in [(base.ChineseCLIPModel, "from_pretrained", tiny_clip),
                (base.ChineseCLIPProcessor, "from_pretrained", lambda *a, **kw: proc),
                (Image, "open", opening), (pd, "read_csv", frames),
                (torch.cuda, "is_available", lambda: False)]:
            stack.enter_context(patch.object(obj, attr, replacement))
        stack.enter_context(patch.object(train, "CACHE", cache))
        model_check(a, proc, store)
        # A tiny random model can predict no positives for both epochs. Give the
        # synthetic pipeline fixture a small positive intercept to exercise the
        # original strict save/reload criterion. The equivalence test above uses
        # the exact unmodified initialization. No production code is patched on disk.
        configure = base.configure_variant
        def start_fixture(model, variant):
            configure(model, variant)
            with torch.no_grad():
                model.classifier[-1].bias[1].add_(0.35)
        stack.enter_context(patch.object(base, "configure_variant", start_fixture))
        for name in ("global_nocl",) + data.GROUPS:
            module = base if name == "global_nocl" else train
            directory = root / "runs" / f"{name}_seed123"
            args = module.parse_args(["--variant", name, "--epochs", "2", "--save_dir", str(directory)])
            assert (args.seed, args.batch_size, args.ot_reg, args.lambda_cl) == (123, 32, .002, 0)
            scores = []
            fn = module.validate
            def capture(*args, **kwargs):
                m = fn(*args, **kwargs)
                scores.append(m)
                return m
            log = io.StringIO()
            with patch.object(base, "LOG_FILE", str(directory / "experiment_log.json")), \
                    patch.object(module, "validate", capture), contextlib.redirect_stdout(log):
                module.main(args)
            assert len(scores) == 3
            best = max(range(2), key=lambda j: scores[j]["fake_f1"])
            record = json.loads((directory / "final.json").read_text(encoding="utf-8"))
            assert scores[-1] == scores[best] and record["best_epoch"] == best + 1
            assert (directory / "best_model.pth").exists() and (directory / "experiment_log.json").exists()
            assert all(t in log.getvalue() for t in ("[Train] Epoch", "[Valid] Acc", "[最终测试]"))
        compare.main(["--root", str(root / "runs"), "--detail"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        pipeline(Path(tmp).resolve())
    print("PASS: synthetic cache, masks, initialization, gradients, 5 x 2 epochs, reload, comparison.")
