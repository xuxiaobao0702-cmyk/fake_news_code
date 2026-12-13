# D3-based synthetic end-to-end validation

Status: **PASS**.

Tested package: `grant_d3_semantic_v1`, based on the user's uploaded D3 source. This report is a fresh test of this package, not a reuse of prototype results.

This checks code execution, checkpoint reload and the requested original D3 Weibo protocol. It does not measure real-news accuracy or establish the method's effectiveness.

The test used random tiny Chinese-CLIP weights (one text and one vision layer, hidden size 32, projection size 512), a local tokenizer/processor, all 20 training examples and 6 test examples. The same 6 test examples select the best checkpoint each epoch and supply its final evaluation. No training holdout is created. Two epochs, batch size 2, CPU, OT epsilon 0.1 and tolerance 0.001. D3 defaults were retained: CE label smoothing 0.1, alignment weight 0.1, learned temperature, no gradient clipping, and selection by test Fake-F1. Both train and test CSVs exist from the start. Training automatically reloads the selected best checkpoint and writes `final_test`. Manual reevaluation produced identical metrics and per-sample predictions.

Protocol metadata explicitly records `weibo_train_test_selection` and `selection_uses_test=True`; this replaces the earlier holdout behavior at the user's request.

The alignment loss was nonzero and its weighted contribution was checked. The temperature changed from 0.070000000 to 0.070077248 during training.

Reproduce:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python test_end_to_end.py
```

Checks:

- real HF tiny Chinese-CLIP and local processor load
- main variant forward/backward/optimizer for two epochs
- all 20 original train examples are used for training; no training holdout is created
- the same six test examples serve as the epochwise selection and final evaluation set
- test sample IDs, hashes and counts are present and identical to the selection set
- unused split_seed is null and removed holdout arguments are absent
- first-batch Sinkhorn diagnostics printed
- best checkpoint epoch matches the highest Fake-F1 over the six selection/test examples
- configuration, checkpoint and summary explicitly record selection_uses_test=True
- training reloads the best checkpoint and automatically writes final_test artifacts
- uploaded-D3 defaults: OT epsilon 0.1, CE smoothing 0.1, CL weight 0.1, no gradient clipping
- nonzero alignment loss contributes 0.1 times its value to total training loss
- learnable temperature changes during optimization
- normal experiment uses corrected PAD mask and records D3 source hash
- strict checkpoint reload with saved ModelConfig
- manual evaluation reproduces the training/selection data identity
- test metrics and six finite per-sample predictions written
- automatic final evaluation and manual reevaluation produce identical metrics and predictions
- manual reevaluation into a new directory preserves the automatic final_test report

Temporary images, model weights, data and checkpoints are deleted automatically. The JSON report records code hashes and package versions.
