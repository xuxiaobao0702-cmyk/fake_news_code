# GRANT：在真实 D3 上替换局部统计分支

这是基于你本次上传的 **D3_去代价加权差异.py** 整理的可运行实验包。主方案是：保留 D3 的全局特征与 OT 对应，用完整窗口的内容交互替换 TV / Peak / JS 三项统计，再用可学习汇聚得到原来的 32 维局部向量。

`d3_stats` 直接使用上传文件里的 `DiscrepancyRAN`；它是本轮比较中最重要的旧方法对照。新局部是否值得保留、哪个组件有效，需要真实实验决定。这个包没有附带虚构的效果、消融掉点或新颖性结论。

**当前数据协议已按你的要求恢复：微博不另划验证集，直接用原 `test_*` 逐轮选最佳模型，并在结束后加载最佳模型报告同一集合的结果。**

## 1. 现在先怎么跑

把解压得到的 `grant_d3_semantic_v1` 文件夹放到服务器，进入该文件夹，在你原来运行 D3 的 Python 环境里执行。无需重新下载 Chinese-CLIP，也不需要 OCR、检测器、额外标注或大模型。

### 第一步：真实数据上检查一个 batch

```bash
python -u train.py --mode smoke --variant main --dataset weibo \
  --batch-size 16 --seed 123 --ot-reg 0.002 \
  --save-dir runs/d3_semantic_smoke
```

这一步会按原 D3 读取 train/test 数据，前向、反向并更新一次，但不写正式 checkpoint。成功时生成 `smoke_report.json`。输出目录需要是新目录；重跑时换一个目录名。

默认使用源文件里的路径：

| 内容 | 默认路径 / 格式 |
|---|---|
| Chinese-CLIP | `/home/xuxiaobao/data/chinese_clip_model` |
| 微博数据 | `/mnt/data/xuxiaobao/weibo` |
| 微博 CSV | `train_rumor_data.csv`、`train_nonrumor_data.csv`、`test_rumor_data.csv`、`test_nonrumor_data.csv` |
| 微博字段 | `clean_text`、`img_path`、`label`；0 为 real，1 为 fake |
| MR2 数据 | `/home/xuxiaobao/data/MR2数据集` |
| MR2 JSON | `dataset_items_train.json`、`dataset_items_val.json`、`dataset_items_test.json` |

如果路径不同，用 `--clip-path`、`--weibo-root`、`--mr2-root` 覆盖。相对图像路径默认相对对应数据根目录，另有 `--image-root`。

如果原数据确实依赖 `image_place.jpg` 占位图，在 **所有版本** 的命令后统一追加：

```bash
--missing-image-policy placeholder \
--placeholder-image /mnt/data/xuxiaobao/weibo/image_place.jpg
```

默认遇到缺图会明确报出样本 ID；不会默默删样本。每次占位替换都会写入数据清单。`--drop-missing-images` 会改变样本集合，不应与未删样本的版本直接比较。

### 第二步：先启动主模型

```bash
python -u train.py --variant main --dataset weibo \
  --batch-size 16 --seed 123 --ot-reg 0.002 \
  --save-dir runs/d3_semantic_test_selection/main_seed123
```

后台运行可用：

```bash
mkdir -p logs
nohup python -u train.py --variant main --dataset weibo \
  --batch-size 16 --seed 123 --ot-reg 0.002 \
  --save-dir runs/d3_semantic_test_selection/main_seed123 \
  > logs/d3_semantic_main_seed123.log 2>&1 &
```

查看日志：

```bash
tail -f logs/d3_semantic_main_seed123.log
```

以上两条前台、后台训练命令二选一，不能都对同一个目录启动。

### 第三步：用同一个预算跑关键对照

如果已经按第二步完成主模型，直接补三个对照：

```bash
python -u run_experiments.py --variants d3_stats plain_local no_local \
  --seeds 123 --output-root runs/d3_semantic_test_selection \
  -- --dataset weibo --batch-size 16 --ot-reg 0.002
```

如果尚未单独启动主模型，可一次排队四组：

```bash
python -u run_experiments.py --stage pilot --seeds 123 \
  --output-root runs/d3_semantic_test_selection \
  -- --dataset weibo --batch-size 16 --ot-reg 0.002
```

队列串行运行、失败即停，每组有单独日志。先比较 `main / d3_stats / plain_local / no_local` 的验证表现，再决定是否投入完整消融。

## 2. 本轮方法和八个版本

新局部分支做四件事：从 patch 构造 3×3 邻域窗口；把全局 OT 对应转换为窗口检索先验；保留文本、对应窗口内容及二者的显式交互；用 gated attention MIL 加 max 汇聚得到 32 维输出。细节与文献来源见 `METHOD.md`。

| `--variant` | 实际变化 | 比较目的 |
|---|---|---|
| `main` | OT 先验 + 3×3 窗口 + 内容/绝对差/乘积 + gated MIL 和 max | 完整新方案 |
| `d3_stats` | 上传 D3 原有的 `[TV, Peak, JS, 0]` 与原 4→64→32 MLP、mean/max 读出 | 新局部是否优于原统计局部 |
| `no_ot` | 用均匀先验替代 OT 先验，仍保留内容相似度检索 | OT 对应的额外价值 |
| `no_context` | 窗口从 3×3 改为 1×1，内容与先验同步变化 | 邻域上下文的价值 |
| `no_compare` | 显式绝对差与乘积置零，保留两份内容、相同输入宽度 | 显式交互的价值 |
| `mean_pool` | MIL 权重改为有效词元均匀权重，保留 max | 自适应汇聚的价值 |
| `plain_local` | 无 OT、1×1、mean + max，保留内容交互 | 简单局部模型这一强对照是否已足够 |
| `no_local` | 局部为 32 维零，保留全局表示与 1056 维分类器接口 | 局部分支整体作用 |

每个版本必须独立训练。`no_compare` 中 MLP 仍能隐式比较两份输入，不能写成“所有比较能力均已删除”；`mean_pool` 仍保留 max，不能写成“完全没有选择性汇聚”。`plain_local` 同时改变多个因素，是整体对照。当前全局 OT 的结果只供局部分支使用，没有另一个独立的 OT 分类向量，因此 `no_ot / plain_local / no_local` 会跳过 OT 计算。

确认主模型有价值后，补四个单因素消融：

```bash
python -u run_experiments.py --variants no_ot no_context no_compare mean_pool \
  --seeds 123 --output-root runs/d3_semantic_test_selection \
  -- --dataset weibo --batch-size 16 --ot-reg 0.002
```

最后补多种子。所有版本读取同一份原 train/test 文件，只改变模型种子，不额外划分数据：

```bash
python -u run_experiments.py \
  --variants main d3_stats plain_local no_local no_ot no_context no_compare mean_pool \
  --seeds 42 2026 --output-root runs/d3_semantic_test_selection \
  -- --dataset weibo --batch-size 16 --ot-reg 0.002
```

完整报告应保留全部预先约定种子的结果与均值/标准差。不要挑选掉点最大的种子，也不需要所有消融都显著下降；不稳定的组件应删掉或收缩结论。

## 3. OT 参数：默认值与推荐启动命令不同，必须看清

你上传的 D3 **实际 CLI 默认 `ot_reg=0.1`**，同时支持显式传 `0.002`。不能仅凭文件头的实验注释推断某一次历史训练到底用了哪个值。

本包保留 `0.1` 作为模型/CLI 默认值。上面的启动命令**显式指定 `0.002`**，作为这一轮实验的共同设定：让运输先验更集中，是一个有依据的实验选择，但没有真实结果证明它一定更优。`d3_stats`、新主模型和全部消融都必须统一。若你要严格沿用最近一次运行的 `0.1` 设置，把所有命令里的 `0.002` 一起改成 `0.1`，并使用新的输出目录。

POT 的 `sinkhorn_log` 保留默认最多 500 次迭代、`stopThr=1e-3`；每轮首 batch 会记录边际误差等诊断。若出现不收敛警告，应先检查该诊断，必要时统一提高所有含 OT 版本的 `--ot-max-iter`，不要只给主模型更多迭代。低正则下单次 tiny 测试通过不能证明所有真实 batch 都收敛。

## 4. 训练设置与原 D3 的关系

保留 Chinese-CLIP、原 Q/K/V/O LoRA、视觉随机投影、双向注意力、32 个地标、POT log-Sinkhorn、32 维局部输出和 1056 维分类器接口。全局特征和局部 token 沿用 D3 的两次 encoder forward；当前版本没有改成另一个骨干网络。

损失默认仍为：

\[
\mathcal L=\mathcal L_{\mathrm{CE},\mathrm{smooth}=0.1}
+0.1\,\mathcal L_{\mathrm{CL}}(E_tE_v^\top/\tau_g),
\]

其中 `temperature` 是 D3 原有的可学习参数，初始 0.07；保留原来的单方向成对对齐损失。不新增局部标签或额外局部损失。所有版本统一这一目标。`--lambda-cl 0` 可做额外研究，但不应只对某个版本关闭。

共同修正与协议变化也必须记录：

1. **PAD mask**：原 D3 的图像→文本注意力没有排除 PAD。新包在所有正常版本里统一排除，避免相同样本随补齐长度变化。`--legacy-padding` 只用于核对原模型行为，正式比较不要混用。
2. **微博数据设置沿用原 D3**：完整 `train_*` 文件用于训练；每轮直接在 `test_rumor_data.csv` 与 `test_nonrumor_data.csv` 上评估并选择最佳模型；训练结束加载最佳模型，在同一批 test 样本上报告最终结果。不从训练集额外划验证集。MR2 继续使用原有 train/val/test。
3. **选模**：默认按每轮评估的 `fake_f1` 选最佳模型，沿用 D3 指标；微博的该评估集合就是原 `test_*`。日志中的 `val_*` 是沿用的字段名，并不代表另外划出的数据。可统一指定 `--select-metric macro_f1`。
4. **计算与日志**：可对 POT 求解使用 gradient checkpointing；不 detach 运输矩阵。所有版本先按相同顺序初始化公共模块，再冻结不参与当前前向的参数。源代码哈希、划分、缺图处理、超参数会写入各自目录。
5. **BatchNorm**：训练尾批若只有 1 条则丢弃该轮最后一个随机样本；其他不满批保留。验证/测试保留所有样本。默认不做梯度裁剪，正的 `--grad-clip` 值可显式开启。

原 D3 的 `Consistency` 在 tot 分支不参与输出，本包不把它当成新组件或消融贡献。新代码也不应直接加载旧 D3 的 checkpoint 当新模型继续训练：本轮各组从同一预训练骨干、各自相同种子重新训练。

## 5. 测试集与 MR2

微博训练结束时会自动加载最佳 checkpoint，在用于逐轮选模的同一份 `test_*` 上评估，并保存 `final_test/test_metrics.json` 和逐样本预测。无需再手动执行评估命令。

如需复算，或对 MR2 做单独测试，可运行下面命令并指定一个新输出目录：

```bash
python -u train.py --mode evaluate \
  --checkpoint runs/d3_semantic_test_selection/main_seed123/best_model.pt \
  --batch-size 16 --save-dir runs/d3_semantic_test_selection/main_seed123/recheck
```

模型配置默认从 checkpoint 恢复，并核对原始数据文件对应的样本身份。微博配置和结果会如实记录 `checkpoint_selection_used_test=true`，与原 D3 的选模流程一致。

MR2 中文/英文示例：

```bash
python -u train.py --variant main --dataset mr2 --mr2-language zh \
  --batch-size 16 --seed 123 --ot-reg 0.002 \
  --save-dir runs/d3_semantic_mr2_zh/main_seed123
```

英文将 `zh` 改成 `en`。这仍是上传 D3 的 Chinese-CLIP 路线，不是你另一次实验中的 RoBERTa + ViT。MR2 的语言 ID 区间和删除 label=2 的行为照原源码；它不保证与任意新整理的 MR2 版本兼容。

## 6. 文件和运行产物

| 文件 | 用途 |
|---|---|
| `train.py` | `smoke / train / evaluate` 统一入口 |
| `run_experiments.py` | 串行排队与单独日志 |
| `model.py` | D3 上的局部替换与各消融 |
| `d3_reference.py` | 从上传文件提取的原模型类，供继承和等价核对 |
| `local_evidence.py` | 新局部头，后续可单独改这一文件 |
| `data.py` | 微博原 train/test 选模读取、MR2 原划分、缺图记录 |
| `METHOD.md` | 数学定义、文献来源、适用边界 |
| `SOURCE_PROVENANCE.json` | 原始源码 SHA256 与改动记录 |
| `source/D3_original.py` | 上传源码原样副本，用于追溯；不是推荐训练入口 |
| `test_d3_model.py`、`test_end_to_end.py` | 无真实数据的可复现代码检查 |
| `TEST_REPORT_*.md/json` | 本环境实际执行的验证记录 |

每次正式训练会写 `run_config.json`、`split_manifest.json`、`history.csv`、`best_model.pt`、`best_val_predictions.csv` 和 `summary.json`。程序不会覆写已有实验目录；失败会保留日志便于定位。

## 7. 依赖和已验证范围

优先使用原 D3 环境。依赖包括 PyTorch、Transformers、POT、NumPy、SciPy、Pillow；不需要新增检测器或 LLM。若现有环境已经能运行 D3，先执行 smoke，不必先全量升级依赖。`requirements.txt` 用于新环境参考。

代码验证使用真实 Hugging Face ChineseCLIP 的小型随机模型与合成数据，覆盖实现、梯度、保存/加载以及原 train/test 选模流程；不代表实际微博/MR2准确率。GPU、完整预训练权重、真实训练时间与显存还需要在你的服务器验证。是否启用混合精度先保持一致，首轮建议默认 FP32。

判断这条路线是否值得继续，看新局部能否稳定超过 `d3_stats` 和 `plain_local`，并对全局模型提供增益；如果只有某一次种子好看，或者普通局部已足够，就应简化方案，而不是继续堆组件。
