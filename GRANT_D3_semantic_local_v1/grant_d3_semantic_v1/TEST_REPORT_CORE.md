# 真实 D3 迁移：核心验证记录

日期：2026-12-13。此记录针对 grant_d3_semantic_v1，替代早先独立原型的验证记录。所有检查均为随机 tiny 模型的代码、数学不变量与梯度检查，不报告或推断真实数据准确率、泛化性能或消融收益。

## 来源与版本

`d3_reference.py` 中的 LoRALayer、LoRALinear、apply_lora_to_chinese_clip、OTKernelProjection、DiscrepancyRAN、Consistency、StableCLIPModel 共 7 个定义，均通过 AST 定位后逐字提取自用户上传文件。已逐个比较原始文本，7/7 完全一致；用户上传源码未被修改。

| 文件 | SHA-256 |
| --- | --- |
| 用户上传 D3_去代价加权差异.py | 38e13c8c318502197d43653e4790a1e7df888d7a951b5ee61032dc501e1edbec |
| d3_reference.py | cc9555b3d3088f026cf7d8621f5f356c2fd1a45d0a3ef9bb1005e7bb3cb82803 |
| model.py | 67b840114f41bb8470ebad2acd2f4a2feeef6f7a538787ec0ddceebf271ce14a |
| local_evidence.py | 2b6565389ad6908e0f6a278731956f881c5a7506202241d507582576ad7ff7c0 |
| test_d3_model.py | 9d074d03460f282c0f5de94775903f7fc89b698d6b7fef1b22b62af0c9b9b7de |

## 环境与执行命令

- Python 3.12.16；Linux x86_64；CPU，测试固定单线程。
- PyTorch 2.5.1+cpu；Transformers 4.44.2；POT 0.9.6.post1。
- 使用实际 ChineseCLIPModel 类，文本/视觉 hidden size 32，各 1 层，projection dim 512，image size 32，patch size 8；随机初始化，无模型下载。

安装依赖后，在项目目录运行：

```bash
python -m unittest -v test_d3_model
```

本次实际执行命令：

```bash
env PYTHONPATH=/workspace/scratch/8b30fa63ac5e/test_deps python -m unittest -v test_d3_model
```

最终结果：

```text
Ran 21 tests in 3.765s
OK
```

用时仅指 tiny CPU 测试，不代表真实训练速度。

## 原 D3 一致性

在相同初始化种子、相同 tiny CLIP 下：

1. 原 D3 与适配模型的全部同名 state_dict tensor 逐位一致。新增 local_head 在原构造函数完整结束后才初始化，因此没有改变原公共模块的初始权重。
2. 将原 D3 state_dict 加载到适配模型时，无 unexpected key；缺失项全部属于新增 local_head。
3. `d3_stats + legacy_padding=True` 与原 D3 forward，在 epsilon=0.1 和 epsilon=0.002 下分别比较 logits、Et、Ev、h_r，均通过 atol=2e-6、rtol=2e-5 的一致性检查。
4. 通过 forward hook 确认文本编码器和视觉编码器每次模型前向各调用两次，保留原代码的全局特征与 token 特征分别编码的行为。

此一致性指上传 D3 在本次依赖环境中的执行一致性，不等于已复现旧训练日志或旧版本 POT 下的历史分数。

## 测试覆盖

| 分组 | 数量 | 检查内容 |
| --- | ---: | --- |
| D3MigrationTests | 8 | 原模型初始化/forward 一致性；双次编码；全部八个 variant 前向与 CE+0.1CL 反向；0.1/0.002 两种 OT 正则下梯度；PAD 修复后的不变性；eval 批内独立；checkpoint 前向和全部参数梯度一致；POT 未收敛时警告并保留原 epsilon |
| LocalEvidenceTests | 9 | PAD 值与追加 PAD 不影响局部输出；局部批内独立；no_ot 精确等于内容 soft attention；no_context 等于 1×1；mean_pool 的有效 token 均匀权重；no_compare 的显式交互开关；有效位置概率归一化；梯度到 Q/投影/MIL；视觉内容确实影响局部表示 |
| WindowTests | 4 | 1×1 恒等映射；3×3 边界截断均值与独立索引参考一致；window prior 的 batch/text/patch 轴；非法网格/窗口拒绝运行 |

八个 variant 为 main、no_ot、no_context、no_compare、mean_pool、no_local、plain_local、d3_stats。它们输出局部向量维数统一为 32，公共分类器初始化一致；不同局部机制的有效参数数量并不全部相同。

主模型在 epsilon=0.1 和 epsilon=0.002 下，都确认分类与原式对比损失可回传至 landmark、landmark scale、文本 LoRA、视觉 LoRA、局部投影、MIL 和可学习 temperature。epsilon=0.002 下，checkpoint 开关的前向及所有有梯度参数逐项一致。未添加强制重构或额外局部对齐损失。

## 与上传 D3 的保留项和明确变化

| 项目 | 当前实现 |
| --- | --- |
| 全局 Chinese-CLIP 特征与 token 提取 | 保留原双次编码与冻结基础参数/LoRA 注入 |
| image_proj | 保留原随机初始化、可训练线性投影；不自动改成预训练视觉投影 |
| Et/Ev、landmarks、cost | 保留原计算；每个样本有效文本独立进入 OT |
| OT | 使用原 POT sinkhorn_log 和其 stopThr，不改成另一套自写停止准则；checkpoint 仅用于重计算 |
| ot_reg 默认值 | 0.1，与上传文件实际构造函数及 CLI 默认一致；0.002 必须显式指定并对全部对照统一 |
| D3 局部参考 | 原 DiscrepancyRAN：输入 t_aug/v_aug，特征 [TV,peak,JS,0]，原 4→64→32 MLP 与原读出 |
| 新局部输入 | 使用跨模态交叉注意力前的 text_tokens/image_tokens；Q 仍由原 t_aug/v_aug 的 OT 产生，文本顺序和有效 mask 一致 |
| PAD 修复 | 默认给图到文 attention 的 key/value 加 PAD mask；此修复同时用于新模型与 d3_stats。legacy_padding=True 保留上传行为，用于等价检查 |
| temperature | 保留原可学习 Parameter，返回时不 detach、不固定成常数 |
| Consistency | 上传 tot 分支没有使用它。本包保留初始化和 state key，但冻结这些无输出路径的参数 |

默认 PAD 修复会改变全局 Ev，因此不能声称默认模型与上传 D3 的全局数值完全不变，公共比较时应使用同样的 PAD 配置。微博 train/test 选模设置已恢复为原 D3，不新增验证划分。

## 数学解释与尚未覆盖的边界

窗口 prior 是重叠窗口的平均 OT 密度再归一化，只作为检索先验，不是另一个 balanced transport plan。完整窗口节点不保证等于完整语义对象。MIL 是基于局部交互特征的 gated MIL；没有另外输入全局 g。差、积和 attention 权重不是经过标注校准的真实矛盾概率。

POT 的停止标准继续由其 stopThr 控制；绝对/相对边际误差只是额外记录，不替换原标准。未收敛时会警告并记录，不会隐式改变 epsilon。真实数据可能有比 tiny batch 更难收敛的样本。

批内独立性针对 eval 模式；训练分类器的 BatchNorm 仍具有原来的批统计耦合。no_compare 只去掉显式差与积，接收文本和证据的 MLP 仍能隐式比较。

核心测试尚未覆盖真实预训练 checkpoint、真实数据、CUDA/AMP、GPU 显存、完整训练收敛、模型精度和泛化。端到端训练/保存/加载与原 train/test 选模流程的检查另见 TEST_REPORT_E2E.md。
