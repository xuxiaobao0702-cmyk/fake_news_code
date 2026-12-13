# GRANT 局部语义证据替换方案

## 1. 动机与范围

本版在本次实际上传的 **D3_去代价加权差异.py** 主干上实现：Chinese-CLIP 提取特征，双向注意力形成全局文本、图像表示，landmark 代价与 balanced OT 提供跨模态对应先验。局部支路从“差异分布的 TV/Peak/JS 摘要”改为“检索窗口内容、保留语义交互、汇聚分类证据”。目标是检验：具体内容是否比少量差异统计提供更多判别信息。

`d3_reference.py` 从上传源码逐字提取模型相关定义，`d3_stats` 直接使用原 `DiscrepancyRAN`。新头的核心变化是局部特征不再经过差异统计瓶颈；不生成“支持／无法判断／矛盾”三态标签，也不增加局部监督或局部辅助损失。D3 原有的分类损失、成对对齐损失及可学习温度继续保留。没有实验结果前，不作全面优于旧方案的判断。

## 2. 实际计算

### A. 全局 OT 提供对应先验

设双向注意力之前的文本、图像局部特征为 \(T^0\in\mathbb R^{N\times512}\)、\(V^0\in\mathbb R^{M\times512}\)。原全局路径产生 \(e_t,e_v\in\mathbb R^{512}\)，并将其分别加到局部特征后归一化，形成 \(T^+,V^+\)。

32 个可学习 landmarks 将每个增强特征映射为其对 landmarks 的 softmax 分布；两模态分布的欧氏距离组成 \(C\in\mathbb R^{N\times M}\)。代价按单样本有效行的最大值归一化，再计算：

\[
\Gamma=\operatorname{Sinkhorn}(C,a,b),\qquad
Q_{ij}=\frac{\Gamma_{ij}}{\sum_\ell\Gamma_{i\ell}+10^{-8}}.
\]

其中 \(a\) 在有效文本词元上均匀，\(b\) 在全部图像 patch 上均匀。**landmarks 用于构造代价；运输矩阵仍是“词元×patch”，不是“词元×landmark”。** 沿用 D3 的逐样本 POT `sinkhorn_log`；源码实际默认 OT 正则为 0.1，README 启动命令显式使用 0.002 作为一组共同实验配置，全部对照保持一致。PAD 不参与边缘分布。沿用 D3 的词元规则：去掉 CLS，保留有效 SEP/EOS。OT 使用增强后的特征；下述内容检索使用交叉注意力前的 \(T^0,V^0\)。D3 统计头仍使用其原来的增强特征。

### B. 单尺度窗口保留邻域内容

按真实图像网格，在每个 patch 中心取一个 3×3 窗口 \(\mathcal W_j\)。边界处只平均实际存在的 patch，因此仍得到 \(M\) 个窗口节点：

\[
R_j=\frac{1}{|\mathcal W_j|}\sum_{k\in\mathcal W_j}V^0_k,\qquad
D_{ij}=\frac{1}{|\mathcal W_j|}\sum_{k\in\mathcal W_j}Q_{ik}.
\]

内容与 OT 密度按同一窗口几何分别汇聚，再对窗口密度按行归一化并混入均匀先验：

\[
P^{w}_{ij}=\frac{D_{ij}}{\sum_\ell D_{i\ell}},\qquad
\pi_{ij}=0.9P^{w}_{ij}+\frac{0.1}{M}.
\]

均值密度避免仅因内部窗口包含更多 patch 而自动获得更大权重。窗口重叠，\(P^w\) 是检索先验，**不再是满足原双边约束的运输计划**。每个窗口汇聚后作为一个节点使用，不重新拆成子 patch；3×3 只提供邻域上下文，不保证覆盖完整对象。

### C. 内容检索与显式语义交互

文本与窗口共享一个 512→64 投影及 LayerNorm，得到 \(t_i,r_j\)。默认温度 \(\tau=0.07\)：

\[
A_{ij}=\operatorname{softmax}_j
\left(\frac{\cos(t_i,r_j)}{\tau}+\log\pi_{ij}\right),
\qquad z_i=\sum_j A_{ij}r_j.
\]

这里先用全局 OT 引导窗口检索，再把对应的视觉内容与文本一起保留下来。局部表示为：

\[
u_i=\phi\big([t_i;\ z_i;\ |t_i-z_i|;\ t_i\odot z_i]\big),
\]

其中 \(\phi\) 是 256→64 Linear、GELU、Dropout、LayerNorm。该设计借鉴 SCAN 的细粒度条件对应 [1] 与 ESIM 的局部交互 [2]。**ESIM 原式使用有符号差 \(t_i-z_i\)，本实现改为绝对差，并以轻量 MLP 处理图文特征，属于适配，不是 ESIM 的完整复现。**

### D. Gated MIL 与 max 汇聚

在有效文本词元上计算 gated attention [3]：

\[
s_i=w^\top\!\left[\tanh(W_vu_i+b_v)\odot\sigma(W_uu_i+b_u)\right],
\qquad \alpha_i=\operatorname{softmax}_{i\in\mathrm{valid}}s_i.
\]

\[
h^l=\operatorname{LN}\!\left(
W_o\left[\sum_i\alpha_i u_i;\
\max_{i\in\mathrm{valid}}u_i\right]+b_o\right)\in\mathbb R^{32}.
\]

max 按特征维度取值。最终仍将 \([e_t;e_v;h^l]\) 拼接为 **1056 维**输入原分类头，用真假标签训练。Gated MIL 是可学习汇聚器；max 拼接是本实现的读出选择，不能说是 MIL 原文完整结构。attention、MIL 权重及特征差都不是局部矛盾真值。训练目标仍为 D3 的 label-smoothing CE 加 0.1 倍成对对齐 CE，全局对齐温度可学习，初始 0.07；上述局部匹配温度则固定为 0.07，二者不是同一个变量。

## 3. 消融及强对照

每个版本均重新训练，使用相同划分、种子集合、训练与选模规则。单因素消融用于检验功能贡献，不预设删除后必须明显掉点。

| 版本 | 实际改动 | 可回答的问题 |
|---|---|---|
| main | A+B+C+D | 完整方案 |
| no_ot | 均匀先验；保留内容相似度与其他组件，跳过 OT | 全局对应先验的额外价值 |
| no_context | 窗口变为 1×1；内容、OT 先验同时按此几何处理 | 3×3 邻域的价值 |
| no_compare | 绝对差、逐元素乘积两路置零；保留两份内容和相同 MLP | 显式交互的价值 |
| mean_pool | MIL 权重改为有效词元均匀权重；仍保留 max | 自适应权重的价值 |
| plain_local | 同时无 OT、1×1 窗口、mean+max；保留语义交互 | 简单局部语义模型这一强对照是否已足够 |
| no_local | 局部输出为 32 维零；全局表示和分类器输入尺寸保留 | 新局部通路的整体增益 |
| d3_stats | 直接用原 D3 的 [TV, Peak, JS, 0]、4→64→32 MLP、原 mean+max 读出 | 真实 D3 统计局部对照 |

no_compare 仅移除显式差与乘积：MLP 仍收到文本和对应视觉内容，依然能隐式学习比较。mean_pool 也不是“删除所有选择性汇聚”，因为 max 仍在。plain_local 同时改变多项，是整体强对照，不能单独归因到某一组件。

`d3_stats` 的局部模块来自上传 D3 原类；正常实验统一修复视觉到文本注意力的 PAD mask；微博数据沿用原 D3，完整 train 用于训练、原 test 用于逐轮选模和最终报告，不另划验证集。当前 OT 的输出用于局部先验／统计支路，没有额外独立的“全局 OT 分类向量”，因此 no_ot、no_local 会跳过相应 OT 计算，不能声称它们保留了该计算。

## 4. 使用边界与参考

新头的匹配矩阵仍为 \(N\times M\)，不构造 \(N\times M\times d\) 的全 pair 张量；主要新增计算为低维匹配与逐词元 MLP。无需 OCR、目标检测器、LLM、额外局部标注或大规模预训练。新颖性属于待验证的组合与适配，性能、稳定性和各组件增益均应由实验决定。

CFFN 已经在虚假新闻检测中研究细粒度词—区域一致/不一致及线索选择 [4]。因此“使用局部交互”“增加注意力或门控”本身不能宣称新颖。本方案值得检验的组合是：全局运输约束如何转成完整窗口检索先验，并在保留内容身份的局部交互中带来额外价值。四项消融、普通局部对照与原 D3 对照应为这句话提供证据；没有这些结果，不能提前把设计写成已成立的贡献。

1. Lee et al. **Stacked Cross Attention for Image-Text Matching**. ECCV 2018. 借鉴词与区域相互作为上下文的细粒度对应；本版未复现其检测器、完整注意力归一化与检索损失。[论文](https://arxiv.org/pdf/1803.08024)
2. Chen et al. **Enhanced LSTM for Natural Language Inference**. ACL 2017. 参考 §3.2 式 (14)–(15) 的内容、差与乘积交互，以及 §3.3 的汇聚思路；原任务是文本推理。[论文](https://aclanthology.org/P17-1152/)
3. Ilse, Tomczak, Welling. **Attention-based Deep Multiple Instance Learning**. ICML 2018. 参考式 (9) 的 gated attention 汇聚；仅使用样本级标签不等于获得经过验证的局部标注。[论文](https://proceedings.mlr.press/v80/ilse18a.html)
4. Li et al. **Cross-modal Consistency Learning with Fine-grained Fusion Network for Multimodal Fake News Detection**. arXiv:2311.01807, 2023. 相关工作中的词—区域一致性、不一致性及线索选择，不是本方案中可以忽略的先行研究。[论文](https://arxiv.org/abs/2311.01807)
