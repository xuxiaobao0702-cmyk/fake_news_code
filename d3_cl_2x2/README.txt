原始 D3 × 对比学习  |  微博 2×2 交叉消融

要回答的问题
关闭对比学习（CL）以后，完整 D3 相对仅保留全局路径的优势会不会变大？
同时看 D3 本身的 Acc 和 Fake-F1，避免把全局组下降误解成完整模型改善。

实验名          D3 的 OT 关系分支       损失
d3              有                     CE + 0.1 CL
global          无                     CE + 0.1 CL
d3_nocl         有                     CE
global_nocl     无                     CE

一、上传和进入目录

将 d3_cl_2x2.zip 上传到 GitHub 的 fake_news_code 仓库根目录。在堡垒机执行

cd /home/xuxiaobao/fake_news_project/checkpoints/fake_news_code
git pull --ff-only origin main
conda activate myenv
python -m zipfile -e d3_cl_2x2.zip .
cd d3_cl_2x2
nvidia-smi

如果上传的是解压后的 d3_cl_2x2 文件夹，省略 python -m zipfile 那一行。
建议使用原 D3 可运行的 myenv。模型和数据继续使用原路径，压缩包中不含预训练权重或微博数据。

二、可选复用旧 D3，必须在启动 pair_cl 之前完成

若你确定旧文件是原 D3、包含 CL、seed 123、batch 32、ot_reg 0.002，数据和选模方式相同，
可在空闲卡上用以下命令重评一次。将示例路径换成真实文件路径。

CUDA_VISIBLE_DEVICES=0 python -u eval_d3.py "/path/to/original_d3/best_model.pth" --seed 123

这是加载旧模型重新预测，不会训练。pair_cl 会跳过已复评的 d3，继续训练 global。
未知最佳轮次默认记录为空，已知可追加 --epoch N。原始文件只保存权重，无法核实旧训练
设置或样本来源，汇总会标记历史结果。仅有 93.99% 这个数值无法进行逐样本比较。
v2 的方向分支或 v3 的 main、no_prior、no_norm、attn 均不能当作这次的 d3 或 global。
如果不确定旧权重来源，跳过本节，按下面的命令重新跑四组。

三、训练

确认 GPU 0、1 均空闲后，以下两行各执行一次。每张卡同一时间只跑一个本队列的任务。

CUDA_VISIBLE_DEVICES=0 nohup python -u run.py pair_cl 123 >> pair_cl_123.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -u run.py pair_nocl 123 >> pair_nocl_123.log 2>&1 &

pair_cl 顺序跑 d3、global。pair_nocl 顺序跑 d3_nocl、global_nocl。
若只有一张空闲卡，先跑一行，整对结束后再改卡号跑另一行。不要再同时启动下方单组命令。
每组都有独立的 runs/<实验名>_seed123/，含 best_model.pth、experiment_log.json 和 final.json。
保留原中文日志。队列在组间打印名称和完成状态。每个队列日志正常包含两次最终测试，
若已跳过某组则只显示实际执行的测试。

实时查看，Ctrl+C 仅退出查看

tail -n 15 -f pair_cl_123.log pair_nocl_123.log

查看各组的最终结果和启动状态

grep -E '\[队列\]|\[最终测试\]|Traceback|退出码' pair_cl_123.log pair_nocl_123.log

如果只需补跑一个缺失组，可从下面选择一行，在空闲卡上运行

CUDA_VISIBLE_DEVICES=0 nohup python -u run.py d3 123 >> run_d3_123.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 nohup python -u run.py global 123 >> run_global_123.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 nohup python -u run.py d3_nocl 123 >> run_d3_nocl_123.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 nohup python -u run.py global_nocl 123 >> run_global_nocl_123.log 2>&1 &

队列会检查已有结果的基本字段，跳过有效结果。训练中断后，已有 checkpoint 但没有完整
final.json 的目录会保留并提示。确认没有进程运行后，先改名备份对应目录，再重启队列。
不从半途 checkpoint 续训。只有空目录时可直接重启。两个队列和单组都可追加不同种子。

四、比较

四组全部完成后执行

python compare.py --seeds 123

如果只有其中一对已结束，先看该对

python compare.py --cl on --seeds 123
python compare.py --cl off --seeds 123

对 Acc 和 Fake-F1 分别计算下列值，单位为百分点

  开 CL 时的局部增益 A = d3 − global
  关 CL 时的局部增益 B = d3_nocl − global_nocl
  交互 I = B − A

I > 0 表示关 CL 时局部增益更大。若 d3_nocl 自身更低，只是 global_nocl 降得更多，
不能据此选择关 CL。若 I 接近零或跨种子的方向不稳，目前没有足够证据说 CL 掩盖了局部贡献。
I < 0 表示这批结果中开 CL 时局部增益更大。还应同时检查有局部和无局部两个条件下 CL
自身的增益。若以组件贡献为目标，请报告四组全部结果，不凭一次差距决定模型版本。

可预先固定 123、456、789 等多个种子，所有组用同一组种子。分别替换启动参数和日志名。
不同 GPU 硬件存在差异时，可在复核种子时交换两队列用卡，或者在同一张卡顺序训练。

python compare.py --seeds 123 456 789

比较程序校验同一批有序样本、标签、共同训练参数和开关设置。对四组预测逐样本联合
bootstrap 10,000 次，输出交互差的 95% 百分位区间。多种子另报均值和种子间样本标准差。
不将同一条新闻的多次预测作为独立样本。test_* 被用于选模，帖子还可能有事件相关性，
区间没有校正这些因素，结果只供探索，不能当作独立测试集上的显著性结论。

五、模型与协议

从 original_d3.py 生成 train.py，保留原始 D3 的 TV、Peak、JS、Mean + Max。
全局组保留相同的 Chinese-CLIP、LoRA、双向词元交叉注意力和全局特征 Et、Ev。
在原始模型完整初始化后，删除地标模块及差异网络，跳过局部增强、Sinkhorn 和关系计算。
第一层仅使用同一初值的前 1024 列，保留原偏置、512 维隐层、BatchNorm、ReLU、Dropout
和最终分类层。这是对整个 OT 关系分支及其参数的消融，不能单独归因于某个统计量。
无 CL 时直接计算分类 CE，完全跳过相似度矩阵和对比损失，固定仅供 CL 使用的可学习温度。
它与构建 P 的 disc_tau 是两个不同量，后者在 d3_nocl 中仍为 0.07。

所有启动命令明确指定 batch_size 32、ot_reg 0.002、seed 和 lambda_cl。原始学习率 1e-5，
LoRA 学习率双倍、rank 8、alpha 16、weight decay 0.01、标签平滑 0.1、warmup 10%、
cosine、25 轮、patience 12，默认不启用增强。完整 train_* 训练，test_* 逐轮按 Fake-F1
严格提升保存最佳，最终重载同一集合。原空值和 Null 图像路径仍为
/mnt/data/xuxiaobao/weibo/image_place.jpg。原模型目录 /home/xuxiaobao/data/chinese_clip_model。
注意原始参考文件自身的默认 seed 和 ot_reg 不同，使用本目录的 run.py 作为训练入口。

六、验证范围

本地用随机小型 Chinese-CLIP、CPU PyTorch 2.8.0、POT 0.9.3、Transformers 4.45.2。
以下两个脚本已通过，分别检查真实前向和梯度，以及两轮模拟训练的保存、重载和结果比较。
它们不需要读取真实微博数据或预训练模型。运行时建议依次执行。

python test_cpu.py
python test_protocol.py

严格 d3 与原脚本在同一合成批次的预测、梯度及 AdamW 一步更新相同。四组初始 Et、Ev
相同。全局组不调用 OT，保留交叉注意力及 LoRA 梯度。两个无 CL 组的损失与 CE 一致。
另用模拟训练程序检查了队列顺序、空目录重试、已有结果跳过及并发保护。合成预测核对了
交互符号、联合采样及错配拒绝。未在 Linux 堡垒机、真实微博或 GPU 上运行，尚无新实验分数。
