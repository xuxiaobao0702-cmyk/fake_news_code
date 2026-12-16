Global_noCL 全文语义和短语融合实验

一、一次启动

上传 d3_fulltext_v2.zip 到 fake_news_code 仓库根目录。保留原 d3_cl_2x2 目录。
在服务器空闲的 GPU 0 和 1 上执行以下命令。若已上传解压后的文件夹，省略解压一行。

cd ~/fake_news_project/checkpoints/fake_news_code
git pull --ff-only origin main
conda activate myenv
python -m zipfile -e d3_fulltext_v2.zip .
cd d3_fulltext_v2
nohup python -u run_all.py --gpus 0 1 --seed 123 >> suite_123.log 2>&1 &

首次启动会在第一张卡自动准备缓存，准备阶段第二张卡空闲是预期行为。
随后两张卡各跑一组，哪张先结束就接下一组。无需运行 check_bias.py，也不依赖之前的上下文缓存。
不调用任何在线模型。使用原 myenv 及其 PyTorch、torchvision、transformers、POT、pandas、
Pillow、numpy、scikit-learn。模型和数据沿用 /home/xuxiaobao/data/chinese_clip_model
与 /mnt/data/xuxiaobao/weibo。原目录、旧预测及权重不会被修改。

跟踪总进度和最后汇总
tail -n 15 -f suite_123.log

查看主实验训练曲线
tail -n 12 -f run_main_123.log

Ctrl+C 只结束查看。每个实验保留原有日志格式，写入 run_组名_123.log。
结果文件分别在 runs/组名_seed123/ 下的 best_model.pth、experiment_log.json、final.json。
已完成组可直接查看
python compare.py --seeds 123
python compare.py --seeds 123 --detail

二、各组的区别

主干均为 Global_noCL，带原 LoRA、双向交叉注意力及原分类器，关闭 D3 的 OT 和对比损失。
main          全文句段语义、图文条件融合、全文字符短语打分。
no_lex        移除字符短语打分及其权重网络，保留全文句段和图文条件融合。
no_context    移除句段编码输入和语义分支，保留全文字符短语打分及其权重网络。
plain         输入和参数量与 main 相同。普通句段注意力后加上图文表示，去掉池化前的逐通道乘性交互。
global_nocl   无新增模块。默认只读同级 ../d3_cl_2x2/runs/global_nocl_seed123/final.json。

各组独立训练。no_lex 和 no_context 完全移除对应模块，训练和预测均不接收其输入。缓存按整套
实验统一准备。plain 检验额外的图文条件交互。主实验超过旧基线只能说明整体有效，单个组件还需
看对应消融，尤其是 main 与 plain。no_context 仍可通过短语分支读全文。无后文的短微博也做句段
和短语分析。--detail 按有后文有图、有后文缺图、无后文分别报告纠正数和改错数。

三、计算方法

主干前 77 token 输入与上版一致。额外句段分支用同一份预训练 Chinese-CLIP 的冻结版本离线编码
完整 clean_text，最多 40 个正文 token 一段，尽量在后半段的标点处断开，重叠 8 token。
句段向量投影到 128 维。主干图文表示经线性投影相加得到 q。对每个句段向量 s 计算
s × (1 + tanh(q))，在此基础上学习注意力，再加 q 读出分类修正值。plain 直接在 s 上做同样的
注意力和读出。空图、Null、与占位图缩放后相同的图片，在新增语义分支关闭 q 的图像项。
原主干仍按原协议使用 /mnt/data/xuxiaobao/weibo/image_place.jpg，原 Et 和 Ev 已经有图文交互。
没有根据后文长度、配图状态选择训练记录，也不使用 16 token 的门槛。

短语分支使用完整 clean_text 的 2 至 4 字符 TF-IDF 和逻辑回归，利用训练标签学习与类别有关的
短语模式。按主干可见文本的 token 序列哈希分组，固定 seed 123 划分 5 折（与各次神经网络
训练种子分开）。每条训练样本只使用整组留出时的预测。词表、IDF 和模型均在其他训练折拟合。
测试集只做预测。与训练样本前文相同的测试记录用留出该组的模型，其余用五折决策分数均值，
分数裁剪到 ±5。正文和标签完全相同以外的相似转发、来源或事件仍可能造成偏差。
这是带额外监督式线性分类器的融合方案。报告结果时应说明组合及额外离线成本，不声称首创或纯单模型。

主干输出加上句段修正和由图文表示学习权重的短语分数。修正层初始为零，第一次前向与旧模型一致。
两个新增头使用主干特征的副本，梯度不沿副本传回主干，最终 CE 仍更新原主干。共享模块初值、
打乱顺序和 dropout 随机流配对。原版 baseline.py 与 d3_cl_2x2/train.py 字节一致。
保留完整 train_*，test_* 逐轮按 Fake-F1 严格提升选最佳，重载后在同一集合终评。batch 32，
seed 123、ot_reg 0.002（不执行 OT）、CE 平滑 0.1、LoRA rank 8 alpha 16、原始 lr 1e-5、
LoRA 双倍、AdamW 衰减 0.01、10% 预热和余弦调度、25 轮、耐心 12、关闭数据增强。
test_* 已用于选模，不能当作独立测试。单种子区间不反映训练波动，未校正重复事件和多重比较。

四、运行说明

队列检查已完成结果和缓存编号，重复启动时跳过匹配的完成组。中断后先确认没有进程运行，再改名
备份未完成目录。模型、分词器或原图文件在同一路径更换后，应备份 runs 和 fulltext_v2.npz 后
重新生成。缓存校验包括正文、标签、图片路径和行顺序，不核对同路径的原图或模型权重变化。
旧预测若缺失将只汇总新组。如需补基线，可在一张空闲卡上单独运行下方一行。
CUDA_VISIBLE_DEVICES=0 nohup python -u run.py global_nocl 123 >> run_global_nocl_123.log 2>&1 &

单卡可以使用 --gpus 0。只需要 main 与 no_lex 时可添加 --quick。每次只启动一个队列。
复核时可将种子和总日志文件名一并替换为 456 或 789。若比较跨种子基线，还需各自同种子的旧结果。
python compare.py --seeds 123 456 789 --detail

五、本地验证

python test_lexical.py
python test_cpu.py

已用合成中文、图片和小型随机 Chinese-CLIP 验证词表与标签隔离、句段覆盖和掩码、主干初始
输出与梯度等价、参数匹配、五组各两轮保存重载和配对比较。为保证随机小模型在两轮中产生正类
预测，合成流程测试单独设置正类初始偏置。正式训练和等价测试均不加该偏置。队列另做模拟测试。
未在真实微博、Linux 堡垒机和 GPU 上运行，未确认增益。
