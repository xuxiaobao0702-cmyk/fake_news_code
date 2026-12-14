D3 方向证据实验 v2  |  微博  |  先看 main 与 d3、plain、unsigned

一、上传后运行

解压 d3_direction_v2.zip，上传包含 train.py、local_relation.py 等文件的整个目录。
也可把解压后的目录提交至自己的 GitHub 仓库，再在堡垒机 clone。以下在该目录运行。
沿用能跑原 D3 的 myenv。模型与数据不在压缩包内。

conda activate myenv
python test_signal.py

有两张空闲卡时，先跑第一批

CUDA_VISIBLE_DEVICES=0 nohup bash run.sh main 123 > run_main_seed123.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash run.sh d3 123 > run_d3_seed123.log 2>&1 &

查看训练与最终结果

tail -n 30 -f run_main_seed123.log
grep -F '[最终测试]' run_main_seed123.log
python compare.py main d3 --seeds 123

上两组结束并释放显卡后，第二批运行

CUDA_VISIBLE_DEVICES=0 nohup bash run.sh plain 123 > run_plain_seed123.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash run.sh unsigned 123 > run_unsigned_seed123.log 2>&1 &

python compare.py main plain --seeds 123
python compare.py main unsigned --seeds 123

仅有一张空闲卡时，把编号改成对应卡号并依次执行。run.sh 将各组 checkpoint、
experiment_log.json 和 final.json 隔离在 runs/<variant>_seed<seed>/，同名目录已存在
时会退出以免混用检查点。重跑前将旧目录和日志改名。脚本的训练参数等价于以下示例
（直接运行的 experiment_log.json 在当前目录，推荐用 run.sh 隔离）。

python -u train.py --variant main --fusion_mode tot --dataset weibo --batch_size 32 --seed 123 --ot_reg 0.002 --save_dir runs/main_seed123

二、先回答这三个问题

1. main − d3 是新增整个分支带来的变化。d3 严格走原模型计算路径，无新增参数。
2. main − plain 比较有符号校正与普通双分布语义汇聚，两者均保留 D3 统计，
   都有 24,672 个新增参数。若 plain 同样好，不能把收益归功于显式差异。
3. main − unsigned 只将新分支中的 Q−P 换成 |Q−P|。这个差值直接检验方向。

若第二或第三项无优势，如实保留相应结果。历史 93.99% 不是同期对照。
上次全面替换版 main 92.6353%、d3_stats 93.5872% 来自另一个训练框架。
当时全局注意力的 padding 细节有差异。本版保留用户原始 D3 的行为，需重训 d3。

三、可选对照。下面为前台串行命令，可选择所需行

CUDA_VISIBLE_DEVICES=0 bash run.sh capacity 123
CUDA_VISIBLE_DEVICES=0 bash run.sh ot_stats 123
CUDA_VISIBLE_DEVICES=0 bash run.sh no_landmark 123
CUDA_VISIBLE_DEVICES=0 bash run.sh row_ot 123

python compare.py main capacity --seeds 123
python compare.py plain ot_stats --seeds 123
python compare.py main no_landmark --seeds 123
python compare.py main row_ot --seeds 123

capacity 仅用 TV/Peak/JS，MLP 3→628→32，再做相同池化和读出。多 24,688 个参数，
比 main 多 16 个。它检验扩宽统计网络的效果，没有重复填充输入，也不等价于等算力。
ot_stats 与 plain 共用 P、Q 的语义汇聚，仅把 TV/Peak/JS 换成 Q 下的平均运输代价、
最大概率、归一化熵。检验 D3 统计相对普通 OT 统计的贡献。它是新对照，未复刻缺失的
历史 D0，也不能排除网络从 Q、P 中隐式学出差异。main 对 ot_stats 改了两处，勿当单因素。
no_landmark 改用原始增强词元和图像块的欧氏距离，仍按最大代价归一化并做 Sinkhorn。
原地标参数保留但不参与此组前向，参数统计的总数仍包括它。几何和代价分布会随之改变。
row_ot 保留地标、代价和 reg，使用 T_i = a_i softmax(-C_i/reg)，仅移除列边缘约束。
它检验全局运输约束，并未去掉所有匹配。相同 reg 在不同代价上不保证相同熵。

四、组件怎样工作

保留地标 OT 的逐词分布 Q、语义相似度分布 P 和原 TV/Peak/JS→MLP→Mean+Max→32 维。
新的局部语义分支共享 512→32 投影。令 x 为投影后归一化的词元，V 为相同处理的图像块，
LN 为不带仿射参数的 LayerNorm，⊙ 表示逐维相乘。对每个有效词元计算

  语义参照    x ⊙ LN(P V)
  方向证据    x ⊙ [TV · LN((Q−P) V)]

两部分拼接后经 MLP，再取均值及最大值、分别归一化，以零初始化的线性层输出 32 维增量，
加回原局部向量。分类器仍是 1056 维。先逐词交互再池化，避免先平均把不同词的分配抵消。
R 的正负指 OT 相对 P 的增配和减配，不能直接解释成新闻真假。TV 抑制接近零的残差。
Q=P 时第二项消失，第一项仍是普通语义。plain 的第二项改为 x ⊙ LN(Q V)，无 TV 门控。
main 相对 plain 同时有差分和 TV 缩放，方向归因以 unsigned 为准。
零初始化使 main 初始输出与 D3 一致，第一次非零学习率更新先训练读出层。
原始优化器创建前安装分支，恢复随机数状态，避免打乱共用权重初始化及后续数据顺序。

五、结果怎么看

final.json 只在微博最终重载后生成。它保存有序样本指纹、标签、预测、最佳轮次和协议。
compare.py 核对两组样本、顺序、参数和种子，再列出改对与改错数、Acc 与 Fake-F1 差、
逐种子配对 McNemar 检验和 Fake-F1 差的 10,000 次配对 bootstrap 区间。
额外报告同一模型临时关闭新增残差后的预测，以及增量与 D3 向量范数比的中位数和 P90。
关闭分支只是在同一权重下诊断模型依赖，不能代替重训。范数大也不等于对分类有帮助。
若改对与改错几乎一样，分支改变了决策但净增益很小。若关闭分支几乎不改判，
说明在当前检查点它很少改变分类结果，应结合范数和独立重训判断。

多种子复核可预先固定 123、456、789，每个种子各组均跑，报告全部结果。示例

for s in 456 789; do
  for v in main d3 plain unsigned; do
    CUDA_VISIBLE_DEVICES=0 bash run.sh "$v" "$s" > "run_${v}_seed${s}.log" 2>&1 || break 2
  done
done
python compare.py main d3 --seeds 123 456 789
python compare.py main plain --seeds 123 456 789
python compare.py main unsigned --seeds 123 456 789

test_* 每轮按 Fake-F1 选模，最终重载同一集合。所有统计仅作探索，未经选模和多重比较校正。
同一事件中的相关帖子也可能使逐样本区间偏窄。多种子不能消除选模偏差，数值不能作为
独立测试显著性证据。单种子 1996 条上一个样本仅对应约 0.05 个百分点。

六、复核材料

original_d3.py 是找回的原始文件，字节未改。其命令行默认 seed=42、ot_reg=0.1，单独运行
必须显式用 --seed 123 --ot_reg 0.002。新版 train.py 和 run.sh 默认都使用 123、0.002。
微博四个 CSV 保持 /mnt/data/xuxiaobao/weibo/ 下 train_ 与 test_ 的 rumor/nonrumor 文件。
原空值或 Null 仍用 /mnt/data/xuxiaobao/weibo/image_place.jpg。模型目录保持
/home/xuxiaobao/data/chinese_clip_model。原数据过滤、注意力、LoRA rank 8、alpha 16、
CE 平滑 0.1、CL 系数 0.1、基础 lr 1e-5、LoRA 2 倍、weight decay 0.01、warmup 10%、
cosine、25 轮、patience 12、batch 32、disc_tau 0.07 保留。原 [Train]、[Valid]、
保存最佳及 [最终测试] 显示保留，新增组仅在原来的模型说明行写出实际变体。

python test_signal.py
python test_model.py
python test_protocol.py
python probe_scale.py

见 CHECKS.txt 的执行范围和限制。跑正式训练不依赖诊断脚本或 previous_branch.py。
本地未接入服务器数据、预训练权重及 GPU，未完成微博训练。代码包不包含这些资源。

相关文献
UNITER 以 OT 进行词与图像区域对齐  https://arxiv.org/abs/1909.11740
CFFN 在多模态假新闻检测中区分高低相关词区对  https://arxiv.org/abs/2311.01807
已有研究为细粒度对齐与局部不一致建模提供依据。这里的差分、逐词相乘与残差融合是
为 D3 设计的待检验组合。未做完整新颖性检索，不能声称首创，也不能用论文代替本次实测。
