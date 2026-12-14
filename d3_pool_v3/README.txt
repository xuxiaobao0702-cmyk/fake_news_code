D3 v3  |  词元加权聚合实验

最快开始

将整个 d3_pool_v3 目录放在原 GitHub 仓库 fake_news_code 的根目录，与 d3_direction_v2 同级。
若上传的是解压后的目录，进入堡垒机按以下顺序操作。

cd /home/xuxiaobao/fake_news_project/checkpoints/fake_news_code
git pull --ff-only origin main
cd d3_pool_v3
conda activate myenv
python test_pool.py

如果 GitHub 里只有 d3_pool_v3.zip，在仓库根目录先执行下面这行，再进入目录。

python -m zipfile -e d3_pool_v3.zip .

第一批建议用两张空闲卡跑 main 和 no_prior。只有一张空闲卡就改成相同的卡号，依次运行。

CUDA_VISIBLE_DEVICES=0 nohup python -u run.py main 123 >> run_main_seed123.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -u run.py no_prior 123 >> run_no_prior_seed123.log 2>&1 &

tail -n 30 -f run_main_seed123.log
tail -n 30 -f run_no_prior_seed123.log

Ctrl+C 退出 tail。等两份日志都出现 [最终测试] 且进程结束，再执行

python compare.py main no_prior --seeds 123

run.py 与 bash run.sh 接受相同的位置参数。每种设置在 runs/<版本>_seed<种子>/ 下单独
保存 best_model.pth、experiment_log.json 和 final.json。已有文件时拒绝覆盖，空目录可以重用。
“>>”会追加日志。如果同名进程启动失败，查看日志末尾。不要在已有结果目录直接重跑。

实验要回答的问题

上次方向实验中，main 和 unsigned 都是 93.0361%，两组之间纠正和退化各 23 条。
此次从原始 D3 开始，移除 v2 的方向语义分支。将原来的逐维最大值换成按词元加权的汇总。
32 个通道使用同一个词元权重，保留全句均值和原始 64→32 读出。结构上有两个可开关的因素。

组名        显式差异加分    尺度校正      新增参数
main             有             有          16,544
no_prior         无             有          16,544
no_norm          有             无          16,544
attn             无             无          16,544
d3          原始 Mean + Max                      0

main 对 no_prior 只检验差异加分。两组都能看到词元语义以及 TV/Peak/JS，也都做尺度校正。
main 对 no_norm 只检验校正。no_norm 对 attn 可以复核在普通尺度下加分是否有效。
no_prior 对 attn 可以复核无加分时校正的作用。main 对 attn 是两个因素的联合效果。
main 对 d3 看总体收益，包括从 Max 切换到注意力的影响，不能用于单个组件归因。
no_prior 仍有 D3 统计，不能在论文中称为“去掉全部关系差异”。no_norm 仅去掉新校正。

第二批，复核尺度与普通注意力

CUDA_VISIBLE_DEVICES=0 nohup python -u run.py no_norm 123 >> run_no_norm_seed123.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -u run.py attn 123 >> run_attn_seed123.log 2>&1 &

python compare.py main no_norm --seeds 123
python compare.py no_norm attn --seeds 123
python compare.py no_prior attn --seeds 123
python compare.py main attn --seeds 123

复用严格原始 D3，下面两条路线任选一条

如果保留了原 D3 由 torch.save(model.state_dict(), ...) 保存的最佳权重，核对旧日志中
数据、种子、batch、ot_reg、训练设置及选模方式。本条命令只评估一次，不重新训练。
把示例路径换成实际的原 D3 权重路径，不能用 v2 的 main 或 unsigned 权重。

CUDA_VISIBLE_DEVICES=0 python -u eval_d3.py "/path/to/original_d3/best_model.pth" --seed 123

不知道最佳轮次可省略 --epoch。文件本身无法证明历史训练设置，也无法区分参数形状
相同的无参数算法。历史权重会标记来源，协议或来源不确定时仅作参考。
如果没有可核实的权重，使用严格基线重新训练

CUDA_VISIBLE_DEVICES=0 nohup python -u run.py d3 123 >> run_d3_seed123.log 2>&1 &

两条路线共用 d3_seed123 目录。完成后运行

python compare.py main d3 --seeds 123

遇到值得复核的结果，可事先固定配对种子，例如 123、456、789。把 run.py 后的种子和
日志文件名一起替换，所有要比较的组跑齐相同种子。不要只挑最好的种子。

python compare.py main no_prior --seeds 123 456 789

怎么看结果

先看 Fake-F1 和 Acc 的方向，再看改对、改错条数。若两者相互抵消，说明有改判但净收益小。
同一检查点临时去掉某项，或切回 Mean + Max，只诊断当前模型的依赖程度，不能代替重训。
权重 TV 表示两个词权重分布的差距，取值 0 到 1。有效词数 = 1 / Σ权重²，除以实际参与
聚合的非 padding 词元数得到有效词占比。接近 100% 表示接近均匀，不能直接推断准确率。
若 main 与 no_prior 持续持平，不应把显式加分列为已验证贡献。若 main 只赢过普通 attn，
需要查明收益来自加分、校正还是两者组合。即便改判增多，也要看是否净改对。

配对比较会检查样本顺序、标签、协议和版本，输出逐种子精确 McNemar 检验和 10,000 次
配对 bootstrap 的 Fake-F1 差区间。test_* 已参与选模，且同事件样本可能相关，结果只供探索。
多种子共享相同样本，不能直接合并为独立观测。不可将这些结果写成独立测试的显著性证据。

实现细节

每个有效词元仍使用 [TV, Peak, JS, 0] 和原 feature_mlp 得到 h_i。在同一新闻内，对
TV、Peak、JS/log(2) 分别减去列均值，再除以 sqrt(列总体方差 + 0.0001)，得到 z_i。
四个注意力模型用相同的 515→32→1 网络读取归一化的上下文词元和 z_i，输出普通分数 a_i。
加分项 b_i = 0.5 Σ tanh(z_ij)，单个统计量最多贡献 ±0.5，三项合计在 ±1.5 之间。
主模型在词元维度 softmax(a_i+b_i)。不做硬 top-k，不假设较大的差异必然对应假新闻。

令 μ 为 h_i 的均值，w_i 为上述权重。普通加权汇总为 Σ w_i h_i。
校正时使用 μ + s Σ w_i (h_i−μ)，其中
s = sqrt[(mean(h²) + 0.00001) / (mean((h−μ)²) + 0.00001)]。
mean 覆盖该样本的所有词元和通道。实现用 (w_i−1/n) 乘中心化向量，数学等价。
该项校正的是被共同偏置淹没的相对变化。加权接近均匀时汇总仍接近 μ。校正可能放大噪声，
因此必须保留 no_norm 对照。固定数值常数来自本次设计，未用微博测试集搜索。

现有研究中，Ilse 等人在 ICML 2018 提出了可学习的注意力集合聚合
https://proceedings.mlr.press/v80/ilse18a.html
这里将有界差异加分和样本内尺度校正用于原 D3，是待验证的具体组合，不声称首创或已有效。

协议保持

使用原服务器 myenv 及 /home/xuxiaobao/data/chinese_clip_model。完整 train_rumor_data.csv
和 train_nonrumor_data.csv 训练。test_rumor_data.csv 和 test_nonrumor_data.csv 逐轮按
Fake-F1 选最佳，最终重载同一集合。原空值和 Null 仍调用 /mnt/data/xuxiaobao/weibo/image_place.jpg。
原全局交叉注意力和 padding 行为、地标、OT、分类器均保留。LoRA rank 8、alpha 16，
CE 平滑 0.1、CL 系数 0.1、lr 1e-5、LoRA 两倍 lr、weight decay 0.01、10% warmup、
cosine、25 轮、patience 12、disc_tau 0.07、默认不增强。启动器显式传 batch_size 32、
seed 123（可指定）、ot_reg 0.002、dataset weibo、fusion_mode tot。
中文训练、验证、保存和最终结果显示保持，启动说明标出实际聚合版本。脚本不上传数据。
