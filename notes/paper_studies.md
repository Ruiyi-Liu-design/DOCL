# 复现论文消融与参数敏感性实验

本页对应当前 `paper/main.tex` 的消融表和参数敏感性热力图。
全部方案使用仓库内同一批 24 集、42/43/44 三种子和 A/B 评分。
配置文件为 `docl_paper_studies.json`；数据读取、划分、运行记录和指标复算共用主表入口。

## 环境与运行前核验

按根目录 README 安装 Python 3.12、PyTorch 2.5.1 和 `requirements.txt`。
原实验环境为 CUDA 12.4。消融和敏感性仅使用 DOCL 的 PyTorch 实现，不需要为这些实验启动 TensorFlow 后端。

```sh
python scripts/verify_source.py
python run_unified_benchmark.py --study paper --verify
python -m unittest discover -s tests -v
```

如需在运行设备上检验训练实现与独立参考分支：

```sh
python scripts/verify_paper_studies.py --device both
```

该检查使用 17 行合成训练样本和 11 行合成评价样本，保留真实 1024/512 宽度和完整 100 轮。
它覆盖六个消融方案及网格两端，逐项核对最终模型、优化器、训练随机流、序列化和 R49 A/B 评分。
仅有 CPU 时可用 `--device cpu`。检查结果写入本地 `results/paper_studies_proof.json`。
已执行的迁移核验记录见 `notes/paper_studies_validation.json`；代码来源见 `notes/paper_studies_source.json`。

## 固定设置与各方案

共享设置：Adam 学习率 0.002、隐藏宽度 1024/512、线性噪声日程 T=50、
β 从 0.0001 到 0.02、R49 原评分、100 总轮。
DOCL 辅助目标在第 21 轮加入，前 20 轮计入总预算。
归一化与划分沿用主表：按输入 dtype 对完整 X 归一化，再按 legacy NumPy 随机流程划分；
一半正常样本训练，其余正常样本与全部异常样本评价。原始行 ID 由 schemas 验证。

| `--arm` 名称 | 对应论文方案 | 与完整 DOCL 的区别 |
|---|---|---|
| `DDAE` | Reconstruction only | 排序权重为零，100 轮均只训练重构任务 |
| `DOCL` | DOCL, uniform | λ=0.1、c=0.25，动态间隔、共享噪声、均匀时间步配对 |
| `zero_margin` | DOCL, zero margin | 保留 λ=0.1，排序间隔为零 |
| `fixed_margin` | DOCL, fixed margin | 间隔固定为有效时间步对的动态间隔均值：0.03582575544714928 |
| `independent_noise` | DOCL, independent noise | 弱、强视图采用独立高斯噪声，保留有序时间步与动态间隔 |
| `gapcurriculum` | DOCL, curriculum | 仅替换时间步对的抽样规则，保留动态间隔与共享噪声 |

固定间隔在原 FP32 日程的全部 1,176 个有效时间步对上求均值，计算细节保留在 `model/ablation_adapter.py`。
课程采样按累积信号差将这些时间步对分成小、中、大三个各 392 对的组。
第 21 轮的三组概率为 (1/6, 1/3, 1/2)，第 100 轮为 (1/2, 1/3, 1/6)，中间线性变化。
各组内均匀抽样。原辅助时间步抽样的随机数仍被消耗，维持与完整 DOCL 的噪声可配对性。
独立强噪声和课程组别抽样分别使用 seed+4000000 与 seed+3000000 的私有随机流。

参数敏感性使用相同的均匀配对完整 DOCL，只改变 λ 和 c：

- λ：0.001、0.003、0.01、0.03、0.1、0.3、1、3。
- c：0.0625、0.125、0.25、0.375、0.5、0.75、1。

共 56 组。网格中心的 (0.1, 0.25) 在运行目录中统一命名为 `DOCL`；
其余采用 `l0.001_c0.0625` 等名称。重构、网络、总轮数、评分和数据范围不随参数组变化。

## 运行完整实验

先查看计划：

```sh
python run_unified_benchmark.py --study paper --name paper_studies
```

完整运行并复算：

```sh
python run_unified_benchmark.py --study paper --name paper_studies --device cuda --run
python analyze_results.py results/paper_studies
```

计划为 24 集 × 3 种子 × 61 个独立方案 = 4,392 个模型。
六项消融与 56 点网格共享一个 `DOCL`，它在同一运行目录中只训练一次。
此命令从头复现实验。已发表原始评分位于 `results/paper/`，不作为新运行输出写入。

只运行其中一个研究：

```sh
# 消融：24 × 3 × 6 = 432 个模型
python run_unified_benchmark.py --study ablation --name paper_ablation --device cuda --run
python analyze_results.py results/paper_ablation

# 敏感性：24 × 3 × 56 = 4,032 个模型
python run_unified_benchmark.py --study sensitivity --name paper_sensitivity --device cuda --run
python analyze_results.py results/paper_sensitivity
```

这两个命令使用不同运行目录，各自包含一个 `DOCL` 对照。需要两项研究时，优先采用前面的 `--study paper` 合并命令。
不按数据集挑选不同参数。公开结果基于已参与开发选择的 24 集，独立重新执行不会改变其选择历史。

## 小范围检查与续跑

```sh
# 一个真实数据集、一个种子、一个方案，仍然完整训练 100 轮
python run_unified_benchmark.py --study ablation --name ablation_example --dataset old__glass --seed 42 --arm fixed_margin --device cuda --run

# 网格任意已登记点；可重复传入 --arm
python run_unified_benchmark.py --study sensitivity --name grid_example --dataset old__glass --seed 42 --arm l0.001_c0.0625 --device cuda --run

# 接续原完整队列；保持原来的 study、name、dataset、seed 和 arm 选择
python run_unified_benchmark.py --study paper --name paper_studies --device cuda --run --resume
```

续跑先核对配置、环境、源码和成功产物的哈希。成功模型直接核验复用；失败与中断目录保留且不会自动重试。
单个实验目录有运行锁，防止同时启动同一个队列。进程被强制终止后若锁残留，应先确认原进程已退出，
保留中断记录，再人工处理 `.run.lock`；`.*.inprogress` 不应删除来强行重试。
实验可在 CPU 上运行，但 CPU/GPU 随机数实现与浮点行为不同；跨设备、不同库版本的数值不保证逐位等同原 CUDA 结果。

## 输出与论文核对

每个数据集/种子保存 `split.json`；各方案分别保存模型及训练记录、优化器状态、原始评分、标签、行索引、计时和指标。
`analyze_results.py` 会校验文件哈希和行 ID，用 sklearn 与独立分组阈值实现复算 PR-AUC、ROC-AUC、AP。

| 输出 | 内容 |
|---|---|
| `metrics_by_seed_bank.csv` | 每集、每方案、每种子和 A/B 的三项指标，取值 0–1 |
| `metrics_by_dataset.csv` | 先平均 A/B，再平均三种子的逐集结果及种子 SD；指标与 SD 为 0–1，AB 差字段为 pp |
| `paired_deltas_by_seed.csv` | 同集同种子的完整 DOCL 减去其他方案的配对差值，单位 pp |
| `summary.json` | 数据集等权宏均值、各种子宏均值和种子 SD；使用百分数与 pp |
| `coverage.csv` | 每项的完成、缺失、保留失败或审计失败状态 |
| `closeout.json` | 审计状态与输出文件哈希 |

仅对请求范围内完整覆盖的方案给出宏均值；缺项不填零，失败不静默剔除。
使用 `--dataset` 或 `--seed` 缩小范围后，汇总会记录实际范围，不能将其当作完整 24 集/三种子结果。
`DDAE` 对应公开结果中的 `DDAE_matched`，`DOCL` 对应 `uniform` 和网格 (0.1,0.25)；其余方案名称一致。

无需训练即可复算已经发表的全部表格、ROC 曲线与参数热力图：

```sh
python scripts/verify_paper_results.py
```

消融来源为 `results/paper/ablation/`，敏感性来源为 `results/paper/sensitivity/` 和
`results/paper/figures/parameter_heatmap.csv`。其中 PR 是梯形 AUC-PR，AP 另列。
