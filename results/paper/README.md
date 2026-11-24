# 当前 IJAR 论文的结果与源数据

本目录对应 [`paper/main.tex`](../../paper/main.tex)。数值单位为百分比，差值和标准差单位为百分点。
原始评分、标签、行索引和来源记录一起提供，可在不训练模型的情况下复算指标。

## 论文与文件对应

| 论文位置 | 结果文件 | 范围与汇总方式 |
|---|---|---|
| 表 I：数据集信息 | `datasets/current24.csv` | 当前主表 24 集的样本数、维数、标签计数及来源 |
| 表 II、III：ROC、PR 主表 | `main/per_dataset.csv`、`main/summary.csv` | 9 方法；`selected24=1` 是主表范围；`current24` 是对应宏平均 |
| 主表的种子与评分噪声 | `main/seed_bank.csv` | 每集、每方法、42/43/44、A/B 的 PR、ROC、AP |
| 正文的完整 52 集比较 | `datasets/full52.csv`、`main/` | 同一配置的完整已评估数据池；`full52` 宏平均单列 |
| 表 IV：混合训练 | `mixed/seed_bank.csv`、`mixed/per_dataset.csv`、`mixed/summary.csv` | 当前 24 集，DOCL 与 DDAE-C；全部无标签样本训练并对同一批样本评分 |
| 表 V：消融 | `ablation/` | 同主表设置的完整 DOCL、重构对照、零间隔、固定间隔、独立噪声及课程采样 |
| 图 1：方法示意 | `../../paper/figures/framework.svg` | 概念图；不是实验测量结果 |
| 图 2：ROC 曲线 | `figures/roc_vertices.zip` | 24 集 × 9 方法；seed42、bank A；包含每个实际阈值处的坐标 |
| 图 3：秩比较 | `figures/critical_difference.json` | 逐集秩、平均秩、Friedman、Iman–Davenport、Nemenyi 和配对区间 |
| 图 4：参数热力图 | `figures/parameter_heatmap.csv`、`sensitivity/` | 24 集 × 8 个 λ × 7 个 c；每格由三种子和 A/B 平均 |

`paper_map.json` 提供机器可读映射；`manifest.json` 绑定当前论文、图源、表格和本结果包的 SHA-256。
`verification.json` 记录此次校验数量。若后续正文或结果改变，须重新核对并封存。

## 指标与复算

异常为正类。`PR` 是梯形 AUC-PR；`AP` 是按召回增量加权的 average precision，二者分开保存。
每个数据集、方法和训练种子先分别计算 A/B 指标，再平均两组指标；之后平均三个种子，最后等权平均数据集。
主表单元格的标准差来自该集的三个种子均值。消融和混合训练的 `*_macro_seed_sd_pp` 来自三个种子宏平均。
`*_average_dataset_sd_pp` 是逐集种子标准差的平均，与宏种子标准差不同。

排名使用未四舍五入的均值，并列取中间秩；严格第一要求大于其余全部方法。
具有确定性评分的方法可能只有一个原始评分向量；`raw_score_index.json` 的 `score_keys` 记录 A/B 实际使用的数组，不能把重复向量解释成两次独立随机评分。

```sh
# 在仓库根目录运行；只读校验，不训练，不下载
python scripts/verify_paper_results.py
```

该命令检查文件哈希、覆盖、原始评分与行 ID，使用 sklearn 和独立的分组阈值实现复算 PR、ROC、AP，
并核对当前 LaTeX 表格的数值与主表标记、216 条 ROC 曲线和 1,344 个热力图格子。
需要仓库 `requirements.txt` 中的 NumPy、SciPy 和 scikit-learn。

## 原始文件与复用

- `raw/` 中的 ZIP 保留原始评分 NPZ 的完整字节；每个 NPZ 含评分、标签和原始行索引。按研究和数据集或 λ 分包。
- `raw_score_index.json` 把每条指标记录关联到 ZIP 条目、原始评分哈希和收据。
- `datasets/main_splits.zip` 保存主实验的实际划分；`datasets/mixed_splits.zip` 保存混合实验的全行训练/评分对应。
- `provenance/receipts.zip` 保存模型完成记录，含来源哈希。模型权重和完整运行日志保留在本地实验目录，未放入 Git。
- `provenance/` 中的原始协议、终审记录、环境和图件核对记录保留各自来源。
- 消融中的完整 DOCL 和敏感性网格的 `(λ,c)=(0.1,0.25)` 复用同一批主表结果，不计为新的独立训练。

主表 DOCL 使用 K04：λ=0.1、c=0.25、学习率 0.002、宽度 1024/512、β 末端 0.02、R49、100 总轮含 20 轮预热。
重构消融共用这些设置，移除排序目标。其余消融各只改变对应设计。
敏感性水平为 λ∈{0.001,0.003,0.01,0.03,0.1,0.3,1,3}，c∈{0.0625,0.125,0.25,0.375,0.5,0.75,1}。
主表对照保留各自冻结配方，详见 `provenance/methods.md`。混合训练沿用 DOCL 与 DDAE-C 各自的主表配方。

`coverage.json` 分别记录各研究的覆盖和缺项。当前论文结果与历史搜索失败分开记录；失败不补零。
主表数据集和配置曾参与开发选择；完整 52 集结果一并保留。混合训练是同批样本拟合和评分的 transductive 实验。
混合训练保留了 Landsat、DDAE-C、seed43 在完成 100 轮后评分时发生的 CUDA 失败；用户授权的独立补跑及原尝试映射见 `mixed/closeout.json` 和 `provenance/current24_mixed.zip`。原尝试不拼接、不删除。
数据来源与已有处理信息见各数据集清单，原始输入的使用条件沿用其提供者。

## 维护

`scripts/export_paper_results.py` 是从本地原始实验档案整理该包的维护入口；普通使用者无需这些本地路径。
更新结果时先完成独立复算及论文一致性核对，再运行 `verify_paper_results.py --seal`。
原始收据内的 Windows 路径只用于追溯；公开包的验证和读取使用仓库相对路径。
