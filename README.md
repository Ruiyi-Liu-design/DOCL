# DOCL

Diffusion-Ordered Contrastive Learning for Tabular Anomaly Detection.

本仓库维护当前 DOCL 实现、24 个数据集、主表对照算法和 IJAR 论文源码。
论文固定编辑 `paper/main.tex`，编译输出 `paper/main.pdf`。

## 目录

```text
DOCL/
├─ run_unified_benchmark.py   # 统一实验入口
├─ analyze_results.py         # 独立指标复算、配对差值、稳定性与耗时
├─ docl_fixed_params.json     # 当前固定配置，种子 42/43/44
├─ docl_paper_studies.json    # 六项消融与 8×7 参数敏感性配置
├─ requirements.txt
├─ README.md
├─ AGENTS.md
├─ data/
│  ├─ *.mat                  # 当前 24 集，未划分的原始特征和二元标签
│  ├─ source_csv/            # 原始 CSV 导入位置及说明
│  └─ schemas/               # 数据来源、字段、标签、SHA256 和划分校验
├─ model/                    # DOCL 网络、损失、训练与 R49 评分
├─ baselines/                # 当前主表的 8 个对照及匹配 DDAE 接口
├─ utils/                    # 数据、环境、计时、保存、校验和续跑
├─ vendor/                   # 带来源记录的基础实现
├─ scripts/                  # 本地导入、服务器、Windows 和 Slurm 入口
├─ tests/                    # 协议、汇总与失败保留检查
├─ results/                  # 运行时生成，完整格式见该目录 README
├─ paper/
│  ├─ main.tex
│  ├─ references.bib
│  ├─ figures/               # 当前矢量 SVG 图源
│  ├─ tables/                # 当前表格 LaTeX 源码
│  └─ tools/                 # 论文构建和图源转换工具
└─ notes/                    # 当前配置、来源和迁移验证记录
```

## 环境

使用 Python 3.12。先安装与机器匹配的 PyTorch 2.5.1（记录环境为 CUDA 12.4），再安装：

```sh
python -m pip install -r requirements.txt
```

VAE 和 DeepSVDD 使用独立的 TensorFlow/PyOD 环境：

```sh
python -m venv .venv-pyod
.venv-pyod/bin/python -m pip install -r vendor/PyOD/requirements.txt
```

Windows 将上面的解释器改为 `.venv-pyod\Scripts\python.exe`。
运行时用 `--pyod-python PATH` 指定；也可设置 `DOCL_PYOD_PYTHON`。

## 核验和运行

```sh
# 列出当前 24 集；核验全部数据和 72 份划分
python run_unified_benchmark.py --list
python run_unified_benchmark.py --verify

# 查看当前主表完整运行计划；不启动训练
python run_unified_benchmark.py --all-methods

# 当前主表：24 集 × 3 种子 × 9 方法
python run_unified_benchmark.py --name main_table --all-methods --device cuda --run

# 默认配对：同主表设置的 DDAE 重构对照与完整 DOCL
python run_unified_benchmark.py --name matched_ablation --run

# 仅运行指定方法、数据集和种子
python run_unified_benchmark.py --name example --dataset old__glass --seed 42 --method DOCL --run

# 核验成功记录并接续未启动项；失败或中断尝试保留，自动跳过
python run_unified_benchmark.py --name main_table --all-methods --device cuda --run --resume

# 从原始评分复算指标并检查覆盖
python analyze_results.py results/main_table
```

当前主表方法是 **DOCL、AE、VAE、DeepSVDD、DRL、DIF、DAE、DDPM、DDAE-C**。
`DDAE` 是额外的同设置重构对照，与 `DDAE-C` 分开保存。各 baseline 沿用自己的固定配方。

DOCL 使用 λ=0.1、c=0.25、学习率 0.002、宽度 1024/512、β 末端 0.02；
100 总轮包含 20 轮辅助目标预热，使用 R49 评分和 A/B 两组评分噪声。
DDAE 对照使用相同骨干、学习率、噪声日程和评分，排序权重为零。
实际配方与来源见 [notes/protocol.md](notes/protocol.md) 和各适配器的 `PARAMETERS`。

数据沿用论文实验的原协议：保留输入 dtype，对完整原始 X 归一化，然后按 NumPy legacy 随机流程划分。
正常样本的一半用于训练；其余正常样本和全部异常样本用于测试。实际行索引写入每个 seed 的 `split.json`。
每集内先平均 A/B，再平均三个种子，最后对数据集等权平均。AP 与梯形 PR-AUC 分开报告。

成功产物在续跑前核对哈希；失败和中断记录保留在 `.方法名.inprogress/`，不会自动重试。
汇总同时输出覆盖和失败表，覆盖不完整的方法不生成全范围平均值。
运行目录的配置、源码哈希和环境记录必须匹配，才能继续。

## 论文

```sh
python -m pip install -r paper/requirements.txt
python paper/tools/build_paper.py
```

需在 PATH 中安装 Tectonic。图件由当前 SVG 源文件生成编译用 PDF。
GitHub 保存当前源码、固定数据、来源记录和与论文逐项对应的结果包；主表 DOCL 最终模型通过 Releases 提供，论文 PDF 和运行日志在本地生成。
后续在同一份 `paper/main.tex` 上修改和编译，不增加编号版本目录。

## 论文结果

已报告结果集中保存在 [results/paper/](results/paper/README.md)，包括逐数据集、逐种子与 A/B 指标，
主表、消融、参数敏感性、ROC 曲线和秩比较的源数据，以及原始评分、标签、行索引和审计记录。
该目录是论文证据包；其他 `results/<实验名称>/` 是本地运行生成的目录。

```sh
# 从已发布原始评分复算，并逐项核对当前论文表格
python scripts/verify_paper_results.py
```

## 消融与参数敏感性复现

完整实验代码、冻结配置和批量入口已包含在本仓库，详见 [复现说明](notes/paper_studies.md)。
各方案与主表共用 24 集、100 总轮、42/43/44 和 R49 A/B。

```sh
# 只查看计划；六项消融和 56 点网格合并后为 61 个独立方案
python run_unified_benchmark.py --study paper --name paper_studies

# 实际运行，然后独立复算指标、配对差值和覆盖
python run_unified_benchmark.py --study paper --name paper_studies --device cuda --run
python analyze_results.py results/paper_studies
```

`--study ablation` 单独运行六项消融，`--study sensitivity` 单独运行 56 点网格。
`--arm` 可选择具体方案，`--resume` 核验成功产物并接续未启动项。
合并入口共用完整 DOCL 对照，避免在两项研究之间重复训练它。
如需验证实际运行设备上的实现，可运行 `python scripts/verify_paper_studies.py --device both`；
该命令使用合成数据执行完整 100 轮 CPU/CUDA 参考对照，不训练论文数据集。

## 预训练模型

[下载主表 DOCL 模型包（154.4 MiB）](https://github.com/Ruiyi-Liu-design/DOCL/releases/download/docl-main-models/DOCL_main_models.zip)，
或查看 [Release 页面与校验文件](https://github.com/Ruiyi-Liu-design/DOCL/releases/tag/docl-main-models)。
模型包包含当前主表 24 集 × 42/43/44 三种子的 72 份最终 100 轮权重，使用上面的 DOCL_K04 固定配置。
A/B 评分共用各训练种子的同一份模型。包内提供配置、数据集与模型映射、SHA-256、加载示例和核验脚本。
解压并安装仓库依赖后，可在任意目录执行：

```sh
python /path/to/DOCL_main_models/verify_models.py --repo /path/to/DOCL
```

此命令核对文件和来源哈希，并逐个检查模型严格加载、最终参数及 CPU 前向输出，不启动训练。
模型包信息见 [notes/pretrained_models.json](notes/pretrained_models.json)。
原始权重约 166.4 MiB；二进制文件存放在 Release 附件中，不加入 Git 提交历史。

## 验证

```sh
python -m unittest discover -s tests -v
```

数据来源与字段见 [data/schemas/README.md](data/schemas/README.md)。
迁移与等价检查见 [notes/README.md](notes/README.md)。
