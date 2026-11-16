# DOCL 实验交付

## 最新论文：v24（2026-11-16）

- [论文 PDF](versions/v24/manuscript/DOCL_IJAR_new24_v02style_20261116_v24.pdf)
- [版本说明、数据与复现材料索引](versions/v24/README.md)
- [可编辑 LaTeX 源文件](versions/v24/manuscript/latex/)
- [图 4：二维数值热力图 PNG](versions/v24/manuscript/latex/figures/DOCL_sensitivity_K04_8x7_heatmap_20261116.png)

v24 使用确认后的二维参数敏感性热力图：24 个面板，每个面板为 8×7 网格并标出 AUC-ROC 数值。当前主表比较 DOCL 与 AE、VAE、DeepSVDD、DRL、DIF、DAE、DDPM、DDAE-C 共 9 种方法；混合训练分析比较 DOCL 与 DDAE-C。完整设置和证据范围见版本说明。

## 根目录训练入口：早期 v8 实验

下列入口和 `paper/` 目录保留早期 v8 的 11 方法实验，不是 v24 全部实验的统一重跑入口。v24 的源文件、当前消融和敏感性数据，以及适用的共享复现材料均由上面的版本索引链接。

早期统一入口覆盖 11 种方法，使用其对应的 24 个选定的数据集和 42/43/44 三个种子。每个数据集与种子的所有方法共享划分记录。训练型方法采用该版主表记录的 100 轮预算，kNN 和 DTE-NP 按原实现拟合训练参考集。

## 安装与核验

使用 Python 3.12。GPU 运行需要能识别 CUDA 的 PyTorch 2.5.1 环境。

```sh
python -m pip install -r requirements.txt
python -B run_unified_benchmark.py --list
python -B run_unified_benchmark.py --verify
python -B -m unittest discover -s tests
```

`--verify` 校验未划分 MAT 数据、全量 X 归一化、训练与测试行号及测试标签。划分采用 NumPy legacy RNG。每个种子用半数正常样本训练，测试包括其余正常样本和全部异常样本。

### VAE、DeepSVDD 与 kNN 的独立环境

这三种方法由统一入口调用固定版本的 PyOD 子进程，并在 CPU 上执行。使用同一台机器上的 Python 3.12 创建独立环境，在项目根目录运行以下命令。

Windows PowerShell

```powershell
python -m venv .venv-pyod
.\.venv-pyod\Scripts\python.exe -m pip install -r vendor/PyOD/requirements.txt
```

Linux

```sh
python -m venv .venv-pyod
.venv-pyod/bin/python -m pip install -r vendor/PyOD/requirements.txt
```

若已有符合版本要求的环境，传入 `--pyod-python PATH` 或设置 `DOCL_PYOD_PYTHON`。统一入口会在执行前检查版本，并把子进程的环境写入 `environment.json`。

## 运行与汇总

```sh
python -B run_unified_benchmark.py
python -B run_unified_benchmark.py --name main_table --device cuda --run
python -B analyze_results.py results/main_table
```

默认命令打印实验计划。可用 `--dataset ID` 和 `--seed 42` 缩小范围。中断后，用相同参数加 `--resume` 校验并跳过完整记录，继续缺少的方法。实验退出后若硬中断留下 `.run.lock`，确认该进程已退出后可删除锁文件再续跑。

默认选择 DDAE 与 DOCL。用 `--method` 单独选择方法，用 `--extra-method` 在默认配对上增加方法。两个选项各自支持重复指定。`--all-methods` 选择整张主表。

```sh
python -B run_unified_benchmark.py --name icl_letter --dataset old__letter --seed 42 --method ICL --run
python -B run_unified_benchmark.py --name all_main_table --all-methods --device cuda --run
python -B analyze_results.py results/all_main_table
```

DTE-NP 固定在 CPU 上执行。ICL 的训练视图按原实现暂存于实验目录，方法完成后清理。各对照方法的实现和原实验记录见 `notes/other_baseline_sources.md`。

从项目根目录提交 Slurm 作业时运行 `sbatch scripts/run_slurm.sh --name main_table --run`。服务器也可运行 `bash scripts/run_server.sh --name main_table --device cuda --run`。

`results/<实验名>/` 保存配置和环境信息。每个 `<数据集>/seed<种子>/` 保存共享的 `split.json`，方法子目录保存模型状态或拟合参考、两个评分向量及标签、耗时、指标和校验值。各方法保留原评分种子。主表中共用确定性分数的算法只实际评分一次，两组记录共用该向量。汇总从逐样本分数重新计算 AP、ROC-AUC 和梯形 PR-AUC，先平均 A/B，再平均种子，最后对数据集等权平均。选入 DDAE 与 DOCL 时，汇总另存两者的配对差值。训练与评分耗时按实际执行次数统计。

论文 PDF、LaTeX 源文件和图表均对应 2026-11-09 的 v8 审阅稿，位于 `paper/`。编译论文和生成图表的命令见 `paper/tools/README.md`。`paper/tables/main_all_methods_seed_bank.csv` 保存主表全部 1,584 条数据集、方法、种子和评分组指标。重新运行产生的模型、逐样本分数和耗时保存在 `results/`。
