# DOCL / IJAR

本仓库保留当前 DOCL 算法源码和 IJAR 论文源码。

| 目录 | 内容 |
| --- | --- |
| [src/](src/README.md) | DOCL 训练、原始 R49 评分及配对的重构参照实现 |
| [manuscript/](manuscript/README.md) | 固定维护的 `IJAR.tex`、参考文献、期刊样式和当前图形源文件 |
| [docs/datasets.csv](docs/datasets.csv) | 当前 24 个选定的数据集及输入来源 |
| [docs/source_integrity.json](docs/source_integrity.json) | 冻结算法源码的来源与 SHA-256 |

## 当前算法设置

DOCL 使用 λ = 0.1、c = 0.25、学习率 0.002、隐藏层宽度 1024/512、扩散末端 β = 0.02 和 R49 评分。训练共 100 轮，前 20 轮为重构预热；训练种子为 42、43、44，分别使用 A/B 两组评分噪声。`--method DDAE` 是同设置的重构参照，不是 DDAE-C。

使用 Python 3.12。先安装适配设备的 PyTorch，再安装固定依赖：

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r src/requirements.txt
python src/run_one.py --help
python src/run_one.py /path/to/dataset.npz results/docl42 --method DOCL --seed 42 --device cuda
```

输入 NPZ 包含二维特征 `X` 和二元标签 `y`（0 正常、1 异常），保留原始特征 dtype 和行序。源码按原协议先归一化全体 X，再划分正常训练样本和测试样本。数据准备、配对运行和聚合规则见 [源码说明](src/README.md)。

## 论文编辑与编译

以后统一编辑 [manuscript/IJAR.tex](manuscript/IJAR.tex)，编译为本地 `manuscript/IJAR.pdf`。文件名和路径固定，不再新增编号版本。

安装 [Tectonic](https://tectonic-typesetting.github.io/) 并放入 PATH，然后运行：

```sh
python -m pip install -r manuscript/requirements.txt
python manuscript/build.py
```

GitHub 保存算法、LaTeX 和 SVG 源文件。编译产生的 PDF、日志、实验数据、模型和旧版交付包由 `.gitignore` 排除。历史提交可从 Git 记录查阅。
