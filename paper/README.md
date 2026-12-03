# IJAR

论文标题：**Diffusion-Ordered Contrastive Learning for Tabular Anomaly Detection**。

统一源文件为 [main.tex](main.tex)，参考文献为 [references.bib](references.bib)。后续在这两个文件上持续修改；编译输出固定为 `main.pdf`。

## 编译

从仓库根目录运行：

```sh
python -m pip install -r paper/requirements.txt
python paper/tools/build_paper.py
```

需要 Python 3.12 和 PATH 中的 Tectonic，也可以用 `--tectonic /path/to/tectonic` 指定程序。默认生成 `paper/main.pdf`；`--output-dir PATH` 可指定另一个本地输出目录。`--figures-only` 生成三张正文图及一张保留的历史 ROC 图。

`figures/` 内的 SVG 保存当前定稿的矢量图形，字形使用轮廓以保持排版。构建脚本核对源文件哈希，再生成 LaTeX 所需的同名 PDF；图形中间 PDF 和构建日志不提交到 GitHub，当前主稿 `main.pdf` 随用户同步指令一并提交。修改 SVG 后，需要同步核对并更新 `figures/sources.json` 中的哈希和尺寸。

`elsarticle.cls` 和 `elsarticle-num.bst` 为当前使用的期刊排版文件。本文源码中的章节、表格、公式和数值随当前稿保留。

Tectonic 首次运行需要下载其排版资源包。资源未缓存且网络不可用时，可在 `paper/` 目录使用已安装的 TeX Live：

```sh
latexmk -xelatex -halt-on-error -interaction=nonstopmode main.tex
```

该方式直接使用已有矢量图 PDF；修改图源后先运行 `python paper/tools/build_paper.py --figures-only` 更新图形。

图 3 的字体与紧凑布局由 `python paper/tools/render_parameter_sensitivity.py` 从已有 `results/paper/figures/parameter_heatmap.csv` 生成，使用 `paper/requirements.txt` 中的依赖。该命令只绘制已保存数据，不训练或重新评分。生成后再编译主稿。
