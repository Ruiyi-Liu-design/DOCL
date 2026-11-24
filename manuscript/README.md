# IJAR

论文标题：**Diffusion-Ordered Contrastive Learning for Tabular Anomaly Detection**。

统一源文件为 [IJAR.tex](IJAR.tex)，参考文献为 [references.bib](references.bib)。后续在这两个文件上持续修改；编译输出固定为 `IJAR.pdf`。

## 编译

从仓库根目录运行：

```sh
python -m pip install -r manuscript/requirements.txt
python manuscript/build.py
```

需要 Python 3.12 和 PATH 中的 Tectonic，也可以用 `--tectonic /path/to/tectonic` 指定程序。默认生成 `manuscript/IJAR.pdf`；`--output-dir PATH` 可指定另一个本地输出目录。`--figures-only` 只生成编译用的四张图。

`figures/` 内的 SVG 保存当前定稿的矢量图形，字形使用轮廓以保持排版。构建脚本核对源文件哈希，再生成 LaTeX 所需的同名 PDF；这些 PDF 和构建日志均不提交到 GitHub。修改 SVG 后，需要同步核对并更新 `figures/sources.json` 中的哈希和尺寸。

`elsarticle.cls` 和 `elsarticle-num.bst` 为当前使用的期刊排版文件。本文源码中的章节、表格、公式和数值随当前稿保留。
