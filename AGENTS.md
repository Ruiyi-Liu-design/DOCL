# DOCL / IJAR 工作约定

- 维护当前版本，名称始终为 DOCL。论文固定编辑 `paper/main.tex`，表格在 `paper/tables/`，图源在 `paper/figures/`。
- 使用 `python paper/tools/build_paper.py` 编译为 `paper/main.pdf`。不创建编号版本文件或旧版本目录。
- 根入口为 `run_unified_benchmark.py`，汇总为 `analyze_results.py`。目录和职责按 README 中的结构维护。
- 当前 24 个未划分 MAT 输入及 schemas 按用户新结构要求保留。模型、运行结果、PDF、图片导出和构建日志遵循 `.gitignore`。
- DOCL：λ=.1、c=.25、lr=.002、宽度 1024/512、β 末端 .02、100 总轮含 20 轮预热、42/43/44、R49、A/B。DDAE 重构对照共用骨干设置；DDAE-C 保留自己的冻结配方。
- `model/core.py` 与 `model/docl.py` 是当前冻结实现；导入迁移记录和来源哈希见 `notes/source_integrity.json`。不因整理目录改变公式、随机流或参数。
- 保留原始行序、dtype、全 X 归一化后 legacy 划分。实际索引与 schemas 核对。先平均 A/B 和种子，再对数据集等权平均。AP 与梯形 PR-AUC 分开。
- 失败、中断与缺项必须保留；不自动重试失败、重跑成功或补零。改变实验配方需用户另行授权。
- 本仓库当前主表包含 DOCL 和八个对照；不得把其他算法改名替代对照，也不恢复历史调参配方。
- 论文修改沿用用户已审批的内容和实际实验记录。目录调整不得改变正文、数值或科学主张。
- `results/paper/` 是当前论文结果包。图表/数值更新后用 `scripts/verify_paper_results.py` 核对原始评分、覆盖、表格和哈希；只在核对通过后发布。常规运行产物继续忽略。
- 操控用户屏幕前需明确同意，优先编辑源文件和使用专用工具。
