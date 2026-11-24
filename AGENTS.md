# DOCL / IJAR 工作约定

- 本仓库仅维护当前算法和论文源码；后续论文统一称为 IJAR。
- 论文固定编辑 `manuscript/IJAR.tex`，使用 `python manuscript/build.py` 编译为 `manuscript/IJAR.pdf`。不再新建编号版本文件或版本目录。
- GitHub 只提交源码及必要配置、来源记录。PDF、图像导出、原始数据、模型和构建产物遵循 `.gitignore`，不重新加入。
- 当前算法入口为 `src/run_one.py`。`src/core.py`、`src/experiments/docl.py` 及其 vendor 依赖是冻结实现，来源哈希记录于 `docs/source_integrity.json`。
- 训练设置为 λ=0.1、c=0.25、学习率 0.002、宽度 1024/512、β 末端 0.02；100 总轮含 20 轮 DOCL 预热，配对种子 42/43/44、R49 与 A/B 评分。
- 保留原始行序、全量 X 归一化及原 NumPy legacy 划分。每个数据集内先平均 A/B，再平均种子，最后对数据集等权平均。AP 与梯形 PR-AUC 分开。
- 数据集集合使用“24 个选定的数据集”或“24 selected datasets”。称谓不改变实际选择流程和证据范围。
- 论文修改按用户审批的内容进行，不更改实验数值；源码整理不得自行启动训练或改动科学配方。
