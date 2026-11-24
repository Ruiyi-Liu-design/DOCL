# DOCL

- `docl.py`：去噪器、表示、共享噪声视图、排序损失。
- `core.py`：冻结的完整 100 轮训练、原评价噪声重放、R49 与诊断。
- `training.py`：当前主表设置入口（λ=.1、c=.25、lr=.002、1024/512、β 末端 .02）。
- `scoring.py`：R49 评分入口及私有噪声 RNG 记录。
- `ablation_adapter.py`：零间隔、固定间隔和独立噪声消融，保留原实验公式与参考分支。
- `pair_sampling.py`：课程采样的时间步分组、私有 RNG 和训练流程。
- `paper_studies.py`：论文六项消融与 56 点网格的统一方案映射和训练调用。

模型核心保留原实现；迁移只改变导入路径。归一化与划分由 `utils/data.py` 负责。
运行参数和命令见 `../notes/paper_studies.md`。
