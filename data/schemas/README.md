# 字段、来源与校验

- `datasets.json`：24 个 MAT 的 SHA256、形状、dtype、原数组内存顺序、原始值哈希、归一化后值哈希，以及 42/43/44 的训练/测试行号和标签哈希。
- `datasets.csv`：各集规模、来源集合、上游 URL、固定修订、特征准备与标签定义。来源未明确原始类别映射时保留这一限制。
- `input_audit.csv`：此前当前主表输入的 72 行审计记录，连接 canonical NPZ、prepared NPY 与归档 split NPZ 的 SHA256。

数组哈希按 C 顺序的连续原始字节计算；标签和行号为 int64。加载 MAT 时先恢复记录的 X 内存顺序，再执行 `AnoDDAE.normalize_data`，最后转换为 float32 模型输入。
训练划分不预存进 MAT：每次运行按种子生成，核对这里的哈希后写入该次结果的 `split.json`。

数据集的 `old__` / `yuan_*` 是保留的输入标识，用于追溯原始记录。
