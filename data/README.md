# 当前 24 集输入

每个 MAT 包含 `X`、`y` 和 `source_row_id`，均未划分训练/测试。
文件由已有本地 canonical NPZ 无损转存，原始特征 dtype、值和行序保持不变。
`y=0` 表示正常，`y=1` 表示异常；`source_row_id` 为从零开始的原始行号。

`schemas/datasets.json` 是程序读取的清单；CSV 保存来源和原审计索引。
使用仓库根目录的 `python run_unified_benchmark.py --verify` 核对全部文件、归一化值与三个种子的划分。
导入工具 `scripts/import_local_data.py` 仅接受校验和匹配的本地 canonical 输入和归档划分，不下载数据。
