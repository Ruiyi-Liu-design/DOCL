# 论文其余对照方法的来源

下表七种方法已接入统一入口。交付适配器使用主表实际调用的模型、超参数、训练与评分流程，必要的上游代码和运行依赖位于 `vendor/`。历史结果仍收录在 `paper/tables/`。

历史调用入口为 `D:\DOCL\DOCL_Top1_ADBench24_20261102\baseline_worker.py` 中的 `native`。表内相对路径以 `D:\DOCL\Baseline\local24_20261023` 为根目录。

| 方法 | 交付适配器 | 原适配器与运行来源 |
| --- | --- | --- |
| VAE | `baselines/vae.py` | `engine/cpu_remaining.py`，PyOD 1.1.3，TensorFlow 2.16.2，tf-keras 2.16.0 |
| DeepSVDD | `baselines/deepsvdd.py` | `engine/cpu_remaining.py`，PyOD 1.1.3，TensorFlow 2.16.2，tf-keras 2.16.0 |
| GOAD | `baselines/goad.py` | `engine/remaining.py`，`design/remaining_sources/baselines/goad.py` |
| ICL | `baselines/icl.py` | `engine/remaining.py`，`engine/icl_storage_disk.py`，`design/remaining_sources/baselines/icl.py` |
| DRL | `baselines/drl.py` | `additional7_20261023/native7.py`，`additional7_20261023/fixed_configurations.json`，`additional7_20261023/sources/HangtingYe__DRL` |
| kNN | `baselines/knn.py` | `engine/classical.py`，PyOD 1.1.3 |
| DTE-NP | `baselines/dte_np.py` | `engine/cpu_remaining.py`，`D:\DDAE优化实验\vendor\DTE_baseline24_2c205204\diffusion\non_param_dte.py` |

原始主表记录与哈希见 `D:\DDAE优化实验\output\pdf\main_tables_20261105_support\provenance_v1.json`。

DTE-NP 保留原有零尺度处理。论文中 20news3 和 SMS spam 两行的数值说明仍适用。
