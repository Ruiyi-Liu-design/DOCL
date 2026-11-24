# 当前对照接口

| 方法 | 实现入口 | 评分 |
|---|---|---|
| AE | `ae.py` | 原生重构 L2 |
| VAE | `vae.py` + 独立 PyOD worker | 原生随机重构评分，A/B |
| DeepSVDD | `deepsvdd.py` + 独立 PyOD worker | 原生中心距离 |
| DRL | `drl.py` | 原生表示/原型重构误差 |
| DIF | `dif.py` | 原生随机表示集成/隔离森林分数 |
| DAE | `dae.py` | 固定高斯噪声训练，干净输入重构 L2 |
| DDPM | `ddpm.py` | 原生反向重构 MSE，A/B |
| DDAE-C | `ddae_c.py` | 原生 R49 |
| DDAE（配对控制） | `ddae.py` | 与当前 DOCL 相同的 R49 |

完整 DOCL 在 `model/`。各文件的 `PARAMETERS` 和 `vendor/*/SOURCE.md` 记录实际设置与来源。
主表包含前八个对照和 DOCL；额外 DDAE 接口用于同设置的重构参照。
