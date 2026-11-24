# 运行结果

统一入口执行后生成以下结构（不提交模型和运行产物）：

```text
results/<实验名称>/
├─ config.json
├─ environment.json
├─ status.json
├─ <数据集>/
│  ├─ seed42/
│  │  ├─ split.json
│  │  ├─ DOCL/
│  │  │  ├─ model.pt
│  │  │  ├─ scores.npz
│  │  │  ├─ timing.json
│  │  │  └─ metrics.json
│  │  └─ <对照方法>/
│  ├─ seed43/
│  └─ seed44/
├─ metrics_by_seed_bank.csv
├─ metrics_by_dataset.csv
├─ paired_deltas_by_seed.csv
├─ timing_by_model.csv
├─ coverage.csv
├─ summary.json
└─ closeout.json
```

后七项由 `analyze_results.py` 生成；无可用行的表不生成。每方法目录通过原子重命名发布。
失败/中断暂存在 `.方法名.inprogress/`；可捕获的失败带有 traceback。续跑核验成功结果并保留失败，不重新执行这些尝试。
`scores.npz` 包含测试行号、标签、A/B 原始评分；原生确定性方法只实际评分一次，B 为相同结果。
`closeout.json` 绑定汇总与方法记录哈希；方法记录进一步绑定模型、分数和计时文件。
`.run.lock` 记录运行进程；异常断电留下的锁须核实进程状态后人工处理。
