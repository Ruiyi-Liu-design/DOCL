# 论文修订进度

更新日期：2026-11-25。

## 已确认并保存

- 主稿：`paper/main.tex`；当前 PDF：`paper/main.pdf`。2026-11-25 用户要求编译并同步 GitHub，因此当前正式 PDF 随主稿保存在仓库中；其余构建产物继续忽略。
- 题目保持为 Diffusion-Ordered Contrastive Learning for Tabular Anomaly Detection。
- 摘要已确认；五个关键词为 Tabular anomaly detection、One-class learning、Diffusion models、Contrastive learning、Ranking loss。
- 引言已逐段确认并保存，共五段正文及三条贡献，完整中文译文保留在源文件注释中。
- 引言主线：正常模式学习需求 → 自监督任务及视图与监督关系 → 扰动视图与 DDAE/DDAE-C → 成对间隔与相对排序的区别 → DOCL 设计及验证。
- 贡献引导句为 `The contributions of this work are as follows:`，接在第五段末尾，保留三条编号贡献。
- 正文参考文献引用为蓝色，其他内部链接与 URL 为黑色。
- 最新主稿已编译并检查受影响页面；本轮未修改模型、实验配置或结果数值。

## 下次继续

- 下一部分为 Related Work，正文尚未修订。
- 先检查其组织与新引言的衔接；若调整小节或段落结构，先提供具体结构建议供用户确认。
- 继续逐段提供英文拟稿、完整中文译文及文献依据；用户确认后再保存，中文仅进入源注释。
- 保存后编译并检查受影响 PDF 页面。外部同步按用户明确指令执行。
- 方法定位围绕扩散扰动次序、同一原始锚点及信号保留量相关的余弦距离间隔；文献梳理需纳入 SLAD，避免泛化为首次使用排序监督。
- 不自动训练，不新建旧稿目录；继续维护现有主稿和当前 PDF。
