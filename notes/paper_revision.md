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

- 下一次从 **3. Preliminaries → 3.1 Problem Formulation** 开始检查，继续逐段确认、中英同步、保存后编译及页面核查。当前相关工作已完成，下一部分尚未修改。

- 2026-11-25 缩写核对：已审阅的摘要、引言和相关工作按“全称（缩写）”补齐首次定义；摘要与正文分别定义。GOAD 原文未找到明确字母展开，首次出现以正式论文题名交代来源。相关工作四段均已确认并保存；后续部分继续按此规则检查。

- 用户已确认 Related Work 的两个小节、四段提纲；正文按此提纲逐段拟定并确认。
- 2.1 Self-Supervised Learning for Tabular Anomaly Detection：第1段比较 GOAD 的变换监督与 MCM 的掩码重构；第2段比较 ICL、NeuTraL AD 的对比关系与 SLAD 的排序监督。
- 2.2 Diffusion-Based Tabular Anomaly Detection：第3段从 DAE 过渡到扩散调度，比较 DTE、DDAE 的训练目标和评分；第4段集中比较 DDAE-C 的成对分离间隔与 DOCL 的共同原始锚点相对排序。末段按“已有时间步间隔 → 成对间隔与相对次序的区别 → 辅助排序目标”组织；SLAD 已在 2.1 讨论，末段不再回插。共享噪声、余弦距离和间隔公式在方法章节展开，性能效果由实验支持。
- 与摘要和引言保持一致的主线：从正常数据构造自监督任务 → 利用扩散生成有序扰动视图 → 比较表示约束 → 定位 DOCL 的相对排序目标。
- Related Work 两个小节、四段均已获确认并保存，完整中文译文已同步；已补入核对过 PMLR 正式出版信息的 SLAD 文献（Xu2023SLAD）。末段已采用 DDAE-C 成对分离间隔与 DOCL 共同锚点相对排序的比较稿。下一部分为 Preliminaries，从 Problem Formulation 开始，正文尚未修订。
- 主稿已完成确认的两个小节、四段结构及正文；四段源注释均标为 APPROVED。原先待处理的 D3CL 段落已由确认末段替换。
- 继续逐段提供英文拟稿、完整中文译文及文献依据；用户确认后再保存，中文仅进入源注释。
- 保存后编译并检查受影响 PDF 页面。外部同步按用户明确指令执行。
- 方法定位围绕扩散扰动次序、同一原始锚点及信号保留量相关的余弦距离间隔；文献梳理需纳入 SLAD，避免泛化为首次使用排序监督。
- 不自动训练，不新建旧稿目录；继续维护现有主稿和当前 PDF。
