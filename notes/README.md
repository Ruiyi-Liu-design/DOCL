# 当前实现记录

- `paper_revision.md`：论文逐段修订进度、已确认格式与下次继续位置。
- `protocol.md`：当前主表、重构对照与指标协议。
- `source_integrity.json`：当前源码哈希及迁移来源。
- `migration_validation.json`：合成输入上的源码迁移等价检查，不作为论文实验结果。
- `pretrained_models.json`：主表 72 个最终 DOCL 模型的 Release 下载地址、配置来源、体量与 SHA-256。
- `paper_studies.md`：完整消融与参数敏感性实验的配置、运行、续跑及结果核对说明。
- `paper_studies_source.json`：本地已审计实验到当前模块的迁移来源与文件绑定。
- `paper_studies_validation.json`：完整 100 轮 CPU/实际 CUDA 合成参考对照的验证记录。

论文源码整理保留了用户已批准的摘要修改，四个表格环境逐字移至 `paper/tables/`。
此前文件已在仓库外备份，Git 提交历史仍保留；当前树只维护一个 IJAR 源文件。
