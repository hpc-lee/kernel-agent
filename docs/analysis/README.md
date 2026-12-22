# 算子生成 / Kernel Agent 调研索引

本目录记录 2026-12 的调研结论：外部论文与开源实现的做法、我们当前实现的问题、以及改造方案。

| 文件 | 内容 |
|---|---|
| `01-papers-and-repos.md` | 论文与代码仓库的机制摘要（搜索、评价、知识、训练、安全五类） |
| `02-iteration-flow-review.md` | 五个开源实现的迭代骨架 vs 我们 `agent.py` 的逐段对照 |
| `03-root-cause-analysis.md` | 根因分析：为什么"策略对了也没变快"，五个问题的机制级回答 |
| `04-improvement-plan.md` | 改造方案：四件事（计时、机制检测、二次尝试、第二基座） |
| `05-validation-plan.md` | 验证计划：归因实验、A/B、诊断审计 |
| `06-generative-variance-and-search.md` | 生成方差（同请求同模型结果差异大）与固定预算下的路径依赖：论文/开源做法梳理与 MCTS/beam/多重抽样方案草案 |
| `07-search-shell-plan.md` | 搜索壳方案：保留现有单步迭代引擎，外层改为多岛/版本树/特征分桶的种群搜索（最小侵入） |
| `08-local-optima-search-survey.md` | 2026-11~12 新论文中"跳出局部最优"的方法、论文提交时间与开源代码链接盘点 |
| `09-six-repos-deep-dive.md` | 六个开源仓库（ForgeKernel/SKS/ModelBlaster/TileCas/KernelOPT/AutoComp）的源码级搜索机制与可借鉴落地建议 |
| `10-search-shell-refactor-formal.md` | 搜索壳重构正式方案：从单链贪心到节点种群（阶段 0~4、验收标准、风险） |
| `11-search-shell-review.md` | Claude 对《搜索壳重构正式方案》的只读评审：方案合理性、阶段 1 落地设计、代码不一致/风险清单、待拍板问题 |
| `12-search-shell-stage1-plan-and-log.md` | 阶段 1 技术方案 + 修改流程 + 实施进度记录（随迭代更新） |
| `13-search-shell-stage2-plan-and-log.md` | 阶段 2（规则版 monitor 选择器 + plateau + 节点作用域）技术方案与实施记录 |
| `14-search-shell-stage3-plan-and-log.md` | 阶段 3（large-step 无基座 prompt、K 次采样、指纹去重）技术方案与实施记录 |
| `15-search-shell-stage4-plan-and-log.md` | 阶段 4（分级奖励、UCB 选择器、预算开关）方案与实施记录 |
| `16-search-fused-alignment.md` | 搜索壳融合远端对齐：缺陷修复、NCU 事故修复、优先级系统、roofline 契约与进度 |

## 一句话结论

我们当前是**一次生成 + 线性迭代 + 布尔反馈**；外部实现普遍是**一步一方向 + 分级评价 + 可回溯记录**。差距不在策略数量，也不在模型，而在**失败归因**：现在我们无法区分"策略错"和"实现弱"，所以每次失败都被记成前者。

## 数据来源

- 论文：`/data/lihl/papers/kernel-agents/`（24 篇 PDF + 89 条元数据）
- 代码：`/data/lihl/ref/kernel-agents/`（20 个仓库）
- 2026-11~12 新论文：`/data/lihl/document-transfer/papers/`（151 篇中的最新 43 篇）
- 我们自己的运行数据：H100 上 18,018 条 step
