# 跳出局部最优：最新论文方法与代码盘点

> 更新时间：2026-12-17（仅文档，不改代码）
> 数据来源：`/data/lihl/document-transfer/papers/` 中 2026-10 下旬至 12 月中旬新入库的 43 篇论文，以及库内更早的代表性工作。
> 论文日期 = arXiv 首次提交日（v1，2026-12-17 经 arXiv API 核对）；代码链接取自论文正文/arXiv 页面，均于 2026-12-17 用 HTTP 200 核验。
> 与 `06-generative-variance-and-search.md`、`07-search-shell-plan.md` 的关系：06/07 给问题与方案草案；本文补充最新论文的具体做法、时间与代码可得性。

## 1. 我们的起点：单链贪心

`kernel-agent` 当前是单链：

- 唯一基座 `current_code` / `current_e2e`，每次提交把 `current_code` 覆盖成新版本；
- `versions.jsonl` 是线性历史，没有 parent / 节点树；
- `_best_committed()` 只在最后输出“最优版本”时使用，不参与选基座；
- `BACKUP_BASE` 默认关闭（最多 2 个“结构不同且 ≥0.9×”的慢版本）；
- `continuation`（CAUSE/FIX 续跑）最多 `MAX_CONTINUATION_STEPS=2`；
- `stale_bottlenecks` / `MAX_ATTEMPTS_PER_BOTTLENECK` 按“当前版本”计；
- 每个（基座, 策略）只生成 1 个候选（没有同 prompt 多次抽样）。

所以下面论文里的所有机制，在我们这里目前**都没有实现**；它们的共同点是把“选择下一个基座”从“上一个提交”改成“对历史节点的搜索”。

---

## 2. 最新论文（2026-11-02 至 2026-12-15）的搜索方法

| 论文（arXiv / 首次提交） | 搜索结构 | 怎么避免局部最优 | 关键结果（论文自报） | 代码/项目 |
|---|---|---|---|---|
| **CompoundingKernel**（2611.19230 / 2026-11-14） | 每个 problem 一个 **archive（带 lineage 的树）**，存在模型外；**LLM controller** 读 archive 选 parent 或开新根，每个并行子 agent 只拿一个方向 | 允许展开 archive 中**任意节点**（含更慢的）：“A correct but slower kernel can be a stepping stone”；子树保留多方向；warm restart 保留 archive | Quantization/030 从 6.25× 到 27.36×，**270 步里 76 步持平或更慢**；等墙钟时间下在 **35/38** 题上胜一个 coded UCB 式树，主因是做了 **2.4× 正确尝试**（不是选得更准）；warm restart 使评估速率 **3.6×**；235 problems / 3,957 workloads | 论文称将开源（search loop、SOL-ExecBench 接口、checks、example config、kernels）；arXiv/正文未给出可核对仓库链接；文中引用的公开结果库为 `anysphere/kernel-optimization-results` |
| **ForgeKernel**（2611.04998 / 2026-11-03） | 跨 run 自进化：每次优化后的 kernel 封存为下一轮的参考；硬件机制知识 + 经验库 | **Plateau → re-analyse + re-distil**：在平台期重新分析瓶颈、重新蒸馏经验并换架构；论文明确承认探索仍可能停在 local optima，把“拓宽架构搜索空间/提高候选多样性”列为 future work | 660 workloads / 26 kernels，Fast1 = “严格比参考快的 workload 比例” | https://github.com/OpenBMB/ForgeKernel |
| **SKS: Speculative Kernel Search**（2612.07459 / 2026-12-04） | 复合编辑 + 局部精修 + 架构替代 + **stored backup**（动作级搜索，带预算感知） | 针对“严格接受提升的搜索会错过**联合收益**（单步不涨、组合才涨）”：**同一次 response 同时产出 Main 与可从其中重建的 Backup**（不额外调 LLM）；**continuation-aware** 评分 + **budget-aware backup valuation**（按“主候选失败概率 × 剩余预算”算 backup 的期权价值） | 59 个 KernelBench 任务（≤20 slots）：2.196× 几何平均，37/59 达到 ≥1.05×；133 个 tested backup 中 **11 个超过 incumbent**，**4 个任务靠 backup 首次达标** | https://github.com/wyffffff/speculative-kernel-search |
| **Bundle Within, Hand Off Across / MEAKO**（2612.23217 / 2026-12-14） | **kernel tree** + **Masterwork 表**（按方向汇总）+ direction experts（router）+ 规则式 **progress monitor** | monitor 维护探索模式：`INITIAL / CONTINUE / FALLBACK`；`CONTINUE` 时**上一轮所有 kernel（不只最快的）**都可被 router 选中，允许选“更慢但 headroom 更大”的；`FALLBACK` 时把 `B*`（各方向历史最好）和 seed 放回池，从另一个方向重启 | 消融：去掉 router 掉 **37.1%** speedup；去掉 monitor（greedy）也变差；专家只有在 router 匹配当前瓶颈时才有用 | 未找到公开仓库链接；论文使用 `deepseek-ai/deepseek-harness`、`fla-org/flash-linear-attention` |
| **AscendLLM**（2612.09625 / 2026-12-06） | **CoEvoSearch：并行树搜索 + PUCT**；archive + 跨任务 skill library | PUCT 选择（`Q(s,a) + c·pθ(a|s)`），并加**待评估任务罚项** `−λ·I(s,a)`（测量未返回时让其它分支先搜）；**cross-branch candidate merging**：把不同分支学到的兼容改动（layout/依赖/生命周期兼容时）合并成新候选；分层算子融合 | CANNBench 16 任务 / 320 cases：pass rate 55.31% → 100%、平均 speedup 0.55× → 1.30×（与 GLM-5.3 比） | https://gitcode.com/HuaweiCodeModelTeam/AscendLLM（论文写 code and data will be released） |
| **KernelSeek / Ask, Don't Equip**（2611.03517 / 2026-11-02） | 无树；**question-driven**：在决策点向人类/问题库提问，重构问题层级 | 工具齐备的 agent 在 FlashAttention-3 上 **133 步卡在 0.50× 的平台**；用“换系统层级/否定已宣称上限”的提问后到 **1.13×**；所有大幅提升都来自这类提问（不是补工具/信息） | Hopper/Blackwell 上 182 个 scenarios 全正确；几何平均 1.16× FA3、1.46× FA4 | 论文称 release kernels、harness、question bank、all traces；arXiv 页未找到链接 |
| **ModelBlaster**（2611.04104 / 2026-11-03） | 记忆增强的 in-context RL（**MAIC-RL**）：持久知识库当可变 policy，Actor–Critic 文本梯度下降更新 | 把经验/性能状态存进结构化知识库，跨模型、kernel、硬件后端迁移，避免每次从零探索 | 论文：跨 SIMD/SIMT 加速器优化 | https://github.com/ucb-bar/ModelBlaster |
| **VitaKernels**（2612.22237 / 2026-12-14） | Benchmark：54 个科学 AI 模型 → 72 个 Level-2 + 36 个 Level-1 任务；在 H100 上评 **8 个开源 kernel-design agents**（864 次评测） | 不是新搜索算法；但给出实证：**效率 vs 上限的权衡**——轻量 memory-guided 循环在 0.5M token 内到 3.85× 后**plateau**；search-intensive 工作流更晚、更深；**agents 互补**（6/8 个 agent 至少在一个 L2 任务上最快） | Level-2 最佳加速中位 6.27×（最高 58.30×）；相对 torch.compile 中位 4.42×；建议 portfolio（快探索者 + 深优化器） | https://github.com/xinwuye/VitaKernels |
| **KernelRank**（2612.24105 / 2026-12-15） | Benchmark：跨 GPU/PPU/NPU 的 LLM kernel 优化评测（RSI infra） | 无搜索算法；提供跨硬件评测/追踪口径 | — | 未找到自家仓库（引用 `cann-bench`、SOL-ExecBench 数据集） |

### 其他与“搜索/测量效率”相关的新论文

- **AutoProfiler / Less is more**（2610.36576 / 2026-10-27）：学习“该 profile 什么”，把 profiling 预算集中在有信息的指标上——对应 CompoundingKernel 的结论“限制搜索规模的是可靠测量速率”。代码：https://github.com/Satissss/AutoProfiler
- **AscendGYM**（2611.17621 / 2026-11-13）：考虑成本的真实 workload Ascend NPU kernel 优化 benchmark（算力/成本预算评测）。代码：https://github.com/SLAI-AITP/AscendGYM
- **Agent Memory Scaling Laws**（2612.04978 / 2026-12-03）：形式上可验证的 Trainium kernel 生成中，agent 的 memory scaling；代码：https://github.com/awslabs/AutoHelix
- **A Case Study of a Multi-Agent Kernel-Optimization Loop That Learns a New AI Accelerator**（2610.38329 / 2026-10-28）：多 agent 循环学新加速器。代码：https://github.com/bgchun-fs/multi-agent-kernel-gen-loop

---

## 3. 更早的代表性工作（按时间倒序）

| 论文（arXiv / 首次提交） | 结构 | 关键机制 | 代码/项目 |
|---|---|---|---|
| **TileCas**（2610.14740 / 2026-10-10） | 跨抽象层级（CUDA/AscendC/Triton 等）的树 | 动作 `Stay / Lower / Rollback`；跨分支复用；`current` 与 `best` 分开；恢复旧候选保留原分支 | https://github.com/Alex4210987/tilecas |
| **KernelOPT**（2609.30059 / 2026-09-24） | 根树 + beam search（B=4） | 每轮计划预算按活跃链均分 `Nc=max(1,⌊N/nc⌋)`；**DiverseSelect**：每条链最优保底 + 全局 latency 填充；连续 2 轮无提升停；B=1 即贪心 | https://github.com/TorchedHat/KernelOPT |
| **MaxKernel**（2609.04523 / 2026-09-03） | top-k 图搜索（beam width 3） | 每节点 2 分支、节点内 eval ≤2 轮；结构性任务 beam 优，调试链长任务 parallel 优 | https://github.com/AI-Hypercomputer/accelerator-agents/tree/main/MaxKernel |
| **AgenticCANN**（2607.26661 / 2026-07-29） | MCTS + 种群（EnvironmentalSelection） | 演化式选择与 MCTS 混合 | 未找到公开仓库 |
| **MKEvolve**（2607.20501 / 2026-06-20） | 子 kernel 分解 + 内部 beam | 模块化多 agent；对子模块做 beam 搜索 | 未找到公开仓库 |
| **KernelPro**（2606.26453 / 2026-06-24） | solution-level MCTS | UCT（c=2）；**progressive widening** `children ≤ C_pw·N^α`（α=0.5）；**非对称分支**（ROOT/FAILED `C_pw=2`，SUCCESS `C_pw=3`）；新子节点继承父均值先验；**dead-end pruning**（≥3 个失败子节点→terminal）；**ROOT re-expansion**；奖励 `ln(speedup)` / −2 / −3；用 NCU profiling 代替 rollout；search memory；返回全局最优；+26% vs 贪心（p=0.004） | 论文：“Code will be released upon publication”；arXiv 页暂无链接 |
| **AdaExplore**（2604.16625 / 2026-04-17） | MCTS | `small_step`（局部精修）/ `large_step`（结构重生成）；UCT 选节点 + `Expand` UCB 选新子节点；上下文取近期窗口、每段只取 1 个代表 kernel；奖励分档（未编译 0 / 错 0.05 / 对 0.4–1.6） | https://github.com/StigLidu/AdaExplore |
| **K-Search**（2602.19128 / 2026-02-22） | 显式树（Closed / Open 节点） | Open 节点 =（父程序, 意图 δ）+ 优先级 V；本地精修直到连续 K 次无改进（stagnation）；LLM 对树做 Insert/Update/Prune；意图与实现解耦 | https://github.com/caoshiyi/K-Search |
| **KernelBlaster**（2602.14293 / 2026-02-15） | 跨任务记忆 | memory-augmented in-context RL | 未找到公开仓库 |
| **KernelEvolve**（2512.23236 / 2025-12-29） | 图/树搜索，Meta | 节点=kernel、带 `pid` 可断点续搜；策略可插拔 greedy/MCTS/evolutionary | 未找到公开仓库 |
| **AccelOpt**（2511.15915 / 2025-11-19） | beam | 组内取最快正确者 → 池中按 latency 取 top-B；optimization memory | https://github.com/zhang677/AccelOpt |
| **AutoComp**（2505.18574 / 2025-05-24） | beam | 每轮 N 个 plan；正确且优于父才进 beam | https://github.com/ucb-bar/autocomp |
| **QiMeng-TensorOp**（2505.06302 / 2025-05-08） | MCTS | MCTS 调优 + LLM 生成动作空间 | 未找到公开仓库 |
| **Meta KernelAgent**（仓库） | beam search（Triton） | `samples_per_prompt=C` 多次采样 + 归一化 PTX fingerprint 去重；`P 父 × M 瓶颈 × K 模型 × C 采样` | https://github.com/meta-pytorch/KernelAgent |
| **NVIDIA KDA**（项目，被多篇论文作为基线） | agent workflow | Kernel Design Agents（MLSys 2026 FlashInfer contest 参考实现） | https://github.com/NVlabs/kda ；项目页 https://nvlabs.github.io/kda |

---

## 4. 归纳：论文里真正用来“跳出局部最优”的 7 类动作

1. **保留慢/失败节点，不删历史**（CompoundingKernel；MEAKO 的 Masterwork 表；SKS 的 backup；TileCas 的 Rollback）
   - 证据：CompoundingKernel 最优路径 270 步里 76 步 level/slower；SKS 133 个 backup 里 11 个超过 incumbent、4 个任务靠 backup 达标。
2. **把选基座从“上次最好”改为“整棵 archive 上的选择器”**
   - LLM controller 读全 archive 选 parent/新根（CompoundingKernel）；UCB/PUCT/UCT（AdaExplore、KernelPro、AscendLLM、KernelOPT）；规则 monitor + router（MEAKO）。
3. **允许显式展开多个方向 + 重开新根**
   - KernelPro ROOT re-expansion；CompoundingKernel 新设计（无父根）；MEAKO FALLBACK 从各方向历史最好重启；AdaExplore 的 large_step。
4. **组合/合并与投机式动作**
   - SKS：一次生成 Main + Backup，复合编辑（避免单步不涨的联合收益被漏掉）；
   - AscendLLM：跨分支合并兼容 edit（layout/依赖/生命周期兼容）；
   - MKEvolve：子 kernel 分解 + 内部 beam。
5. **采样方差管理**
   - 同 prompt 多采样（Meta KernelAgent `samples_per_prompt=C` + PTX fingerprint 去重；CompoundingKernel 并行子 agent 每方向一个）；
   - SKS 的 continuation-aware 评分（多次尝试才见收益的动作不被过早淘汰）。
6. **平台期处理：重析/重述/换层级**
   - ForgeKernel：plateau → re-analyse + re-distil（换架构）；
   - KernelSeek：question-driven 重设问题层级（133 步 plateau 0.50× → 1.13×）；
   - MEAKO：monitor 检测停滞切入 FALLBACK。
7. **跨 run / 跨任务的记忆与经验**
   - ForgeKernel 自进化、ModelBlaster MAIC-RL 知识库、AscendLLM skill library、KernelBlaster / AutoHelix、AccelOpt optimization memory。

---

## 5. 对我们项目的直接含义

- 保持现有单步引擎（测量 → 诊断 → 选策略 → 生成 → 修复/验证 → 观测 → 提交/续跑）**不改**；
- 最小改造顺序（对应 07 的 P0/P1）：
  1. `versions.jsonl` 加 `parent`/动作字段，提交只新增节点、更新 `best`；`current` 改为“当前选中节点”；
  2. 选节点器：先用规则版 MEAKO monitor（CONTINUE 允许非最快节点、FALLBACK 回到 B*）+ 保留慢节点；再升级为 UCB/PUCT 或 LLM controller（CompoundingKernel 式）；
  3. 加 SKS 式 backup / continuation，避免单次坏抽样判方向死刑；
  4. 同 prompt 多次采样 + 去重（fingerprint）；
  5. 平台期：换方向/重析（ForgeKernel/KernelSeek 式），或 ROOT re-expansion；
  6. 最后再考虑并行与跨分支合并（AscendLLM）。
- 实施前应先用离线实验测量：同 (节点, 策略) 同一 prompt 8–10 次的结构/性能分布、单次命中概率；以及“允许展开慢节点”的预算代价。

---

## 6. 备注

- 上述数字均为论文自报结果（不同 benchmark/硬件不可直接横比）；
- 标“未找到公开仓库”的表示论文/arXiv 页未给出可核验链接（不代表一定没有代码）；
- 新论文中 `CompoundingKernel`、`KernelPro`、`KernelSeek` 等声明会开源/待发表后开源，引用时需注明代码尚未可得。
