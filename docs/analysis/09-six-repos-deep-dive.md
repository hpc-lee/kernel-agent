# 六个仓库源码级深读：可借鉴的搜索/防局部最优机制

> 更新时间：2026-12-17（仅分析，不改代码）
> 对象：`/data/lihl/ref/kernel-agents/` 下的 `ForgeKernel`、`SKS`、`ModelBlaster`（含 `third_party/KernelBlaster`）、`TileCas`、`KernelOPT`、`AutoComp`。
> 关联：`06` 问题与论文、`07` 搜索壳方案、`08` 最新论文/仓库盘点。

## 0. 我们当前的单链（对照基线）

`src/agents/agent.py`：
- 唯一基座 `ctx.current_code` / `ctx.current_e2e`，提交通过 `current_code` 覆盖；
- `versions.jsonl` 线性，无 parent / 节点统计；`_best_committed()` 仅用于最终报告；
- `tried_on_version` / `stale_bottlenecks` / `MAX_ATTEMPTS_PER_BOTTLENECK` 绑定当前版本；
- `BACKUP_BASE`（默认关）最多保留 2 个慢版本；`continuation`（CAUSE/FIX 续跑，≤2）；
- 每个 (基座, 瓶颈, 策略) 只生成 1 个候选；"未超过 1.05×" 的候选在当前版本即被视为未提交（除非走续跑）。

---

## 1. ForgeKernel（OpenBMB/ForgeKernel，2026-11-11）

**结构**：`src/forgekernel/loop/driver.py`（约 12k 行）负责两层循环；`meta_trajectory.py` 记录 meta 决策账本；`resume/invalidation.py` 做前缀复用/重开；`scripts/self_evolve.py` 做跨 run 自进化；`loop/parse.py::detect_plateau` 判平台。

**机制**：
1. **放宽回滚（relaxed-revert）**：内层每步生成 → commit+push → GPU 正确性/耗时 → NCU。**性能回退保留（scaffolding），只有正确性失败才 revert 并回滚工作区**（文件头 docstring 明确写 "a perf regression is KEPT (scaffolding), only a correctness break REVERTs"）。
2. **平台检测**：`detect_plateau(records, window=3, noise_floor=0.015)` —— 最近 3 个已评估迭代的最好值没有比此前最好值改善超过 **1.5%**（相对噪声底，不是绝对 eps）即进入外层 meta loop；注释解释用 `min()` 对比 prior/recent 窗口，避免把一次幸运抽样误判为进展。
3. **外层诊断 + 补丁 + 回退**：meta loop 运行 diagnose（cause_class: G1/G2/G3/G4/R1/R2）→ patch（additive/structural/split/kb-example）→ 只有新 best 才算 `KEEP_PATCH`，否则记录 `REVERT_PATCH` 并回滚（`MetaRecord.milestone_before` 保存完整快照，`meta_trajectory.py`）；`reopen_price` 必须引用实测的杠杆代价，否则拒绝（`UNPRICED_REOPEN`）；连续无果的 reopen 达到 `reopen_max_fruitless` 后拒绝（`REOPEN_CAPPED`）；平台诊断可提出 `INFEASIBLE_STOP`，但 driver 会做可达性检查后才接受。
4. **前缀复用 / 依赖闭包重开**：`resume/invalidation.py::compute_resume(trajectory, changed_entries)` 找最早受影响的 decision，丢弃其后全部；`compute_reopen` 在同一棵树上只重做**依赖闭包**（changed decision + 传递依赖 + 同 commit 的 companions），其余保留（注释说明早期"一改基础决策就要重建整个分段"的昂贵问题）。
5. **跨 run 自进化**：`scripts/self_evolve.py` 把本代 best kernel 封存为下一代 reference，`tasks/<op>-g<k>`；当本代相对 reference 提升 ≤ 噪声底（≥1.5% 或同 job 比值跨度）时链停止；目标每代 1.05×。
6. 知识库 `hw_kb/` 按 GPU 架构存 probe 验证的硬件机制，跨算子复用。
7. README TODO 明确写：**v1.5 计划 "Shape clustering: group the shapes of a task into clusters and optimize per cluster"**（呼应多 shape 讨论）。

**可借鉴**：
- 性能回退不立刻淘汰（保留探索节点）；
- 用「窗口 + 相对噪声底」判平台，而不是绝对阈值或单次失败；
- 回退/重开要有账本（best_before/best_after、patch 是否落地、是否 rollback）；
- 若做多版本，可按依赖/影响范围选择性重跑（我们目前没有 dependency 概念，可先用版本 parent）。

---

## 2. SKS（wyffffff/speculative-kernel-search，2026-12-04）

**结构**：`sks/search.py` 主循环；`sks/policy.py` 动作选择与源码编辑；`sks/prompts.py`；`sks/session.py` 评测；`sks/baselines/` 含 greedy/evox/gepa/ksearch/kernelband/kernelfoundry 对照。

**机制**：
1. **源码归档**：每个版本按 sha 存到 `sources/<sha>.py`；父节点 = 当前所有 correct 行中 `ms` 最小者；同时保留 `ancestor`（parent 的 parent，第二基座）供 fallback 重放。
2. **每轮菜单固定 4 个动作**：`bundle1` / `bundle2`（一次生成两段可分离的 edit，Main + Backup）、`refine`、`explore`；每个动作由 LLM 报 `p`（成功概率）、`gain`（预估收益）、`fallback` 类型（`drop_extra` / `ancestor` / `none`）和 backup 的 `rp`/`rgain`。
3. **选项价值计分**：`select_action` 用 Beta/贝叶斯平滑 posterior（`PRIOR_WEIGHT=2.0`）按动作 family 累计观测 `log_gain`；立即项 `immediate` + 期权项 `option=(1-p)*max(0, recovery_value - free)`（仅当 `remaining>=2` 且 fallback 非 none）；`recovery_value` 来自该 fallback 历史。
4. **可回收 Backup**：生成时 `source_pair` 解析 edit hunks（`core`/`extra` 分组）：`drop_extra` 只应用 core 得到 backup；`ancestor` 把 edit 重放到 parent 的 parent；Main 若失败/提升 < `WIN_RATIO=1.01`，backup 记 `fallback_sha`、`recoverable=True`，后续轮可被选中（`pending_recoveries` 会列出未测过的可回收 fallback，作为 `recover` 动作，**无需再调 LLM**）。
5. **去重**：`syntax_id = sha(ast.dump(ast.parse(source)))`；重复的 main 不重测，复用历史结果并标 `duplicate`。
6. 结果：59 个 KernelBench 任务（≤20 slots）2.196× 几何平均、37/59 ≥1.05×；133 个 backup 中 11 个超过 incumbent，4 个任务靠 backup 首次达标。

**可借鉴**：
- 我们「生成 → 只有一个候选」可扩展为「主候选 + 可恢复子方案」（哪怕先只保留失败编译/近门限候选）；
- 给候选/方向记「预测概率 + 收益」并在线更新（简单 posterior 即可），避免按次数拉黑；
- 保留失败但有部分价值的候选（SKS 的 backup / recover 思路，等价于我们之前讨论的"慢节点 archive"的轻量版）。

---

## 3. ModelBlaster（ucb-bar/ModelBlaster，2026-11-30）+ KernelBlaster 子模块

**结构**：`ModelBlaster/pipeline/variant_policy.py`（headroom / 预算 / successive halving / expectation test）；`pipeline/graph_search.py`（图级搜索、multi-variant、preapply audit）；`pipeline/kb_*.py`（知识库、resume、reuse、global seed）；`third_party/KernelBlaster`（MAIC-RL 核心，已单独 shallow clone）。

**机制**：
1. **Roofline headroom 驱动预算**：`variant_policy.py::headroom` 计算 incumbent vs 乐观 roofline（io bytes / DRAM 带宽 vs flops / tensor peak，按 arch 表 `PEAKS`）；`base_steps` 按 `base*(1+log2(ratio))` 与先验 `p_win/steps_to_win` 混合，给高 headroom 的候选更多步数。
2. **Successive halving + "promising" 期待测试**：`checkpoint` 在一个 rung 的对偶计时后给 `accepted`（gain ≥ accept_gain）/ `promising` / `rejected`。`promising` 必须通过 `expectation`：乐观上界不被证伪、本 rung 相对初始提升 ≥ min_improve（后续 rung 用 plateau=0.02）、按拟合速率投影到达 target 的步数 ≤ (1+p)×剩余步数、先验接受率不得低于 0.15（n≥3）。拒绝时输出失败的具体测试原因。
3. **图级多变异与审计**：`graph_search.py` 支持 `--graph-diverse-beam N`（baseline / 高先验 fusion / 不确定 fusion / layout / attention 等成员，整图 paired 重测 + successive halving 收敛到一个 member）；`--graph-preapply-audit` 对免测预应用做 unapply 审计，若更快 revert；`--graph-priors` 分 rank/preapply；`--graph-explore` 默认 0.1 的测量探索比例。
4. **知识库复用与跨 run 种子**：`kb_global.py` 支持 `read/readwrite` 从全局 knowledge store 取种子、结束时 delta 合并；`cuda_learnings.py` 支持 `reuse_winners`（siblings/global 复用已赢方案）与 `rollout_accept=local` 等。
5. **KernelBlaster 子模块（MAIC-RL）**：
   - `agents/opt_rl_base.py::run` 并发 `num_rl_iterations` 条 rollout（从同一 seed 出发），每条 rollout 是 analyze（数据库状态机）→ plan（按 relevance 排序，`top_n` 随 step 递减）→ 选 technique → apply → 记录 / `replay_buffer` / 数据库快照；
   - `agents/rl/bandit.py::UCB1Bandit`（exploration_c=1.4）选择 (state, technique) 臂；`opt_ncu_rl_optimized.py` 用 bandit 选 technique、reward=improvement fraction；有 seed buffer top-K、profile cache、adaptive tiered model dispatch。

**可借鉴**：
- 给不同瓶颈/候选按「离 roofline 的距离」分配尝试次数（比固定 `MAX_ATTEMPTS_PER_BOTTLENECK` 更合理）；
- 连续尝试的"promising/rejected"理由可落到日志，避免反复测同一方向；
- 多候选时用 successive halving（先小预算测，再给 promising 加预算）而非一律等量跑完；
- 跨 run 的 knowledge store / winner reuse 可对应我们的 knowledge_base（先做读写隔离，避免污染）。

---

## 4. TileCas（Alex4210987/tilecas，2026-11-19）

**结构**：`kernelopt/protocol/kda_tree.py`（候选树快照/恢复）；`skills/tilecas/SKILL.md`（agent 决策策略）；`kernelopt/agents/agent_driver.py`；`kernelopt/protocol/ours*.py`（诊断/反馈/观测）。

**机制**：
1. **候选树快照**：`snapshot(root, name, parent, level, edge)` 把当前整个 `solution/` 复制到 `candidate-tree/<node>/solution`，`node.json` 记录 `node_id, parent, level (High/Low), edge_type (root/tuning/structural/representation), created_at`；`restore(root, name)` 恢复完整 tree，并把当前 solution 备份到 `before-restore-<ns>` 防丢失；每次操作 append `tree-actions.jsonl`。
2. **显式策略（同一 agent）**：`stay`（同层继续）、`lower`（High→Low 导出）、`rollback`（回到保留的 High parent 或分支）；`High`/`Low` 不是固定阶段，可互为起点；明确要求 "**Retain useful alternatives even when they are not currently fastest; keep the exploration candidate separate from the best validated candidate**"。
3. **记录**：每个 measured node 记录 exact source parent（或 empty root）、level、idea、correctness、latency、disposition（promoted / retained for exploration / rejected）及原因；ideas 可跨分支迁移但区分"想法来源"与"代码父节点"。
4. 晋升条件：完整 contract 通过 + 实测端到端 latency 改善；"no fixed time/iteration/improvement thresholds for level changes"；失败后重复修复需新理由，否则 simplify/restore/换方向。

**可借鉴**：
- 最小实现：每步存候选快照 + `node.json`（parent/level/edge/disposition），比改写 agent 逻辑简单得多；
- `exploration` 与 `best` 分开跟踪，允许保留当前较慢但结构不同的候选；
- 回滚用"整目录恢复 + 现状备份"，避免我们当前只保留单 `current_code` 覆盖。

---

## 5. KernelOPT（TorchedHat/KernelOPT，2026-11-19）

**结构**：`kernelopt/kernelopt/search_tree.py`（SearchTree/UCB）；`langgraph_pipeline.py`（beam 选择/多链 forest）；`optimization_memory.py`（跨 run 策略记忆）；`memory_bank.py`（持久记忆 + 语义检索）；`state.py`/`checkpoint.py`。

**机制**：
1. **SearchTree**：节点含 `kernel_source, latency_ns, speedup, direction, iteration, correctness, plan_letter, children, n_expansions`；`select_nodes(policy='greedy'|'top_k'|'ucb', n)` 只在 `correctness and finite latency and not children` 的叶子里选；UCB `exploit=speedup + c*sqrt(log(total_expansions)/(n_expansions+1))`（c=1.4）；`get_best()` 是全局最佳；树持久化到 `search_tree.json` + `tree_kernels/`。
2. **Beam forest**：`select_best_candidate` 当 `beam_width>1` 时，从 `candidates` 的 correct 候选中按 `ucb_score_for_candidate` 排序，逐一选取并做**链多样性**：先每 chain_id 最多一个，再按分数补满 beam；每个 active chain 记录 `history/depth/chain_id/tree_node_id`；`global_best_kernel` 与 `best_kernel` 分开；无可行候选时回退 `prev_active`；`beam_width==1` 时 legacy greedy 行为。
3. **跨 run 策略记忆**：`OptimizationMemory` 按 kernel_type 存 StrategyRecord（successes/failures/total_speedup/best_speedup），score = success_rate × avg_speedup；`avoid = success_rate<0.3 and attempts>=3`；存 before/after reference 对；注入 planner（排名/AVOID）与 executor（最好参考对）。
4. `MemoryBank`：跨 run 持久条目（成功/失败/约束/insight/code diff/metric deltas），embedding 检索，连续失败≥3 自动抽取 constraint；`keep_n` 与质量门槛（`spe_gate`/`slo_gate`）。

**可借鉴**：
- 我们已有 `optimization_log.jsonl` 重放 attempts/commits；可加 `parent_id` 树字段与 `n_expansions`；beam=2 的"每条链选一个"是低改动高收益的起点；
- 跨 run 的策略先验（成功/失败次数 + avoid 规则）可以直接放在 knowledge 层，不改 prompt 主体。

---

## 6. AutoComp（ucb-bar/autocomp，2026-07-12）

**结构**：`autocomp/search/search.py`（`SearchStrategy` / `BeamSearchStrategy`）、`autocomp/search/code_repo.py`（CodeCandidate/CodeRepository）、`autocomp/search/prob.py`；`autocomp_tests/integration/test_search_loop.py` 有完整 loop 测试。

**机制**：
1. **Beam search**：每轮 `propose_optimizations_iter`（2 阶段：plan → code，也可 skip planning 直接采样）→ 评估 → `combine_parents`（随机选父对让 LLM 合并代码）→ `filter_code_candidates` 选下一 beam。
2. **父代/回退预算**：`filter_code_candidates` 先剔除 incorrect；对候选要求 `score < parent.score * keep_factor`；`keep_factor` 在 translate 阶段用 `translate_perf_threshold`，之后前 2 轮为 **1.1（允许相对父代最多 10% 回归）**，之后为 1.0；**incumbent 豁免父代门**（`exempt_parent_check`），避免 beam 中已有成员被重新收紧的门槛误淘汰。
3. **多样性**：`prevent_duplicate_level`（2：不保留共享父/祖先的候选；1：同父只能一个，root 例外；0：同父同 plan 去重）。
4. **停滞触发 exhaustive**：`losses[i-1]/losses[i-1-trigger_exhaustive_iters] >= trigger_exhaustive_threshold` 时，本轮对所有 menu option 并行做 exhaustive 计划；前 `start_exhaustive_iters` 轮也强制 exhaustive；`should_early_stop` 用窗口比值判停。
5. **失败重试**：`reimplement_failed` 把有编译/运行错误输出的失败候选再喂给代码 agent 重写一次并重评。
6. **翻译阶段**：`translate_iters` 先用 translation_score 评估“接近可优化形式”的候选（`translate_drop_original` 在最后一轮去掉原始候选）。

**可借鉴**：
- 我们 1.05× 提交门是单调的；可定义"探索候选"（允许小幅回退、明确标注，不进 `best_committed`，但可作为下一步基座/进入 archive）；
- 对同一 base 生成多个候选时按 parent 去重，避免 beam 被同一父的近似副本占满；
- 停滞时（窗口无改善）自动切换"穷举菜单/根重启"，而不是一直沿用同一策略序列；
- 失败候选带错误重写一次（我们已有 repair 循环，但可针对"编译/正确性失败"显式重试）。

---

## 7. 六个仓库的横向对比

| 仓库 | 树/多链？ | 允许"次优/回退"节点？ | 选择方式 | 停滞/重启 | 失败/备份 |
|---|---|---|---|---|---|
| ForgeKernel | 里程碑依赖图 + 内/外两层循环 | **是**（perf 回退保留，仅正确性 revert） | student 迭代 + meta diagnose/patch（基于 lever price） | `detect_plateau`（window=3，1.5% 噪声底）→ meta；reopen 依赖闭包 | REVERT_PATCH + 回滚账本；reopen 预算 |
| SKS | 行历史 + 父/祖先两级 | **是**（backup / recover / ancestor） | 4 动作菜单 + posterior + 期权价值 | pending recoveries 可在后续 slot 启用 | Main+Backup、AST 去重、预算感知 |
| ModelBlaster/KernelBlaster | 多 rollout + variant/图级 beam | **是**（promising 给下一 rung；sequential halving） | UCB1 bandit over (state, technique)；headroom 预算 | expectation test 拒绝/继续；preapply audit revert | 结构化知识库、失败原因/先验 |
| TileCas | 候选树（快照 + node.json） | **是**（exploration 与 best 分开） | 同一 agent 显式 stay/lower/rollback | rollback 恢复完整 parent 树；无固定阈值 | 完整树备份；disposition 记录 |
| KernelOPT | SearchTree + beam forest | 部分（correct 节点都保留；按 UCB 选） | UCB over leaves；beam 按 chain 多样性 | 多链 + `global_best` 分离 | 策略记忆/避免规则；树持久化 |
| AutoComp | beam | **是**（前 2 轮允许 10% 回退；incumbent 豁免） | beam + 父对 crossover + 去重等级 | 停滞触发 exhaustive；early stop | reimplement failed；translation score |

---

## 8. 对我们 `kernel-agent` 的最小改造建议（按性价比）

1. **版本节点化（先做，低风险）**：`versions.jsonl` 增加 `parent_id`（提交父版本/候选父）、`direction`、`disposition`（promoted / exploration / rejected）；`state.json` 增加 `nodes` 与 `selected_node`。`ctx.current_code` 仍保留，但改为"当前选中节点"的代码。
2. **选择器**：先做 TileCas/TileCas-style 小树 + KernelOPT 式 UCB：保留正确节点；B=2 时按 `chain_id` 取每链最优，再按 UCB 选下一个要扩展的节点（Q 可用 `log(speedup)`，探索常数 c≈1.4）；没有把握时退回当前 best。
3. **保留探索候选**：每步除了主候选（过 1.05 门才提交），允许把一个"正确但 ≤1.0× 或未过门但结构不同"的候选写入 archive（对应 ForgeKernel relaxed-revert / AutoComp keep_factor / TileCas exploration），避免一次坏抽样丢弃方向。
4. **停滞判断改用窗口**：参考 ForgeKernel `detect_plateau`：最近 3 次评估没有超过 1.5%（相对）的新 best 才触发"诊断/重启/换根"，不要用单次失败或绝对计数 `MAX_ATTEMPTS_*` 直接判死。
5. **菜单级多样性**：AutoComp 的 `prevent_duplicate_level` 思想；同父候选去重 + 停滞时对策略菜单穷举一轮（`exhaustive`）或 MEAKO 式 `FALLBACK`（回到各方向历史最好）。
6. **失败重试**：编译/正确性失败带错误信息再修一次（我们现有 repair 循环可检查是否覆盖；AutoComp `reimplement_failed` / SKS backup 可对照）。
7. **跨 run 记忆（可选）**：KernelOPT `OptimizationMemory` 的 `success_rate × avg_speedup` 或 `avoid` 规则；对应我们 knowledge 层的策略统计，不影响当前 prompt 结构。

> 所有改动均在"搜索层 + archive 字段"，单步引擎（测量/诊断/生成/验证/审计/续跑）不动；与 `07-search-shell-plan.md` 的 P0→P1 对应。
