# 外部论文与开源实现调研（2026-12）

> 论文：`/data/lihl/papers/kernel-agents/`（24 篇 PDF）
> 代码：`/data/lihl/ref/kernel-agents/`（20 个仓库）

## 一、五类工作

### A. 搜索策略

| 工作 | 机制 | 结果 |
|---|---|---|
| AVO `2603.24517` | agent 自身做变异算子，单 lineage 7 天 / 40 个 commit | B200：cuDNN +3.5%、FA-4 +10.5% |
| AdaExplore `2604.16625` | 失败→规则记忆 + MCTS；small step（reviser）/ large step（tuner） | KernelBench L2 3.11× / L3 1.62× |
| SKS `2612.07459` | 组合编辑 + 可执行 backup + 预算感知估值 | 59 任务 geomean 2.196×；133 个 backup 中 11 个超过当前最优 |
| SpecGen `2606.17518` | 投机生成候选，合格即提前终止 | 降低生成延迟 |
| KernelSeek `2611.03517` | 提问驱动（agent 自己索取所需信息/工具） | 133 步停在 0.50× → 1.13×，最终 1.16×/1.46× FA3/FA4 |
| KernelPro `2606.26453` | 15 个 micro-profiling 分析器 + MCTS + search memory | KernelBench 2.42/4.69/5.30× |

### B. 评价与基准

| 工作 | 指出的问题 | 做法 |
|---|---|---|
| Beyond Speedups `2612.15895` | speedup 依赖基线，不能衡量进步 | capability / correctness / coverage 三维 |
| KernelAudit `2611.15506` | validator 本身可被绕过 | 契约式审计 |
| Red-Teaming the Reward `2611.38125` | 降精度、CUDA Graph 重放等假加速 | 专用验证器 |
| Correct but Unsafe `2612.06798` | 过测试 ≠ 内存/线程安全 | 实证 + 安全检查 |
| Tolerance Threshold `2611.40607` | 容差阈值决定"能不能过" | 系统研究阈值影响 |
| D2K-Bench `2610.03226` | runtime 分不清"没找到设计"还是"没实现好" | 26 任务/85 workload，L1/L2/L3 指导配对实验 |
| MetaKernelBench `2610.05014` | 知识是否可复用没被测过 | 度量经验迁移 |

**D2K-Bench 关键数字**（B200，5 个模型，130 个 model–task 对）：指导使正确率 93.1%→98.5%，性能分 1.46→1.95，但**实现完整度只有 57→70/100**——即使给了专家指导，仍有约 30% 的设计属性没被实现。

### C. 知识形态

| 实现 | 形态 |
|---|---|
| KernelPro | 专家启发式 → 可插拔分析工具（8 ncu + 5 nsys + 2 SASS） |
| AscendEvolve `2610.27588` | 外部知识库 + 检索 + provenance，按任务切片注入 |
| AdaExplore | `skill_memory/`：失败提炼成一行规则，跨任务复用 |
| kernel-opt-agent | `kernel-KBS`：SQLite 索引 PR/diff/文档，可按架构/语言/症状过滤 |
| CuTeGen | 按语言分套的 prompt 包（initial / optimization / debugging guide，共 3897 行） |
| AKO4ALL | 几乎没有知识，只有 175 行协议 |

### D. 训练

CUDA Agent `2602.24286`（RL；L1/L2/L3 100/100/92% 比 torch.compile 快）、KernelZero `2609.33074`、Dr. Kernel / KernelGYM、AutoTriton、以及"7B 小模型 + 交互策略"实证 `2611.12079`（交互策略比模型规模更关键）。

### E. 系统与安全

SpecGen、Argus `2609.12299`（区域级测量）、Event Tensor（megakernel）、KernelArmor `2611.18754`（SMT 验证内存/线程安全）、LARK / Lean 形式化验证。

## 二、开源仓库

| 仓库 | 星 | 值得看什么 |
|---|---|---|
| `meta-pytorch/KernelAgent` | 645 | `Fuser/auto_agent.py`：auto-router 先选策略与预算；extract/dispatch/compose 分阶段 prompt |
| `BBuf/KDA-Pilot` | 319 | 冻结 production shapes、多 shape geomean、bit-exact 正确性 |
| `Dogacel/auto-gpu-kernel` | 319 | `kopt/loop.py`：max_iterations + USD 预算 + 连续 3 次无实验停止；持久会话；`experiments/exp_N/{plan,result}.md` |
| `TongmingLAIC/AKO4ALL` | 390 | 175 行协议：一步一方向、median/min/max、HEAD 回最优、停止要证据 |
| `TongmingLAIC/AKO4X` | — | master + 子 agent campaign、`reference/` 跨轮记忆、retrospective |
| `caoshiyi/K-Search` | 145 | 搜索式生成 |
| `hkust-nlp/KernelGYM` | 225 | RL 训练环境 |
| `minho-fan/kernel-opt-agent` | — | 技能分层 loop/profile/KBS/benchmark + 迭代门禁脚本 + hypothesis 纪律 |
| `taratt/cutegen` | — | 按语言分套的 prompt 包 + debugging guide |
| `StigLidu/AdaExplore` | — | MCTS + 分级奖励 + reviser/tuner 两种动作 |
| `baidu-baige/KODA` | — | kernel_sandbox + minisweagent |
| `ScalingIntelligence/KernelBench` / `flashinfer-ai/flashinfer-bench` | — | 评测协议（容差、trial 数、geomean） |
| `youyve/awesome-kernel-agent` | — | 192 个 agent、36 个基准的索引 |
| `microsoft/antares` | 469 | 多平台 kernel 生成/优化引擎 |
| `AMD-AGI/AgentKernelArena` | 125 | agent 评测/训练平台 |

## 三、六个可借鉴的实现细节（带出处）

1. **分级奖励**：AdaExplore `agent/utils.py:110` —— 未编译 0、编过但不正确 0.05、正确 0.4~1.6；
2. **两种动作**：AdaExplore `agent/actions.py` —— `single_small_step`（reviser，`str_replace` 局部改）与 `single_large_step`（重新提案）；
3. **任意基座**：AdaExplore `agent/mcts.py` 的 `context_node_ids` —— 新节点可从任意历史节点（或组合）生成；
4. **迭代门禁**：kernel-opt-agent `skills/kernel-loop/scripts/check_iteration_gate.sh` —— 每版必须有 correctness.md、ncu_summary.md、kbs_evidence.md、hypothesis.txt，gate 不过不许建下一版；每个 transition 只改一个变量；
5. **计时协议**：AdaExplore `tuner_prompt.py` —— warm-up 3 次，性能测试 100 次，运行时包含在最终结果里；
6. **分阶段请求**：KernelAgent `Fuser/auto_agent.py` —— router / extract / dispatch / compose 四段独立 prompt 与预算。

## 四、共识与分歧

- 共识：**评价必须可信**、**一步一个变量**、**每步留可回溯记录**、**知识要可检索**；
- 分歧：要不要树？AVO 用单链、AdaExplore/KernelPro 用 MCTS、SKS 用组合编辑+备份、AKO4ALL 用纯贪心——说明**搜索结构不是关键，评价与归因才是**；
- 明确不适用我们的：完整 MCTS（节点含 NCU，太贵）、训练路线（成本量级不同）、3897 行 prompt 包（与"通用"定位冲突）。
