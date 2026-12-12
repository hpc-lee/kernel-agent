# 迭代流程对照：外部实现 vs 我们

## 一、五个实现的循环骨架

| 实现 | 一次循环 | 停止条件 | 记录 / 记忆 | 会话 |
|---|---|---|---|---|
| `auto-gpu-kernel` `kopt/loop.py` | 一个 turn：规划实验 → bench → 写 `experiments/exp_N/{plan,result}.md` | `max_iterations` / **USD 预算** / **连续 3 次无实验** | `bench.jsonl` + 每实验目录 | 默认持久会话 |
| `AKO4ALL` | 编辑 → bench → 写 ITERATIONS → git commit（四步强制连续） | 3 个方向试过 + 物理下限证据 | 每步一个 commit；HEAD 回最优 | 单会话 |
| `AKO4X` | master 10 步一轮：spawn 子 agent → 跑 → 归档 → 复盘 | 轮次 / 预算 | `reference/<family>/` 跨轮记忆 + retrospective | 子 agent 独立会话 |
| `kernel-opt-agent` | 版本 → 正确性 → profile → KBS 证据 → hypothesis → **gate** → 下一版 | gate 不通过不许进下一步 | `correctness.md`、`ncu_summary.md`、`hypothesis.txt` | 技能按需加载 |
| `KDA-Pilot` | 多 shape workload，冻结 production shapes，geomean + bit-exact | 任务级目标 | 每 kernel 的 `docs/results.md` | — |

共同点：**一次只做一件事、停止有条件、每步留记录、记忆持久**。

## 二、我们的流程（`src/agents/agent.py` 实读）

```
① measure(current)         measurement_cache 按代码 hash 缓存
② diagnose(measurement)    LLM；NO_LAUNCHER 时强制再测 kernel 级
③ choose_technique(...)    LLM；tried_on_version / technique_fails 仅作软提示
④ generate(candidate)      整文件重写，带 PREVIOUS ATTEMPT 段
⑤ compile + repair         MAX_REPAIR_CALLS（针对编译错误）
⑥ validate                 "Compile once, run once"（execution.py:1011）
⑦ speedup = current_e2e / validation.e2e_ms；> commit_gate(1.05) 才提交
⑧ step_count += 1，直到 NUM_ITERATIONS（默认 200）
```

### 与外部实现的逐项差距

| 维度 | 外部 | 我们 | 影响 |
|---|---|---|---|
| 动作粒度 | 局部编辑（`str_replace` / diff） | 整文件重写 | 已调好的部分被丢弃，改动不可归因 |
| 反馈等级 | 分级（编译 / 正确 / 速度分档） | 布尔（过 1.05） | "策略对但实现弱"被误杀 |
| 计时 | warm-up 3 + 100 次；或 median/min/max | 单次（`gpu.py` 的 `n_runs` 默认 1，无调用方传更大值） | 门槛建在 ±5% 噪声上 |
| 版本 | 任意历史节点可作基座；HEAD 回最优 | 只有 `current_code` | "换个基座就能成"不可能发生 |
| 记录 | 每版 correctness/ncu/hypothesis 产物 | 日志与 state，无固定产物契约 | 无法审计、无法复盘 |
| 停止 | 预算 / 3 次无提升 / 证据 | 固定 200 步 | 无效尝试耗尽预算 |
| 知识 | 可检索、带出处、可增长 | 99 条策略一次性注入 | prompt 过长，弱模型易迷失 |
| 请求 | 分阶段（router / extract / compose） | 一个巨型 prompt | 决策耦合、无法单独校验 |

## 三、三处"我们以为对、其实不对"的细节

1. **`tried_on_version` 不是黑名单**：`selection.py:826` 明确写着 "no entry is filtered for having been tried"，它是软提示。真正的问题是**一次失败后不会带证据重试**，下一步直接换策略。
2. **`technique_fails` 只统计编译/数值失败**：验证通过但太慢的候选会 `pop` 掉失败记录（`agent.py` 的 validation 成功分支），所以"慢"完全不进入失败统计——这掩盖了"实现弱"这一类。
3. **`protocol.py:63` 规定多条 BENCH_LINE 是协议错误**：这是"单次计时"的结构性根源，改成多次执行聚合需要同时改协议与调用方。

## 四、结论

差距集中在三处：**评价（布尔 vs 分级）、动作（重写 vs 编辑）、归因（无机制判据 vs 有）**。这三处都不需要引入树搜索或换模型。
