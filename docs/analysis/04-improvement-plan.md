# 改造方案：四件事（P0）

> 目标：让"策略对 / 策略错 / 实现弱"三者可区分，并使判断建立在可信测量上。
> 约束：不引入树搜索、不换模型、不改编译链；全部改动约 250 行，可独立回退。

## 0. 总览

| # | 改动 | 主要文件 | 量级 | 开关 |
|---|---|---|---|---|
| C1 | 计时 5 次取中位 | `execution.py`、`protocol.py`、`gpu.py`、`config.py` | ~40 行 | `BENCH_RUNS` |
| C2 | 机制落实检测 | 新 `src/agents/mechanism.py`；`execution.py` 调用 | ~120 行 | `MECHANISM_CHECK` |
| C3 | 同策略二次尝试（带证据） | `agent.py`、`prompts.py` | ~50 行 | `RETRY_WITH_EVIDENCE` |
| C4 | 第二基座（best-uncommitted） | `agent.py`、`selection.py` 入参 | ~40 行 | `SECOND_BASE` |

依赖：C2 → C3（重试需要机制判据）；C1 独立；C4 独立但建议在 C1 之后（基座比较需要可信计时）。

---

## C1 计时 5 次取中位

### 现状
- `gpu.py:169` `exec_command(..., n_runs=1)`，无调用方传更大值；
- `execution.py:1011` 的 validate 是 "compile once, run once"；
- `protocol.py:63` 规定"多条 BENCH_LINE 是协议错误"。

### 改动
1. `config.py` 增加 `BENCH_RUNS = 5`（可被环境变量覆盖）；
2. `execution.py`：编译成功后循环执行 `BENCH_RUNS` 次，每次解析一条 `BENCH_LINE`，聚合：
   - `e2e_ms = median(runs)`；
   - 记录 `ms_min`、`ms_max`、`ms_runs`；
3. `protocol.py`：保留"单次执行只能有一条 BENCH_LINE"，但允许上层多次执行后聚合（不改单次语义）；
4. `Validation` 增加字段 `e2e_median/e2e_min/e2e_max/e2e_runs`，`speedup` 用中位；
5. 正确性检查仍只用第一次执行（省时间），数值不一致则直接失败。

### 测试
- 单测：mock 5 条 BENCH_LINE（0.98/1.00/1.02/1.05/1.20），断言 median=1.02、min=0.98、max=1.20；
- 单测：某次执行 BENCH_LINE 缺失 → 明确报错，不静默取其它值；
- 集成：同一二进制连跑两轮，中位差异 < 2%。

### 验收
- 日志出现 `runs=5 median=... min=... max=...`；
- 同一候选两次评测的判定一致率 ≥ 95%（此前约 80%）。

### 回退
`BENCH_RUNS=1` 即恢复旧行为。

---

## C2 机制落实检测

### 目标
判断"模型声称使用的策略机制"是否真的出现在生成代码里。

### 接口
```python
# src/agents/mechanism.py
FEATURES = {
    "cp_async":  [r"CP\.ASYNC", r"LDGSTS"],
    "mma":       [r"HMMA", r"OMMA", r"QMMA", r"WGMMA", r"UTCMMA"],
    "vec4":      [r"LDG\.E\.128", r"STG\.E\.128"],
    "swizzle":   [],          # 由源码判断：索引含 XOR
    "setmaxnreg":[r"SETMAXNREG"],
}

def detect(binary_path: str, source: str, sm: str) -> dict[str, bool]:
    """对已编译产物执行 cuobjdump --dump-sass，正则匹配；swizzle 看源码。"""
```

### 实现要点
- `cuobjdump --dump-sass <binary>` 不需要 GPU，离线可跑；
- 失败（无 cuobjdump / 解析失败）→ 返回空 dict 并在日志标记 `mechanism=unknown`，**不阻塞主流程**；
- 结果挂到 `Validation`：`mechanism: dict`；
- 首版只做 `cp_async / mma / vec4` 三项（最稳定），swizzle 与 setmaxnreg 后补。

### 测试
用固定 SASS 文本片段做单测（不依赖真编译）：
- 含 `LDGSTS` → `cp_async=True`；
- 只含 `FFMA` → 全部 False；
- 含 `LDG.E.128` → `vec4=True`；
- 空文件/异常 → `unknown`，不抛异常。

### 验收
准备 4 个已知 kernel（朴素 / float4 / cp.async 流水 / TC），检测结果全部符合预期；对 20 条历史记录人工抽检，误判 ≤ 1 条。

### 回退
`MECHANISM_CHECK=0` 关闭，`Validation.mechanism` 为空 dict。

---

## C3 同策略二次尝试（带机制证据）

### 现状
验证通过但慢的候选会 `pop` 掉 `technique_fails`，且下一步通常换策略；没有"带证据重试"的机制。

### 规则
```
若 chosen_strategy 期望机制 M，且 validation.mechanism[M] is False：
    下一步强制：same technique + same base + attempt_no+1（≤2）
    prompt 中追加实证：
      "你声称使用了 {M}，但生成的 SASS 中没有对应指令。请只修改与该机制相关的部分。"
否则按正常流程选择。
```

### 状态
`agent.py` 增加：
```python
self.pending_retry: dict | None  # {technique, base_id, missing: [..], attempt: 1|2}
```

### 测试
- 单测：mechanism 缺 cp_async → 下一步 technique 相同、base 相同、prompt 含证据句；
- 单测：连续两次仍缺 → 清除 pending_retry，恢复正常选择；
- 单测：mechanism=unknown 时不触发重试。

### 验收
构造"模型未写 cp.async"的用例，第二次生成能补上（人工确认 2 个算子）。

### 回退
`RETRY_WITH_EVIDENCE=0`。

### 续跑触发口径（continuation）

- 触发条件：**所有**验证通过但 speedup ≤ `COMMIT_SPEEDUP_THRESHOLD`（默认 1.05x）的候选都要做深度分析；不存在“接近门限才分析”的条件。
- `_attempt_was_close`（阈值 `PREVIOUS_DIFF_MIN_SPEEDUP=0.9`）只用于 generation prompt 决定是否展示上一次的 diff，**不得**参与续跑触发。
- 深度分析输出 `CAUSE` / `DECISION: CONTINUE yes|no` / `FIX`；`CONTINUE yes` 时下一步用同一策略重生成并传入 FIX，预算 `1 + MAX_CONTINUATION_STEPS`；同一策略连续 3 次未提交后放弃。
- 测试：`test_far_below_gate_candidate_still_triggers_continuation` 用 0.5x 的正确候选验证会调用 `build_continuation_prompt` 并写入 `continuations.jsonl`。

---

## C4 第二基座（best-uncommitted）

### 现状
只有 `current_code`；验证过但未达门槛的候选被丢弃。

### 改动
- 状态新增 `backup_code / backup_e2e / backup_features`；
- 规则：候选验证通过、速度优于当前 backup、但未过 commit 门槛 → 存为 backup（仅保留一个）；
- 选策略时传入两个基座的结构特征，若策略前置条件与 `current` 不匹配而与 `backup` 匹配 → 本步基座用 backup；
- 提交成功后清空 backup（其价值已被 current 覆盖）。

### 测试
- 单测：1.03× 且带 smem 分块的候选 → 成为 backup；
- 单测：策略要求 smem 分块、current 无、backup 有 → 选中 backup；
- 单测：commit 后 backup 清空。

### 验收
人为构造上述场景，日志显示 `base=backup (reason=precondition)`。

### 回退
`SECOND_BASE=0`。

---

## 实施顺序与验收指标

```
C1（独立，先做） → C2（提供判据） → C3（消费判据） → C4（扩展基座）
```

对比基线（各 20 个算子）：

| 指标 | 现状 | 目标 |
|---|---|---|
| commit 率 | 3.5% | ≥ 8% |
| 同策略复读率 | 53.6% | ≤ 30% |
| 机制落实率（有策略声称时） | 未知 | ≥ 60% |
| 单次判定重复一致率 | ~80% | ≥ 95% |

## 不做（本方案范围外）

- 树搜索 / bandit（等 C1–C4 稳定后评估）；
- 诊断审计与 lessons 库（见 `05-validation-plan.md` 实验 3）；
- 请求拆分（诊断/选策略/生成/修复四次调用）——收益明确但改动面大，作为下一阶段；
- prompt 瘦身与知识检索化——同上。
