# 单 Shape 算子优化架构

本文件记录单 shape 阶段的迭代优化流程。单 shape 指一个算子任务只有一个目标 shape，
优化目标是在这个 shape 上把算子的端到端耗时（e2e）降下来；不涉及多 shape、分桶、
桶文件合并与重分桶（那部分以 `structure.md` 为准）。

## 总览

```
initialize()
  └─ 编译 + 执行 + 精度验证种子代码
       ├─ 失败 → LLM 修复（最多 10 次，硬编码）
       ├─ 修复成功 → 用修复后的代码覆盖算子任务的 init.cu，初始化完成
       └─ 直接通过 → 初始化完成

run()
  └─ 每个迭代步：
       1) NCU 轻量采集：本算子的 kernel duration
       2) 读取 driver 的 e2e_ms；non_kernel = e2e - kernel
       3) 路由：non_kernel / e2e > 20% ? launcher 瓶颈 : kernel 瓶颈
       4) 判断瓶颈：LLM 在知识库对应类别中选择
       5) 选择策略：LLM 在该瓶颈的候选策略中选择
       6) 生成算子：LLM 输出优化后的完整代码
       7) lint（nvcc 语法）→ 编译 → 执行 → 精度验证
            失败 → 收集错误，LLM 修复当前优化代码（最多 10 次）
            10 次仍失败 → 本步结束，进入下一迭代步
       8) 测量新 e2e；speedup = 上一步提交版本 e2e / 新 e2e
            > 1.02 → 提交新版本，下一迭代步基于新版本
            ≤ 1.02 → 不提交，下一迭代步仍基于上次提交版本
```

## 一、初始化

1. 对算子任务（`init.cu` + `driver.cpp`）进行编译和执行，做精度验证。
2. 如果初始代码不正确：
   - 调用大模型修复，最多尝试 **10 次**。
   - 该次数默认 10，**硬编码，不在配置文件中修改**。
3. 如果修复成功：
   - 把修复后正确的代码写回算子任务的初始代码实现（覆盖原来的 `init.cu`），
     替换之前错误的代码。
4. 如果初始代码直接正确，初始化完成。

初始化阶段不做 NCU 采集。

## 二、迭代循环

### 2.1 测量与路由

每个迭代步开始时：

1. **NCU 轻量采集**：只采集本算子的 kernel 耗时（duration），不做详细指标采集。
   这一步的采集是轻量级的。
2. **e2e 耗时**：由 driver 在编译执行时测量并输出（`BENCH_LINE` 的 `e2e_ms`）。
3. **非 kernel 耗时**：`non_kernel = e2e - kernel`。
4. **路由比值**：`non_kernel / e2e`。
   - 比值 **> 20%**：判定瓶颈在非 kernel 部分，即 launcher / launch 没有实现好，
     走 launcher 优化路线。
   - 比值 **≤ 20%**：判定为 kernel 瓶颈，走 kernel 优化路线。

### 2.2 瓶颈判断

- **launcher 路线**：根据非 kernel 占比和代码，调用大模型在知识库中的
  launcher 侧瓶颈类别里选择瓶颈。
- **kernel 路线**：
  - 步首已经采集了所有 kernel 的耗时，找到**最耗时的 kernel**（top-1）。
  - 对这个最耗时的 kernel 采集**详细 NCU 信息**。
  - 基于这份详细 NCU 信息，调用大模型在知识库中的 kernel 侧瓶颈类别里判断瓶颈。

launch 与 kernel 各自有对应的瓶颈类别，均来自知识库。瓶颈判断由大模型完成。

### 2.3 策略选择

瓶颈确定后，在该瓶颈对应的策略集合中选择一个策略。
每个瓶颈对应多种策略，仍然调用大模型做选择。

### 2.4 生成与验证

1. 调用大模型生成优化后的算子代码。
2. 先做 **lint 检查**：用 `nvcc` 做语法检查。
3. 然后编译、执行、精度验证。失败可能发生在：
   - 编译阶段报错；
   - 执行阶段报错；
   - 精度验证不通过。
4. 如果失败：
   - 收集错误信息，调用大模型修改**当前的优化代码**；
   - 最多尝试 **10 次**；
   - 10 次都不成功，本迭代步结束，进入下一步。
5. 生成算子失败后的 10 次修复，属于**同一个迭代步内**，不单独算新的迭代步。

### 2.5 提交判据

1. 生成算子成功（lint、编译、执行、精度全部通过）后，测量它的 e2e 耗时。
2. 与上一步提交版本的 e2e 耗时对比：
   - `speedup = 上一步提交版本 e2e / 新 e2e`
   - **speedup > 1.02**：认为优化成功，提交这个新版本。
   - **speedup ≤ 1.02**：认为这个算子没有优化成功，不提交，进入下一步循环，
     继续选择瓶颈和策略、生成算子、编译执行、对比耗时。
3. 每个迭代步都基于**上一次成功提交的版本**进行。
4. 如果提交了新版本，下一步迭代基于新版本开始：
   - 重新采集 NCU kernel 耗时；
   - 计算 launcher 占比并判断瓶颈；
   - 如果是 kernel 瓶颈，重新采集详细 NCU 信息；
   - 选择策略并生成算子。

## 三、关键规则

| 规则 | 值 / 说明 |
|---|---|
| 初始化修复次数上限 | 10 次，硬编码，不在配置文件中修改 |
| 单步生成修复次数上限 | 10 次，属于同一个迭代步内 |
| launcher 路由阈值 | 非 kernel 耗时 / e2e > 20% |
| kernel 路由阈值 | 非 kernel 耗时 / e2e ≤ 20% |
| 提交阈值 | speedup > 1.02 |
| 提交度量 | driver 输出的 e2e_ms |
| kernel 耗时用途 | 只用于计算 non-kernel 占比和定位 top-1 kernel，不参与提交判据 |
| 迭代基准 | 上一次成功提交的版本 |

## 四、与多 shape 架构的边界

单 shape 阶段只有一个 shape、一个 kernel 目标，不包含：

- `partition.json` 与桶划分；
- `bucket_files/<桶>.cu`；
- 逐桶门禁与桶内几何平均；
- 文本合并与重分桶。

这些属于后续的多 shape 分桶架构，见 `structure.md`。

## 五、编译与 GPU 执行：共享 HTTP 服务（支持跨机器）

共享服务由 `scripts/start_shared_services.sh` 单独启动（服务器侧）。
优化侧不启动任何服务，只在配置中提供服务地址 `COMPILE_SERVER_URL` /
`GPU_SERVER_URL`，启动时检查两个服务的 `/health`。

编译和 GPU 执行都使用共享服务，通过 HTTP 传输：

1. **编译服务**
   - 客户端用 multipart 上传 `driver.cpp` 与候选 `.cu` 的**文件内容**，
     以及 `sm_version`、`job_name`。
   - 服务端在自己的工作区落盘，执行 cmake + make。
   - 成功时返回**二进制内容**（或可下载的地址）；失败时返回编译日志。
2. **GPU 服务**
   - 客户端用 multipart 上传**二进制内容**，以及 `args`、`env_vars`、
     `prefix_command`、`n_runs`、`timeout`。
   - 服务端在指定 GPU 上执行，返回 `stdout` / `stderr`。
3. **跨机器**
   - 客户端不假设与服务器共享文件系统；源码和二进制都通过 HTTP 传输。
   - 因此可以把 `COMPILE_SERVER_HOST/PORT`、`GPU_SERVER_HOST/PORT`
     指向远端机器上的共享服务。

### 客户端接入（另一台机器）

1. 复制项目到客户端（至少 `src/`、`scripts/`、`knowledge_base/` 和算子任务目录）。
2. 客户端只装 Python 依赖：`openai`、`aiohttp`、`loguru`、`pandas`、
   `python-dotenv`、`requests`；**不需要 CUDA / torch / nvcc**。
3. 配置客户端的 `.env`（`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`MODEL`），
   LLM 请求由客户端直接发出。
4. 客户端只需要覆盖两个服务地址（`GPU_MODEL` / `GPU_SM` 和算子路径已写在
   `scripts/run_kernel_agent.sh` 里，保持不变）：
   ```bash
   export COMPILE_SERVER_URL=http://<server-ip>:2011
   export GPU_SERVER_URL=http://<server-ip>:2002
   ```
5. 先在客户端验证连通：
   ```bash
   curl http://<server-ip>:2011/health
   curl http://<server-ip>:2002/health
   ```
6. 运行 `bash scripts/run_kernel_agent.sh`：
   - 源码在客户端读取后上传编译服务；
   - 编译出的二进制在客户端接收后上传 GPU 服务执行；
   - 产物和日志写在客户端本地 `output/`。

**与现有实现的差距**：

- 当前 kernel-agent 的编译链路传的是**路径**（`main_file` / `cuda_file`），
  服务端直接读本地文件；返回的也是服务端本地 `output_path`，客户端再去读。
  这只适合同机或共享文件系统，不能跨机器。
- GPU 链路已经是**二进制上传**（`/gpu/binary` multipart），本身支持跨机器，
  可以直接沿用。
- KernelBlaster 的 GPU 上传实现可以参考；但它的编译链路同样传路径，
  跨机器部分需要按上面的方式扩展，不能直接照搬。

改造点：

- 编译服务新增/改造 `POST /compile`，接收 multipart 源码内容，返回二进制字节。
- 客户端编译函数改为读本地文件内容并上传，收到二进制后写本地临时文件。
- 之后仍用现有 GPU 服务上传二进制执行。

## 六、策略文档格式

策略文档遵循统一章节格式：

```
# <name>
## Overview
## Principle              （可选）
## Applicable Scenarios
## Implementation Notes
## Code Example
## Caveats
## References             （可选）
```

组合策略文档使用：

```
# <name>
## Composition
## How They Fit Together
## Skeleton Code
## Source
```

分段规则：

- **策略选择 prompt**：只放实现章节之前的内容（Overview / Principle /
  Applicable Scenarios；组合为 Composition），即 selection excerpt。
- **算子生成 prompt**：只放实现章节及之后的内容（Implementation Notes /
  Code Example / Caveats；组合为 How They Fit Together / Skeleton Code），
  即 generation excerpt。
- 识别实现章节的标题：Implementation、Implementation Notes、
  Code Example、Code Template、Skeleton Code、How They Fit Together。
- 没有匹配章节的文档视为未按格式编写，选择与生成都使用全文；后续应补齐格式。

## 七、LLM 提案（知识库未覆盖时）

瓶颈判断和策略选择都允许模型在现有知识库确实不适用时提出新方案：

- 瓶颈阶段：
  ```
  PROPOSED_BOTTLENECK: <name>
  PROPOSAL_REASON: <实测信号、为什么现有类别不适用、应该优化什么>
  ```
- 策略阶段：
  ```
  PROPOSED_STRATEGY: <name>
  PROPOSED_STRATEGY_DESCRIPTION: <原理、适用条件、实现步骤、代码草图、坑>
  ```

落盘位置（对应算子的输出目录下）：

- `output/<model>/<experiment>/<operator>/proposals/bottlenecks.jsonl`
- `output/<model>/<experiment>/<operator>/proposals/strategies.jsonl`

每条记录包含时间、模型、route、实测证据、`code_head` 和提案内容。
提案只是额外建议，只落盘，不自动改写知识库；后续由人工/蒸馏流程审核后再并入。

## 八、代码清理与运行约束

- 旧流程代码直接删除，不保留兼容分支：旧的 cycles 提交逻辑、初始化多次采样、
  路径式编译、本地服务启动、GPU 型号枚举/探测、resume、`previous.cu` 等。
- 当前提交判据只用 driver 的 e2e；NCU 只提供 kernel duration 和诊断指标，
  不参与判门，代码中不再有以 cycles 判优的路径。
- 当前不做 resume：每次运行清空该算子的 output 目录，从 initialize 重新开始。
- 代码里只保留当前流程实际使用的函数和模块；删除无生产调用方的死代码。

## 九、实现状态（V2）

已完成（Phase 1–5）：

- 执行层：evaluator、七类 Failure、错误报告、5d 修复指引、16 次稳定性压测；
  稳定性片段默认执行 1 次，`KB_STABILITY_STRESS=1` 时执行 16 次；
- 知识/prompt 层：`KnowledgeBase` 启动时严格加载 JSON/markdown；策略 8 段、
  组合 5 段切片；cheating/pitfall matcher；5 个 prompt builder +
  `InjectionPolicy`；SOL + 30 指标 + NCU ADVICE；
- 编排层：measure/route、两阶段诊断/选型、生成、10 次修复循环、
  `KernelAgent` initialize/run/commit、artifacts；
- NCU：probe/detail 均带 `--target-processes all`；`<unnamed>::` / `void` /
  模板名清洗后用于 `-k`；probe/detail 失败抛 `NcuError`（含完整
  stdout/stderr），不再降级 code-only；日志记录指标行数与 ADVICE；
- 单 shape 边界：003/021/037 最小 2 步验证；003 V0 2.1709 → V1 0.5000 ms
  （4.34x）；021 识别 `KERNEL_OPTIMAL` 保留 V0；037 V0 1.8309 → V1
  1.0632 ms（1.72x）。NCU detail 均为 30/31 metric lines + advice=yes；
- 测试：95 项 unittest；`scripts/validate_knowledge.py` 校验知识库计数/段格式。

待完成 / P2：

- 提案的人工审核/并入流程（当前只落盘）；
- launcher share prior / escalation、prompt budget、cuobjdump kernel 名、
  确定性 BIND 判定。

## 十、模块结构（单 shape，V2）

- `agent.py`：`KernelAgent` 状态机（initialize / run / commit）。
- `selection.py`：测量/路由、诊断、选型、生成、修复循环。
- `prompts.py`：`Prompt` / `PromptSection` / `InjectionPolicy`、5 个 builder、
  菜单渲染。
- `knowledge.py`：`KnowledgeBase` 加载/校验、8/5 段切片、统计、
  cheating/pitfall matcher。
- `llm.py`：`ChatModel` / OpenAI 客户端/重试、字段与 code fence 解析。
- `execution.py`：七类 Failure、evaluator、错误报告、5d 修复指引、
  稳定性注入/判定。
- `protocol.py`：driver 输出、launch 头、kernel 名解析。
- `profiling.py`：NCU probe/detail、SOL + 30 指标、ADVICE 渲染。
- `artifacts.py`：版本、日志、history、proposal、prompt trace。
- `adapters.py`：编译/GPU HTTP 客户端、GPU info。
- 旧 `opt_agent.py` / `database.py` / `anti_cheat.py` / `code_pitfalls.py` /
  `utils/*` 已删除。

## 十一、知识库与 prompt 扩展点（V2）

- 规模：19 个瓶颈、147 条 optimization 条目、102 个唯一 technique、
  102 篇策略、30 个组合；39 synergy / 85+21 risk / 3 BIND / 6 type priors；
  C1–C10 / 19 策略映射 / 12 Pitfalls。
- 源数据：`optimization_database.json` + `strategies/*.md` +
  `combinations/*.md` + `reference/*.md` + `cheating_by_strategy.json` +
  `code_pitfalls.json`；启动时 `KnowledgeBase.load()` 一次性加载并严格校验，
  无 compiled 产物。
- 每个瓶颈的 JSON 字段：`bottleneck_definition`、`profiler_signals`、
  `diagnosis_method`、`route`、`optimizations`。
- 路由：launcher 只注入 `route=launcher` 的类别；kernel 注入其余类别。
  菜单由 `prompts.py` 渲染，知识层只提供结构化数据。
- 诊断方式：菜单按 `code` / `code+ncu` / `ncu` 分组；当前 3/3/13，
  `thread_divergence_high` 为 `code+ncu`。
- 策略/组合：策略 8 段、组合 5 段；selection/generation 分界为
  `Implementation Notes` / `Code Example`；组合成员用 `->` 分隔。
- 注入：generation 只注入命中的 C 条（组合取成员并集并标注“继承、未单独
  审计”）；repair 只注入 top-2 Pitfall，不含策略/NCU/history/反作弊。
- 扩展：改 JSON/markdown 即可；`KnowledgeBase.load()` 的计数/段校验是唯一
  门禁；`scripts/validate_knowledge.py` 只校验不生成。
- step / retry：step 只随策略迭代递增；step 内 repair retry 为 1..10；
  日志与 JSONL 含 `step N, retry X/10`。
