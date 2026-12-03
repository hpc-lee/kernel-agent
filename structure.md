## 总览

```
https://run_optimization.py 
  └─ 每算子一个协程（concurrency 并发；故障算子隔离，不退出进程）
       ├─ initialize()   一次   验证种子 → V0 基线 → LLM 分桶 → 每桶一个 .cu
       └─ run()          N 步   每步：每桶并发跑一条链 → 文本合并 → 逐桶门禁 → 提交 → 可能重分桶
```

核心不变式：
- **桶文件是迭代单元**：`bucket_files/<桶>.cu` 是一份完整可编译的 TU（自己的 include/kernel/launcher），模型只看、只改自己那个桶。
- **唯一度量是 driver 报的每 shape `e2e_ms`**；kernel 时间只来自 NCU，不参与判门。
- **唯一提交判据是 `gate.decide`**：桶内 e2e 几何平均 ≥ `BUCKET_GAIN_THRESHOLD`（1.02）。

---

## 一、启动

`scripts/run_kernel_agent.sh`：预检 LLM → `start_servers.sh` 拉起编译服务(2011)/GPU 服务(2002) → 跑 `run_optimization.py`。

`run_optimization.py`：
- 每个算子目录必须含 `init.cu` / `driver.cpp` / `ncu_driver.cpp`（:28）。
- 输出 `output/<model>/<experiment>/<算子>/`。
- 全局熔断：掉卡 → `GPU_LOST` 取消全部；同一崩溃签名在 ≥3 个算子复现 → `CODE_BUG` 停 run（:60）。
- `process_problem`（:148）：`RESUME=false` 清目录 → `initialize()`（受 `INIT_CONCURRENCY` 节流）→ `run()`；
  任一步失败只记 `operator isolated (...)`，其他算子继续。

## 二、算子任务的三个文件

| 文件 | 作用 |
|---|---|
| `init.cu` | 种子 kernel，定义 `launch_gpu_implementation` |
| `driver.cpp` | 验证 + 计时；`main` 里先跑 numerics，全过再 `bench_all()` |
| `ncu_driver.cpp` | 单次启动的采集壳（NCU 只剖它） |

driver 输出契约（harness 只认这几种行）：
- `FAIL <key> dist=<n> <tag> maxdiff=<x>`
- `passed: N/M checks` / `failed: N/M checks`
- `BENCH_LINE {"key","e2e_ms","params","bytes","ncu_argv"}`：每 shape 一行，数值全过后才打印
- `BENCH_INVALID`：driver 自己判该 shape 计时不可信

## 三、`initialize()`（opt_ncu.py:2836）

1. **作弊扫描**：历史 `V*/init.cu`、`current.cu` 查厂商库调用，命中标 invalid 并回滚（失败只 warn）。
2. **编译+验证种子**：失败喂 LLM 修复，`INIT_MAX_FIX_ATTEMPTS`=10 次上限；掉卡/服务不可用不修直接抛。
3. **采集 V0 基线**：取这次验证的 BENCH_LINE 全集
   - `_seed_shape_bench` 冻结（只算总加速比，永不再测）
   - `_current_shape_bench` / `_current_snapshot` 作为现任者初值（门禁比较对象）
   - 同批保存 driver 自报的 `params` / `bytes` / `ncu_argv`
4. **LLM 分桶**：`reclassify_buckets(step=0)`，5 次请求级重试；全失败或空答案 → 算子失败（无兜底划分）。
5. **覆盖校验**：每个 bench shape 代入谓词必须恰好命中 1 个桶（gap/overlap 报错）。
6. **提交 V0**：`current.cu` = `previous.cu` = 种子原文（无标记、无 dispatch），`commit_version(0)`。
7. **逐桶渲染**：`render_bucket_file(桶, 种子)` → 门禁 → 写 `bucket_files/<桶>.cu` → **每桶单独编译验证**。
8. 写 `partition.json`（`[{bucket, members, predicate}]`，桶序即分类键序）。

初始化阶段不做 NCU。

## 四、桶文件模型

**桶文件长什么样**（`render_bucket_file(bucket, code)`，buckets.py:3060 是唯一构造器）：
- 所有文件作用域符号加 `<桶>_` 前缀；`launch_gpu_implementation` 是唯一不前缀的名字；
- launcher 定义行前/收尾 `}` 后包一对 `// ==== BUCKET: <桶> BEGIN/END ====` 标记；
- 输入可以是种子或本桶旧文件（幂等重剥重包），带别的桶的标记 → `RenderError`。

**写点/读点门禁** `assert_bucket_file`（:3141）：
恰好一对本桶标记 + 标记内有唯一 launcher + 符号不重复（`assert_symbol_uniqueness`）
+ 前缀归属（`assert_prefix_ownership`）+ 单一实现（`assert_implementation_uniqueness`，实际 `<<<>>>` 的 kernel 名 ≤1）。

**与分区对齐** `reconcile_bucket_files`（:2483），每轮开头跑：
- 已存在文件不动（保留演化）；新桶从"成员交集最多的旧桶"继承并改前缀，无前任用种子；丢弃的桶删文件；造不出文件直接抛错。

**合并** `merge_bucket_files(files, partition, params_map)`（:3354），纯文本、确定性：
```
<去重 include>
<各桶 kernel/helper 原文>
extern "C" void launch_gpu_implementation(<签名，各桶一致>)
{
    long long _kb_numel = ...;                    // 谓词用到 numel 时
    // ==== BUCKET: b1 BEGIN (dispatch: <cond>) ====
    if (<cond1>) { <b1 launcher 体> }
    else if (<cond2>) { <b2 launcher 体> }
}
```
合并前校验：桶集合一致；每个文件过 `assert_bucket_file`；各桶签名归一后一致（`extern "C"` 视作不存在）；
谓词能落到 launcher 的数值参数名；`params_map` 给定时每个 shape 恰好命中 1 个桶。

## 五、`run()`（opt_ncu.py:3484）

```
for step in 0..N-1:
  ① [早停] EARLY_STOP=true 时每桶投票，全 YES 且 epoch/members_hash 匹配才停（默认关）
  ② [步首] _adopt_partition 让文件等于分区；_sync_partition_record 同步 partition.json
  ③ [步首] _sample_bucket_durations：对每桶每个成员 shape 采 kernel duration（键=文件 mtime+size，增量缓存）
  ④ [核心] 每桶并发跑一条链，唯一同步点 = 全部链结束
  ⑤ 预编译 lint（nvcc -fsyntax-only；错误全落在一个桶时只重写该桶）
  ⑥ 整轮编译+数值验证 current.cu（= 合并产物，无二次渲染）
  ⑦ 整轮门禁：逐桶 gate.decide，得 take 列表
  ⑧ 有 take → 提交 V<n>；无 take → "验证通过但未提交"，不算失败
  ⑨ [步尾] 证据门控的重新分桶请求
  ⑩ 3-strike 熔断：同一错误连续 3 步 → 算子终止
```

**单桶链**（`_run_bucket_chain`，:6011）：
1. 读本桶文件（不存在 = harness bug，抛 `OperatorStateError`）
2. numerics 熔断：≥5 次连续数值错 + ≥2 shape maxdiff 稳定 + 窗口内无提交 → 本轮跳过该桶
3. 路由：`share_b = mean( max(0, e2e-kernel_duration)/e2e )`，≥ `LAUNCHER_ROUTE_SHARE`(0.20) 走 launcher，否则 kernel
4. 选向
   - launcher：`_select_launcher_optimization`（按 host share 分段给先验）
   - kernel：先采本桶 details NCU（代表 shape = 本桶 e2e 最大成员），再 `select_one_bucket`（Stage1 瓶颈 → Stage2 技术）
   - 结果一律经 `bucket_direction` 构造（唯一构造器，强制键集）
   - 同一 (桶,瓶颈,技术) 连续失败 10 次 → 带 exclude 重问一次；选型异常连续 3 次 → 熔断
5. **生成/修复循环**（预算 10 次）
   - 模型输出本桶**完整文件**（一个 code fence）
   - 格式错不耗预算，但同一错误连续 3 次熔断（F-2）
   - launcher 路线：只许改 launcher 体，签名/kernel 区字节不变
   - 写点门禁 → `render_bucket_file` 渲染成将来落盘的字节 → 写 trial → 编译+验证
   - 编译/数值失败 = 消耗 1 次预算，错误回填；同一 (kind, 错误 md5) 连续 2 次 → 签名熔断并把该技术加入黑名单
6. **桶级门禁** `_bucket_gate`（`gate.decide` 薄封装）：本桶成员 e2e 几何平均 ≥1.02 → committed
7. committed → 重新渲染 trial 并滚动覆盖 `bucket_files/<桶>.cu`

**提交**：合并产物即验证的字节；`_persist_render` 原子写 `current.cu`/`previous.cu`；
`commit_version` 写 `V<n>/init.cu`、`meta.json`、`versions.jsonl`、`versions/index.jsonl`；清该桶 NCU 槽与签名黑名单。

**步尾重分桶**（`_redeclare_ask_reason`，:449）：只有四种触发才问 LLM——
`first_ask` / `contract_since_ask` / `commit_since_ask` / `grey_pending_gap`；否则跳过。
问时带上本轮 `_round_arm_benches`（每桶 trial 的全 shape 实测），缺同臂 pair 时现场补测。

## 六、分桶裁决（database.py 内）

**输入证据全部由 harness 算好**：resource 表（params/bytes/numel/eff_bw/L2）+ 断点扫描
（B0 单位成本跳变、B1 带宽悬崖、B2 跨 L2、B3 数量级跳、对现有划分的 prior/posterior 校验）
+ 第二轮起的交叉臂表（同 shape 在各桶 arm 下的实测中位数）。方法论来自 `knowledge_base/multishape-bucketing.md` 的注入块。

**声明格式**：`AXIS: <p<k>|numel>` + 每桶一行半开区间 `[lo, hi)`；桶名由 harness 分配（bucket1..N）。

**机械裁决**（`_select_bucket_classification`）：
| 规则 | 结果 |
|---|---|
| 成员分区与现状相同（不管名字） | `IGNORED_EQUIV`，什么都不动，不 bump epoch |
| 重切已合并关闭的边界（无 ≥1.15 同臂比值 ×2） | 拒绝 |
| 每个移动的 shape 算 `ratio = 旧桶ms/新桶ms` | A≥1.10 允许迁移；B(1.05~1.10) 或 no_pair → 整份声明降为 KEEP；C≤max(1.05,噪声带) → 机械合并两桶 |
| 3 epoch 内移动 ≥2 次 | 直接按 C 合并 |
| 两次接受的重分桶间隔 <3 步 / 移动 shape 数 <1 | 拒绝 |
| 桶数 >8、任一桶 0 成员、中间桶无扫描 tag、后续轮声明 1 桶 | 拒绝 |

## 七、选型（database.py）

- **Stage 1 瓶颈**（`_select_bottleneck`）：先读代码的三类（算法冗余/指令组合/线程发散），再读 NCU 的其余类别；
  附确定性饱和锚（`saturation.check_saturation`，绑定资源 ≥85% 且无浪费证据才算饱和，只能否决停机）
  + 历史统计锚（`bottleneck_rules`，73k replay 样本）+ 实测时间占比。
- **Stage 2 技术**（`_select_technique`）：该瓶颈下的 technique + combination 菜单，每条附 brief/风险画像/本内核战绩；
  launcher 瓶颈只给 launcher 侧；多 shape 剔除 call 级 async 类；附协同注记与位置预期（V1/V2-4/V5+）。
- 名字解析容忍大小写/首 token/编辑距离 2 的拼写错误。

## 八、测量链路

`_compile_and_validate`（:2324，唯一编译入口）→ `KernelProfiler.compile_and_validate`（profiling.py:339）：
1. HTTP 到编译服务（cmake + make；`sm_90a` 等由 `GPU` 环境变量固定；构建前过 `lint_launcher_contract`）
2. HTTP 到 GPU 服务跑二进制（`GPU_EXEC_TIMEOUT`=120s；worker 钉卡；死卡立即失败）
3. 校验 `passed` 行 → 否则 NumericsError / CrossCallStateError
4. 解析 BENCH_LINE → `last_shape_bench` + `build_snapshot`（每 run 唯一快照）+ `last_call_shape_bench`（并发链安全）
5. 稳定性压测：另起一次 `KB_STABILITY_STRESS=1`，1+16 次重复启动，有 `STABILITY_FAIL`/无输出崩溃 → 拒绝

NCU：`profile_details` 用 `ncu_driver.cpp` 编一颗二进制，先采一条 duration 找**最重的 kernel**（top-1），
再对它采 SpeedOfLight + 一组指标；cluster kernel 报 LaunchFailed 时自动切 app-replay。
步首的 duration 采样用更轻的 `kernel_duration_only`。采集点 argv 优先用 driver 自报的 `ncu_argv`。

## 九、落盘产物

| 路径 | 内容 |
|---|---|
| `partition.json` | 桶划分唯一真相（桶序 + members + predicate） |
| `bucket_files/<桶>.cu` | 每桶完整 TU（迭代单元，提交时滚动覆盖） |
| `current.cu` / `previous.cu` | 现任合并产物（原子写） |
| `V<n>/{init.cu,meta.json}` | 每次提交的完整产物 + 元数据（快照身份/每 shape 时序/决策对） |
| `versions.jsonl` / `versions/index.jsonl` | 提交账本 |
| `optimization_log.jsonl` | 步级/桶级事件（`scope=operator|bucket`） |
| `bucket_history.jsonl` | 每桶旅程（跨重划分可 grep） |
| `attempt_history.jsonl` | 每轮选型结果 |
| `ncu_collections.jsonl` | 每次 NCU 采集 provenance |
| `llm_requests/` `llm_responses/` `llm_reasonings/` `llm_call_stats.jsonl` | LLM 三件套 + 统计 |
| `run.log` | 主日志（北京时间） |

## 十、已知遗留（读码时核到，不影响主流程）

1. `buckets.py:547` 的 `render_bucket_file` 被 :3060 同名覆盖，从加载起就是死代码。
2. 旧"共享区/片段"模型函数（`bucket_program`/`render_program`/`strip_arms`/`split_program`/`render_bucket_structure`/`repartition_incumbent`）src 内已无调用方，仅测试引用。
3. `_ask_redeclare_buckets`（:2360）src 内无调用点（仅测试）。
4. `_merge_arm_errors` 只读不写（:6411），链开头"上轮合并错误"恒为空。
5. `contract_since_ask` 标志无写入点，实际只有 `first_ask`/`commit_since_ask`/`grey_pending_gap` 三种触发。
6. `database._bench_keys` 全仓库无赋值点，`MULTISHAPE_BANNED_TECHNIQUES` 的两处过滤当前恒不生效。
7. `BENCH_MAX_BYTES_PER_SEC` 已无消费者；`_collect_bucket_profiles`、`profiling.validate_median` 无生产调用方。
8. 默认快测集当前 33 项失败 + 3 模块 import 失败：工作区已删函数（`carries_shared`、`_load_step_count`、`_median` 等）仍被测试引用，属测试未同步，非运行路径缺陷。
9. `docs/BUCKET_AS_TU.md` 记录下一步方向（桶=真翻译单元、链接器合并、删掉 72% 的正则机器），当前仍是"文本标记 + 文本合并"。
