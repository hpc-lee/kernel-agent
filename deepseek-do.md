
## 时间戳约定

所有日志与 artifact 的时间都是**北京时间（Asia/Shanghai，UTC+08:00）**，由两层互不依赖的
机制保证：

- `src/config/config.py` 在 `load_dotenv()` 之后强制 `os.environ["TZ"] = "Asia/Shanghai"`
  并调用 `time.tzset()`（覆盖 `.env` 里可能存在的 TZ），使 loguru 的 `{time}`、
  `time.localtime` 和进程内所有 naive datetime 一致。
- `src/agents/artifacts.py` 的 `now()` 返回带显式 `+08:00` 的 tz-aware 时间，
  `BEIJING_TZ = timezone(timedelta(hours=8))`。它不依赖宿主时区。

写入点（全部经 `artifacts.now()` / `now_str()`）：

| 输出 | 位置 | 格式 |
| --- | --- | --- |
| `optimization_log.jsonl`、`versions.jsonl`、`error_events.jsonl`、`check_stats.jsonl`、`llm_calls.jsonl` | `artifacts.log_*` / `llm._record_call` | `YYYY-MM-DD HH:MM:SS`（无后缀，兼容既有解析） |
| `proposals/*.jsonl` 的 `time` | `artifacts.save_proposal` | ISO 8601 带偏移，如 `2026-12-09T08:56:34+08:00` |
| error 样本文件名戳（`errors/<stamp>_step...`）与 LLM trace 目录名 | `artifacts.log_error` / `llm.py` | `YYYYmmdd_HHMMSS_ffffff` |
| `harness.json` 的 `frozen_at` | `agent._freeze_harness` | `now_str()` |
| `run.log` | loguru | 本地时间（由 config 的 TZ 强制为北京时间） |

不允许再出现裸 `datetime.now()` / `datetime.utcnow()`；新代码一律用 `artifacts.now()`
或 `artifacts.now_str()`。护栏：`tests/test_artifacts_time.py` 断言 `now()` 偏移为 +08:00、
`TZ=UTC` 子进程仍输出北京时间、proposal 时间带 `+08:00`，并把一次最小写入产生的
所有 `*.jsonl` 的 `time` 与北京时间比较（误差 < 120 秒）。

## NCU kernel 名解析

NCU `-k` 的名单以**编译后二进制里的入口符号为唯一来源**：
`protocol.find_kernel_names_ncu(executable)` 用 `cuobjdump -symbols` 取 `STO_ENTRY` 行，
逐行 `c++filt`（失败则用原始 mangled），再经 `base_kernel_symbol()` 还原为裸标识符。
源码正则 `find_kernel_names()` 只作兜底（cuobjdump 不可用/无符号时）。

`base_kernel_symbol()` 的两条路径：

- demangled：去掉参数表、`(anonymous namespace)::`、模板 `<...>`、返回类型，取 `::` 最后一段
  （`void cutlass::Kernel<...>(Params)` → `Kernel`）。
- mangled（`_Z...`）：按 Itanium 的 length-prefixed 标识符读取，遇 `I`（模板参数）/
  `P`（指针）/`R`/`K`/`V` 停止，取最后一段（`_ZN7cutlass6KernelI...` → `Kernel`）。

`_cuobjdump_bin()` 依次找 `PATH`、`CUDA_HOME/bin`、`/usr/local/cuda/bin`、
`/usr/local/cuda-11.8/bin`；找不到时抛 `RuntimeError`，由 profiling 降级到源码正则。
二进制在本机，**不经 GPU/编译服务**。

`-k` 必须保留：`ncu_driver.cpp` 里的 `torch::randn` 等造数据 kernel 常比用户 kernel 更耗时，
去掉 `-k` 会把“最耗时 kernel”让给 torch 的随机数生成器。

`profile_kernel_durations()` 把符号名单存进 `profiler.last_kernel_names`，详情阶段直接复用；
两处 `No kernels were profiled` 改为大小写不敏感，报错附 `candidate -k names:`。

`NcuError` 与方向失败解耦：`agent.ncu_failures` 单独计数并写入 `state.json`
（旧 state 无此字段时按 0 恢复），成功探测后与 `direction_failures` 一起清零；
连错 `NCU_FAILURE_LIMIT = 20` 次才以 “instrumentation unavailable, not a direction fault”
中止算子。resume 的 `replay_history` 把 `failure_kind="ncu"` 排除在技术失败之外。
