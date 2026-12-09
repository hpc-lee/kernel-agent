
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
