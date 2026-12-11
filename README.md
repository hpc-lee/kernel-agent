# kernel-agent

Knowledge-base-guided CUDA kernel optimization agent. It repeatedly profiles a
kernel, diagnoses a bottleneck, selects an optimization strategy, generates a
candidate, validates it (compile + numerics + stability), and commits it when it
beats the current version by the configured gate.

## Architecture

```
operator dir (init.cu, driver.cpp, ncu_driver.cpp)
        │
        ▼
KernelAgent.initialize()  ── compile/validate seed ──► V0
        │
        ▼
run() loop (NUM_ITERATIONS)
  measure ─► diagnose ─► choose strategy ─► generate ─► repair/validate ─► commit?
        │                                                    │
        └────────────── state.json + optimization_log ◄──────┘
        │
        ▼
output/<model>/<experiment>/<operator>/{V*/init.cu, versions.jsonl, ...}
```

- `src/agents/` — the agent: profiling, diagnosis, strategy selection, prompt
  construction, generation/repair, execution validation, knowledge loader,
  resume state.
- `src/servers/` — shared HTTP services: `compile` (nvcc/ptxas/lint) and `gpu`
  (run binaries, NCU).
- `src/config/` — environment-driven configuration.
- `knowledge_base/` — strategies, combinations, bottlenecks, bind rules. Every
  document is validated at load time (sections, SM whitelist, code examples).
- `scripts/` — runners, service startup, knowledge validation, architecture
  matrix renderer.

## Requirements

- Python 3.11
- CUDA toolkit with `nvcc` (CUDA 11.8 is the tested setup; sm_86/A40)
- One or more NVIDIA GPUs for the GPU service
- An OpenAI-compatible LLM gateway

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # agent + test/lint tools
pip install -r requirements-server.txt     # + torch, only for the compile server
cp .env.example .env                       # fill in the key
```

`requirements-server.txt` needs a torch build matching the target CUDA toolkit
(for CUDA 11.8, install the cu118 wheel before/with this file).

## Configuration

All settings are environment variables (loaded from `.env` by
`src/config/config.py`). The most important:

| Variable | Meaning |
| --- | --- |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `MODEL` | LLM gateway and model name |
| `OUTPUT_MODEL_NAME` | directory name under `output/` |
| `COMPILE_SERVER_URL`, `GPU_SERVER_URL` | shared service URLs (defaults `:2011`, `:2002`) |
| `GPU_MODEL`, `GPU_SM`, `GPU_FORM_FACTOR` | normally auto-detected; override only if needed |
| `NUM_ITERATIONS` | maximum optimization steps (the only stop condition) |
| `RESUME` | `true` (default): continue from `state.json` when present; `false`: start over |
| `COMMIT_SPEEDUP_THRESHOLD` | commit gate, default `1.05` |

Each LLM request has an 1800 s wall-clock limit, measured from sending the
request to the end of its streamed output and covering its internal retries.
A continuation after hitting the max-token limit is a new request with its own
limit; there is no per-step budget.

## Run

Start the shared services once:

```bash
scripts/start_shared_services.sh
```

The standard regression runner checks the services and GPU target, then runs the
fixed operator set:

```bash
scripts/run_kernel_agent.sh
EXPERIMENT_NAME=my-round scripts/run_kernel_agent.sh
RESUME=false scripts/run_kernel_agent.sh
```

Or call the optimizer directly with any operator directories:

```bash
python scripts/run_optimization.py \
  --experiment-name my-round \
  /path/to/kernel-cuda-init/level1-oneshape/001_Square_matrix_multiplication
```

Every operator directory must contain `init.cu`, `driver.cpp`, and
`ncu_driver.cpp`.

### Operator tasks

The initial kernels come from
[kernel-cuda-init](https://github.com/hpc-lee/kernel-cuda-init). The
single-shape benchmark set used by the regression runner is
`level1-oneshape/`:

```bash
git clone https://github.com/hpc-lee/kernel-cuda-init.git
KERNEL_INIT_ROOT="$PWD/kernel-cuda-init" scripts/run_kernel_agent.sh
```

`KERNEL_INIT_ROOT` defaults to `/data/lihl/code/kernel-cuda-init`; set it to
your checkout if it lives elsewhere.

### Resume

- `RESUME=true` (default): operators with `state.json` continue from
  `next_step`; the code baseline is the last committed version
  (`V{version_count-1}/init.cu`). Correct-but-uncommitted candidates are kept
  only in `optimization_log.jsonl`.
- `RESUME=false`: the **entire experiment directory** is deleted first
  (all operators under `output/<model>/<experiment>/`), then the run starts
  from the seed.
- A fresh start (no `state.json` anywhere) also deletes the whole experiment
  directory.
- `state.json` is written atomically after initialization and at the end of
  every step; it stores identity, `next_step`, `version_count`, the working
  code sha/e2e, and the seed e2e. Strategy/bottleneck statistics are replayed
  from `optimization_log.jsonl` on resume.
- The per-operator `run.log` is appended on resume, so the interrupted run's
  history stays visible.

### Output

```
output/<OUTPUT_MODEL_NAME>/<experiment>/<operator>/
├── state.json                 # resume checkpoint
├── V0/, V1/, .../init.cu     # committed versions (V0 = seed)
├── versions.jsonl             # committed versions: e2e, own profile, base profile
├── optimization_log.jsonl     # every step: bottleneck, technique, outcome, e2e
├── run.log                    # per-operator log
├── harness/                   # frozen driver copies used for every compile
├── llm_requests/, llm_responses/, llm_reasonings/
└── errors/                    # raw service responses for failed attempts
```

`optimization_log.jsonl` has one row per step; a committed or no-commit row
carries the candidate's measured `e2e_ms` and `speedup`, while failed or
aborted rows leave both null. In `versions.jsonl`, `e2e_ms` is the committed
candidate's measurement, `base_kernel_ms`/`base_non_kernel_ms` are the
incumbent profile that drove the decision (null if NCU was unavailable), and
`kernel_ms`/`non_kernel_ms` are the committed code's own profile: they are
null at commit and filled by the next step's measurement of that version,
with `profiled_step` naming the step that took the profile.

## Tests and validation

```bash
python -m unittest discover -s tests
python scripts/validate_knowledge.py
python scripts/render_arch_matrix.py   # keep docs/knowledge-base-arch-matrix.md in sync
```

The unit tests use mocks for the LLM and the shared compile/GPU services; the
real services and a GPU are only needed for end-to-end runs.

## Knowledge base

`knowledge_base/` contains strategies (`strategies/`), multi-technique recipes
(`combinations/`), bottleneck definitions, and bind rules. Documents have a
fixed section structure and a strict `Target architecture` SM whitelist; the
loader fails loudly on malformed documents. See
`docs/arch-verification.md` for the official architecture requirements and
`docs/knowledge-base-arch-matrix.md` for per-GPU availability.

## License

See `LICENSE`.
