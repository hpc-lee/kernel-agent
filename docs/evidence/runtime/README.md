# Code Example runtime verification

Compile-checking a Code Example only proves that it is syntactically valid.
This directory adds a per-document driver, runs the example on the shared GPU
service, and compares the result with a CPU reference.

```bash
# Run every executable sm_86 example (through localhost:2002)
python3 docs/evidence/runtime/run_examples.py --keep-going

# Re-run selected documents
python3 docs/evidence/runtime/run_examples.py --keep-going --only tma_async_copy

# Merge compile + runtime results
python3 docs/evidence/runtime/summarize.py
```

- `common.py` — prelude shared by all drivers.
- `harnesses.py` — one `int main()` per executable document. The key is
  `strategy:<name>` or `combination:<name>`.
- `run_examples.py` — extracts the verbatim example, appends the driver,
  compiles with `nvcc -arch=sm_86`, and POSTs the binary to the shared GPU
  queue. Failures are recorded, not hidden.
- `summarize.py` — writes `../code_examples_runtime_summary.{json,md}`.

Only sm_86 is supported. Documents whose techniques require sm_90+ hardware
carry an upstream open-source reference instead of local code, so they are not
compiled or run here. `SM86_ALLOWLIST` in `run_examples.py` holds the three
documents the compile gate skipped conservatively even though their examples
only need sm_86.

Each driver uses the launch configuration implied by its example (block size,
tile multiples, dynamic shared-memory opt-in, and a CPU reference chosen for
that operation). This is a functional check on representative inputs, not a
fuzz test of every shape; examples that explicitly require a fixed block shape
are launched with it.
