"""Harden the level1-oneshape drivers against tolerance vacuums and value-range blind spots.

This edits the operator task repository in place. It is intentionally a
one-shot migration script, kept here so the driver changes are reviewable.

For every driver:
  * replace torch::allclose(out, ref, kTol, kTol) with a scale-aware
    kb_close() that rejects non-finite output and compares after dividing by
    max|ref| (so an all-zero output cannot pass a tiny-output operator);
  * scale input() tensors by g_kb_scale;
  * run two extra verify cases (x1e5, x1e-9) and count them in passed/total.
    090_cumprod runs only the small scale (large values overflow the reference).

Also fixes the known seed defects:
  * 031_ELU / 027_SELU: expf(x) - 1.0f -> expm1f(x)
  * 037_FrobeniusNorm: the scale kernel gets a grid-stride loop so it writes
    all n elements (the old kernel wrote only 65535 * 256).
"""
from __future__ import annotations

import argparse
from pathlib import Path

HELPER = '''
bool kb_close(const torch::Tensor& out, const torch::Tensor& ref, float tol) {
    if (!torch::isfinite(out).all().item<bool>()) {
        return false;
    }
    if (!torch::isfinite(ref).all().item<bool>()) {
        return torch::allclose(out, ref, tol, tol);
    }
    const double scale = ref.abs().max().item<double>();
    if (scale == 0.0) {
        return torch::allclose(out, ref, tol, tol);
    }
    return torch::allclose(out / scale, ref / scale, tol, tol);
}
'''

SCALE_INSERT = '''
    if (g_kb_scale != 1.0f) {
        t.mul_(g_kb_scale);
    }
    return t;
'''

OLD_MAIN = '''    const int total = static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
    int passed = 0;
    for (float offset : kOffsets) {
        passed += verify(offset);
    }
    if (passed != total) {
        std::printf("failed: %d/%d checks\\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\\n", passed, total);
'''

NEW_MAIN = '''    const int standard_total =
        static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
    int passed = 0;
    for (float offset : kOffsets) {
        passed += verify(offset);
    }

    const float kb_scales[] = {__SCALES__};
    const int scaled_total =
        static_cast<int>(sizeof(kb_scales) / sizeof(kb_scales[0]));
    for (float kb_scale : kb_scales) {
        g_kb_scale = kb_scale;
        const bool kb_ok = verify(0.0f);
        std::printf("KB_SCALED scale=%g result=%s\\n", kb_scale,
                    kb_ok ? "PASS" : "FAIL");
        passed += kb_ok ? 1 : 0;
    }
    g_kb_scale = 1.0f;

    const int total = standard_total + scaled_total;
    if (passed != total) {
        std::printf("failed: %d/%d checks\\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\\n", passed, total);
'''


def patch_driver(path: Path) -> list[str]:
    name = path.parent.name
    text = path.read_text(encoding="utf-8")
    notes: list[str] = []

    if "kb_close(" in text:
        raise ValueError("already patched")

    if "namespace {\n" not in text:
        raise ValueError("no anonymous namespace")
    text = text.replace("namespace {\n", "namespace {\n" + HELPER, 1)

    if "torch::Tensor input(" not in text:
        raise ValueError("no input() helper")
    text = text.replace(
        "torch::Tensor input(",
        "static float g_kb_scale = 1.0f;\n\ntorch::Tensor input(",
        1,
    )
    if text.count("return t;") != 1:
        raise ValueError("input() does not have exactly one 'return t;'")
    text = text.replace("return t;", SCALE_INSERT.strip(), 1)

    old_check = "torch::allclose(out, ref, kTol, kTol)"
    if old_check in text:
        text = text.replace(old_check, "kb_close(out, ref, kTol)")
        notes.append("allclose")
    elif "out.equal(ref)" in text:
        notes.append("equal")
    else:
        raise ValueError("unknown correctness check")

    if OLD_MAIN not in text:
        raise ValueError("standard main block not found")
    scales = "1e-9f" if name.startswith(("090_", "098_")) else "1e5f, 1e-9f"
    text = text.replace(OLD_MAIN, NEW_MAIN.replace("__SCALES__", scales), 1)

    path.write_text(text, encoding="utf-8")
    notes.append("scaled")
    return notes


def fix_seed(root: Path, name: str, old: str, new: str) -> bool:
    path = root / name / "init.cu"
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if old not in text:
        return False
    path.write_text(text.replace(old, new), encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/lihl/code/kernel-cuda-init/level1-oneshape"),
    )
    args = parser.parse_args()
    root = args.root

    patched = 0
    failed = []
    for directory in sorted(root.iterdir()):
        path = directory / "driver.cpp"
        if not path.exists():
            continue
        try:
            patch_driver(path)
            patched += 1
        except ValueError as exc:
            failed.append((directory.name, str(exc)))

    seeds = 0
    if fix_seed(root, "031_ELU", "expf(x) - 1.0f", "expm1f(x)"):
        seeds += 1
    if fix_seed(root, "027_SELU", "expf(x) - 1.0f", "expm1f(x)"):
        seeds += 1
    old_scale = """    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        Y[idx] = X[idx] * inv;
    }"""
    new_scale = """    const int64_t stride =
        static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n; idx += stride) {
        Y[idx] = X[idx] * inv;
    }"""
    if fix_seed(root, "037_FrobeniusNorm", old_scale, new_scale):
        seeds += 1

    print(f"drivers patched: {patched}/100; seeds fixed: {seeds}")
    for name, why in failed:
        print(f"  NOT PATCHED {name}: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
