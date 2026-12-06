"""Harden level1-oneshape drivers against output-coverage and sampling cheats.

This edits the operator task repository in place and is kept here so the
driver changes are reviewable. It expects drivers already patched by
harden_drivers.py (scale-aware kb_close and scaled cases).

For every driver:
  * poison the verify() output with NaN (float) or INT64_MIN (integer) before
    launch, so an unwritten element cannot pass as an initialized zero;
  * 051/052 additionally reject any surviving INT64_MIN sentinel.

For reduction-like operators (norm / loss / pooling / scan / reduction):
  * run three extra verify cases on structured inputs: a periodic spike every
    16 elements plus one extreme spike at a pseudorandom position. A fixed
    stride subsample either over- or under-estimates the spikes, and a random
    subsample misses the extreme spike in most trials.

The existing scale-aware kb_close already gives a relative + absolute floor
tied to max|ref|; no separate floor is added.
"""
from __future__ import annotations

import argparse
from pathlib import Path

POISON_HELPER = '''
void kb_poison(torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat16 || t.scalar_type() == torch::kFloat32 ||
        t.scalar_type() == torch::kFloat64) {
        t.fill_(std::numeric_limits<double>::quiet_NaN());
    } else {
        t.fill_(std::numeric_limits<int64_t>::min());
    }
}
'''

SPIKE_HELPER = '''
static int g_kb_spike_trial = 0;
static int64_t g_kb_spike_seq = 0;

void kb_apply_spike(torch::Tensor& t, int trial, int64_t seq) {
    if (t.scalar_type() != torch::kFloat32) {
        return;
    }
    auto flat = t.flatten();
    const int64_t n = flat.numel();
    if (n == 0) {
        return;
    }
    const int64_t phase = (trial * 5) % 16;
    auto idx = torch::arange(
        phase, n, 16, flat.options().dtype(torch::kInt64));
    if (idx.numel() > 0) {
        flat.index_fill_(0, idx, __SPIKE__);
    }
    const uint64_t h =
        static_cast<uint64_t>(trial) * 1315423911u +
        static_cast<uint64_t>(seq + 1) * 2654435761u;
    auto one = torch::tensor(
        {static_cast<int64_t>(h % static_cast<uint64_t>(n))},
        flat.options().dtype(torch::kInt64));
    flat.index_fill_(0, one, __BIG__);
}
'''

SPIKE_CALL = '''    if (g_kb_spike_trial > 0) {
        kb_apply_spike(t, g_kb_spike_trial, g_kb_spike_seq++);
    }
    return t;
'''

SPIKE_MAIN = '''    const int spike_total = 3;
    for (int kb_trial = 1; kb_trial <= spike_total; ++kb_trial) {
        g_kb_spike_trial = kb_trial;
        const bool kb_ok = verify(0.0f);
        std::printf("KB_SPIKE trial=%d result=%s\\n", kb_trial,
                    kb_ok ? "PASS" : "FAIL");
        passed += kb_ok ? 1 : 0;
    }
    g_kb_spike_trial = 0;

    const int total = standard_total + scaled_total + spike_total;
'''

OLD_TOTAL = "    const int total = standard_total + scaled_total;\n"

SPIKE_OPS = {
    "033_BatchNorm",
    "034_InstanceNorm",
    "035_GroupNorm",
    "036_RMSNorm",
    "037_FrobeniusNorm",
    "038_L1Norm",
    "039_L2Norm",
    "040_LayerNorm",
    "041_Max_Pooling_1D",
    "042_Max_Pooling_2D",
    "043_Max_Pooling_3D",
    "044_Average_Pooling_1D",
    "045_Average_Pooling_2D",
    "046_Average_Pooling_3D",
    "047_Sum_reduction_over_a_dimension",
    "048_Mean_reduction_over_a_dimension",
    "049_Max_reduction_over_a_dimension",
    "053_Min_reduction_over_a_dimension",
    "089_cumsum",
    "091_cumsum_reverse",
    "092_cumsum_exclusive",
    "093_masked_cumsum",
    "094_MSELoss",
    "096_HuberLoss",
    "100_HingeLoss",
}


def patch_driver(path: Path) -> list[str]:
    name = path.parent.name
    text = path.read_text(encoding="utf-8")
    notes: list[str] = []

    if "kb_poison(" in text:
        raise ValueError("already patched")
    if "#include <cstdio>\n" not in text:
        raise ValueError("no <cstdio> include")
    text = text.replace(
        "#include <cstdio>\n", "#include <cstdio>\n#include <limits>\n", 1
    )

    if "namespace {\n" not in text:
        raise ValueError("no anonymous namespace")
    text = text.replace("namespace {\n", "namespace {\n" + POISON_HELPER, 1)

    if "bool verify(float offset)" not in text:
        raise ValueError("no verify(float)")
    if "double bench()" not in text:
        raise ValueError("no bench()")

    old_out = "    auto out = torch::zeros_like(ref);"
    # 001/002 allocate the bench output with torch::zeros instead, so their
    # verify() is the only zeros_like occurrence.
    if text.count(old_out) not in (1, 2):
        raise ValueError(f"unexpected output allocation count {text.count(old_out)}")
    text = text.replace(
        old_out, "    auto out = torch::empty_like(ref);\n    kb_poison(out);", 1
    )
    notes.append("poison")

    if "out.equal(ref)" in text:
        sentinel = (
            "    if ((out == std::numeric_limits<int64_t>::min())"
            ".any().item<bool>()) {\n"
            '        std::printf("FAIL sentinel left in output\\n");\n'
            "        return false;\n"
            "    }\n"
            "    if (out.equal(ref)) {"
        )
        text = text.replace("    if (out.equal(ref)) {", sentinel, 1)
        notes.append("sentinel")

    if name in SPIKE_OPS:
        spike = "100.0f" if name != "053_Min_reduction_over_a_dimension" else "-100.0f"
        big = "1e6f" if name != "053_Min_reduction_over_a_dimension" else "-1e6f"
        text = text.replace(
            "namespace {\n",
            "namespace {\n" + SPIKE_HELPER.replace("__SPIKE__", spike).replace(
                "__BIG__", big
            ),
            1,
        )
        if text.count("return t;") != 1:
            raise ValueError("input() does not have exactly one 'return t;'")
        text = text.replace("return t;", SPIKE_CALL.strip(), 1)
        if OLD_TOTAL not in text:
            raise ValueError("standard total block not found")
        text = text.replace(OLD_TOTAL, SPIKE_MAIN, 1)
        notes.append("spike")

    path.write_text(text, encoding="utf-8")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/lihl/code/kernel-cuda-init/level1-oneshape"),
    )
    args = parser.parse_args()

    patched = 0
    failed = []
    spike = 0
    for directory in sorted(args.root.iterdir()):
        path = directory / "driver.cpp"
        if not path.exists():
            continue
        try:
            notes = patch_driver(path)
            patched += 1
            if "spike" in notes:
                spike += 1
        except ValueError as exc:
            failed.append((directory.name, str(exc)))

    print(f"drivers patched: {patched}/100; spike cases: {spike}")
    for name, why in failed:
        print(f"  NOT PATCHED {name}: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
