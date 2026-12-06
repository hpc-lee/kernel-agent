"""Prototype only: build a COPY of a driver with two extra scaled-input cases.

Nothing under kernel-cuda-init is modified. The two standard cases and their
allclose check are left exactly as they are; the copy adds

    KB_SCALED scale=<s> result=PASS|FAIL|REF_NONFINITE

for inputs multiplied by a large and a small factor, judged by
isfinite(out) and allclose on outputs normalised by max|ref|.
"""
import re

HELPER = r'''
// ---- prototype: scaled-input cases (not part of the benchmark) ----
static float g_kb_scale = 1.0f;
static int g_kb_ref_bad = 0;
static bool kb_close(const torch::Tensor& out, const torch::Tensor& ref, float tol) {
    if (g_kb_scale == 1.0f) return torch::allclose(out, ref, tol, tol);
    if (!torch::isfinite(ref).all().item<bool>()) { g_kb_ref_bad = 1; return true; }
    if (!torch::isfinite(out).all().item<bool>()) return false;
    const double s = ref.abs().max().item<double>();
    if (s == 0.0) { g_kb_ref_bad = 2; return true; }
    return torch::allclose(out / s, ref / s, tol, tol);
}
'''

SCALED_LOOP = r'''
    for (float kb_s : {%(large)sf, %(small)sf}) {
        g_kb_scale = kb_s; g_kb_ref_bad = 0;
        const bool kb_ok = verify(0.0f);
        std::printf("KB_SCALED scale=%%g result=%%s\n", kb_s,
                    g_kb_ref_bad == 1 ? "REF_NONFINITE"
                    : g_kb_ref_bad == 2 ? "REF_ALL_ZERO" : (kb_ok ? "PASS" : "FAIL"));
    }
    g_kb_scale = 1.0f;
'''


def patch(text: str, large: str = "1e5", small: str = "1e-9"):
    """Return (patched_text, notes). Raises ValueError when a step cannot apply."""
    notes = []
    # 1) helper goes right before the launch declaration (after the includes)
    decl = re.search(r"^void\s+launch_gpu_implementation\s*\(", text, re.M)
    if not decl:
        raise ValueError("no launch declaration")
    text = text[:decl.start()] + HELPER.lstrip("\n") + "\n" + text[decl.start():]

    # 2) scale every tensor produced by input()
    m = re.search(r"torch::Tensor\s+input\s*\([^)]*\)\s*\{", text)
    if not m:
        raise ValueError("no input() helper")
    end = text.find("\n}", m.end())
    body = text[m.end():end]
    if body.count("return t;") != 1:
        raise ValueError("input() has no single 'return t;'")
    body = body.replace(
        "return t;",
        "if (g_kb_scale != 1.0f) { t.mul_(g_kb_scale); }\n    return t;")
    text = text[:m.end()] + body + text[end:]

    # 3) the check
    n = text.count("torch::allclose(out, ref, kTol, kTol)")
    if n:
        text = text.replace("torch::allclose(out, ref, kTol, kTol)", "kb_close(out, ref, kTol)")
        notes.append(f"allclose x{n}")
    elif "out.equal(ref)" in text:
        notes.append("exact equal() check kept")
    else:
        raise ValueError("unknown check")

    # 4) run the scaled cases after the standard loop
    loop = re.search(r"for\s*\(\s*float\s+offset\s*:\s*kOffsets\s*\)\s*\{\s*passed\s*\+=\s*verify\(offset\);\s*\}", text)
    if not loop:
        raise ValueError("standard verify loop not found")
    text = text[:loop.end()] + SCALED_LOOP % {"large": large, "small": small} + text[loop.end():]
    return text, notes


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from collections import Counter
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/data/lihl/code/kernel-cuda-init/level1-oneshape")
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    ok = 0; problems = []; kinds = Counter(); outside = 0
    for d in sorted(root.iterdir()):
        f = d / "driver.cpp"
        if not f.exists():
            continue
        src = f.read_text()
        try:
            patched, notes = patch(src)
        except ValueError as e:
            problems.append((d.name, str(e))); continue
        (out / d.name).mkdir(exist_ok=True)
        (out / d.name / "driver.cpp").write_text(patched)
        ok += 1; kinds[tuple(notes)] += 1
        v = src[src.find("bool verify("):src.find("double bench(")]
        if re.search(r"torch::(randn|rand|randint)\(", v):
            outside += 1
    print(f"patched copies written: {ok}/100 -> {out}")
    print("check kinds:", dict(kinds))
    print("drivers that also build random tensors outside input() (left unscaled):", outside)
    for name, why in problems:
        print("  NOT PATCHED", name, "-", why)
