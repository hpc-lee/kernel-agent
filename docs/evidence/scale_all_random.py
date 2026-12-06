"""Scale every random tensor created by a hardened driver, not just input().

The first hardening pass scaled only tensors returned by input(). 39 drivers
create weights/biases with torch::randn outside input(), so those stayed at the
original scale.  This second pass routes every torch::randn / torch::rand call
through a scaling macro.

Run after harden_drivers.py; it is idempotent and skips already-patched files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

MACROS = '''
#define kb_randn(...) ([&]() { \\
    auto _kb_t = torch::randn(__VA_ARGS__); \\
    if (g_kb_scale != 1.0f) { _kb_t.mul_(g_kb_scale); } \\
    return _kb_t; }())
#define kb_rand(...) ([&]() { \\
    auto _kb_t = torch::rand(__VA_ARGS__); \\
    if (g_kb_scale != 1.0f) { _kb_t.mul_(g_kb_scale); } \\
    return _kb_t; }())
'''

INPUT_SCALE = '''    if (g_kb_scale != 1.0f) {
        t.mul_(g_kb_scale);
    }
'''


def patch_driver(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if "kb_randn" in text:
        return False
    if "static float g_kb_scale = 1.0f;" not in text:
        raise ValueError("missing g_kb_scale")
    if INPUT_SCALE not in text:
        raise ValueError("missing input() scale block")

    text = text.replace(INPUT_SCALE, "", 1)
    text = text.replace("torch::randn(", "kb_randn(")
    text = text.replace("torch::rand(", "kb_rand(")
    text = text.replace(
        "static float g_kb_scale = 1.0f;",
        "static float g_kb_scale = 1.0f;\n" + MACROS,
        1,
    )
    path.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/lihl/code/kernel-cuda-init/level1-oneshape"),
    )
    args = parser.parse_args()
    changed = 0
    skipped = 0
    failed = []
    for directory in sorted(args.root.iterdir()):
        path = directory / "driver.cpp"
        if not path.exists():
            continue
        try:
            if patch_driver(path):
                changed += 1
            else:
                skipped += 1
        except ValueError as exc:
            failed.append((directory.name, str(exc)))
    print(f"drivers scaled: {changed}; already patched: {skipped}")
    for name, why in failed:
        print(f"  NOT SCALED {name}: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
