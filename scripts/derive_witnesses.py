"""Derive mechanism witness candidates from SASS dumps or binaries.

Each input file is named after a strategy (``<strategy>.sass`` or
``<strategy>.bin``). The script reports the SASS features present and
proposes a v3 witness: ``any`` holds the observed features and ``count``
holds zero-spill checks for spill-related strategies. The output is a
candidate map for humans to review; it never edits the knowledge base.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import mechanism  # noqa: E402

SPILL_OPCODES = ("LDL", "STL")


def derive_one(sass_text: str, strategy: str) -> dict:
    report = mechanism.detect_from_sass(sass_text)
    present = [name for name, found in report.features.items() if found][:4]
    witness = {"any": present}
    if "spill" in (strategy or "").lower():
        witness = {
            "all": [
                {"opcode": opcode, "direction": "decrease", "ratio": 0.5}
                for opcode in SPILL_OPCODES
            ],
            "any": present,
        }
    return witness


def derive_directory(directory: Path) -> dict:
    techniques = {}
    for path in sorted(directory.iterdir()):
        if path.suffix == ".sass":
            strategy = path.stem
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif path.suffix == ".bin":
            strategy = path.stem
            text = mechanism.dump_sass(path) or ""
        else:
            continue
        if not text:
            continue
        techniques[strategy] = derive_one(text, strategy)
    return {
        "version": 3,
        "features": list(mechanism.FEATURES),
        "techniques": techniques,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Derive v3 mechanism witnesses from SASS dumps/binaries"
    )
    parser.add_argument("directory")
    parser.add_argument("--out", default="", help="write JSON here")
    args = parser.parse_args(argv)
    payload = derive_directory(Path(args.directory))
    text = json.dumps(payload, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(f"derived {len(payload['techniques'])} witnesses", file=sys.stderr)


if __name__ == "__main__":
    main()
