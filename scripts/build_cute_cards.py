#!/usr/bin/env python3
"""Build the per-architecture CuTe API card index from CUTLASS headers.

The allowlist below is deliberately small: it names only the declarations the
generation prompt may cite, so the card stays inside the prompt budget.  Each
entry records the declaration name, its signature (through the closing
parenthesis), and the header that declares it; atom entries also carry the
architecture that can use them.  Missing names are printed and skipped: a
CUTLASS release may not ship every atom.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "knowledge_base" / "cute" / "api_cards.json"
DEFAULT_INCLUDE = "/usr/include"

# (name, family, arch): family drives the runtime technique lookup, arch the
# SM filter.  Core/algorithm/partition members are generic ISA-wise.
ALLOWLIST = [
    # Structure and layout algebra.
    ("make_tensor", "core", "generic"),
    ("make_layout", "core", "generic"),
    ("make_shape", "core", "generic"),
    ("make_stride", "core", "generic"),
    ("make_gmem_ptr", "core", "generic"),
    ("make_smem_ptr", "core", "generic"),
    ("make_rmem_ptr", "core", "generic"),
    ("make_tiled_mma", "core", "generic"),
    ("make_tiled_copy", "core", "generic"),
    ("make_fragment_like", "core", "generic"),
    ("make_identity_tensor", "core", "generic"),
    ("make_coord", "core", "generic"),
    ("local_tile", "core", "generic"),
    ("local_partition", "core", "generic"),
    ("tile_to_shape", "core", "generic"),
    ("zipped_divide", "core", "generic"),
    ("composition", "core", "generic"),
    ("complement", "core", "generic"),
    ("logical_divide", "core", "generic"),
    ("swizzle", "core", "generic"),
    ("size", "core", "generic"),
    ("shape", "core", "generic"),
    ("stride", "core", "generic"),
    ("layout", "core", "generic"),
    ("get_slice", "core", "generic"),
    ("get_thread_slice", "core", "generic"),
    ("set_smem_size", "core", "generic"),
    # Tensor algorithms.
    ("gemm", "algorithm", "generic"),
    ("copy", "algorithm", "generic"),
    ("clear", "algorithm", "generic"),
    ("fill", "algorithm", "generic"),
    ("axpby", "algorithm", "generic"),
    ("prefetch", "algorithm", "generic"),
    # TiledMMA/TiledCopy partitioning.
    ("partition_A", "partition", "generic"),
    ("partition_B", "partition", "generic"),
    ("partition_C", "partition", "generic"),
    ("partition_fragment_A", "partition", "generic"),
    ("partition_fragment_B", "partition", "generic"),
    ("partition_fragment_C", "partition", "generic"),
    ("make_fragment_A", "partition", "generic"),
    ("make_fragment_B", "partition", "generic"),
    ("make_fragment_C", "partition", "generic"),
    # Atoms, tagged with the target architecture.
    ("SM80_16x8x8_F32TF32TF32F32_TN", "mma_atom", "sm80"),
    ("SM80_16x8x4_F32TF32TF32F32_TN", "mma_atom", "sm80"),
    ("SM80_CP_ASYNC_CACHEALWAYS", "copy_atom", "sm80"),
    ("SM80_CP_ASYNC_CACHEGLOBAL", "copy_atom", "sm80"),
    ("SM90_64x128x8_F32TF32TF32_SS_TN", "mma_atom", "sm90"),
    ("SM90_TMA_LOAD", "copy_atom", "sm90"),
    ("SM90_TMA_STORE", "copy_atom", "sm90"),
    ("SM100_MMA_TF32_SS", "mma_atom", "sm100"),
    ("SM100_TMA_LOAD", "copy_atom", "sm100"),
    ("SM120_16x8x32_TN", "mma_atom", "sm120"),
]


def _header_files(include: Path, family: str) -> list[Path]:
    """Declaration roots for one family, cheapest first."""
    if family in ("mma_atom", "copy_atom"):
        roots = [include / "cute" / "arch"]
    elif family == "algorithm":
        roots = [include / "cute" / "algorithm"]
    elif family == "partition":
        roots = [include / "cute" / "atom"]
    else:
        # get_slice/get_thread_slice live with the atoms; the rest are in
        # the top-level cute headers.
        roots = [include / "cute", include / "cute" / "atom"]
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(sorted(root.glob("*.hpp")))
    return files


def _read_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []


def _capture_signature(
    lines: list[str], index: int, start: int
) -> str | None:
    """Take the name through its balanced closing parenthesis, one line.

    Returns None when the match is an expression rather than a declaration
    (``swizzle(x) + y``), so a call site cannot masquerade as a signature.
    """
    buf = lines[index].split("//", 1)[0][start:]
    depth = buf.count("(") - buf.count(")")
    nxt = index + 1
    while depth > 0 and nxt < len(lines) and nxt <= index + 12:
        piece = lines[nxt].split("//", 1)[0].strip()
        buf += " " + piece
        depth += piece.count("(") - piece.count(")")
        nxt += 1
    if depth != 0:
        return None
    depth = 0
    for pos, char in enumerate(buf):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                remainder = buf[pos + 1 :].strip()
                if remainder and not re.match(
                    r"(?:const\b|noexcept\b|->|;|\{|=)", remainder
                ):
                    return None
                return " ".join(buf[: pos + 1].split())
    return None


def _find_function(name: str, files: list[Path]):
    # File-scope declarations start the line; member declarations are
    # indented.  Matching either avoids picking up indented call sites such
    # as ``return TiledMMA::partition_A(...)`` or ``tiled.get_slice(...)``.
    patterns = [
        re.compile(rf"^{re.escape(name)}\s*\("),
        re.compile(rf"^\s*{re.escape(name)}\s*\("),
    ]
    # An algorithm named after its own header reads better from that header:
    # gemm from gemm.hpp, not the cooperative_gemm helper.
    files = sorted(files, key=lambda path: (path.stem != name, str(path)))
    for pattern in patterns:
        for path in files:
            lines = _read_lines(path)
            for index, line in enumerate(lines):
                code = line.split("//", 1)[0]
                if not code.strip() or code.lstrip().startswith("*"):
                    continue
                match = pattern.search(code)
                if match:
                    signature = _capture_signature(
                        lines, index, match.start()
                    )
                    if signature:
                        return signature, path
    return None, None


def _find_type(name: str, files: list[Path]):
    pattern = re.compile(
        rf"^\s*(?:struct|class|using|typedef)\s+{re.escape(name)}\b"
    )
    for path in files:
        lines = _read_lines(path)
        for index, line in enumerate(lines):
            if not pattern.search(line):
                continue
            signature = line.strip()
            for stop in ("{", ";"):
                if stop in signature:
                    signature = signature.split(stop, 1)[0]
            signature = " ".join(signature.split())
            if signature:
                return signature, path
    return None, None


def _version(include: Path) -> str:
    text = ""
    try:
        text = (include / "cutlass" / "version.h").read_text(
            encoding="utf-8", errors="ignore"
        )
    except OSError:
        return "unknown"
    parts = []
    for key in ("MAJOR", "MINOR", "PATCH"):
        match = re.search(rf"#define CUTLASS_{key} (\d+)", text)
        if not match:
            return "unknown"
        parts.append(match.group(1))
    return ".".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include",
        default=DEFAULT_INCLUDE,
        help=f"CUTLASS include directory (default: {DEFAULT_INCLUDE})",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"output JSON (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="override the CUTLASS version (default: read cutlass/version.h)",
    )
    args = parser.parse_args()

    include = Path(args.include)
    if not (include / "cute").is_dir():
        parser.error(
            f"{include} has no cute/ directory; pass the CUTLASS include "
            "path, e.g. --include /path/to/cutlass/include"
        )

    entries = []
    for name, family, arch in ALLOWLIST:
        files = _header_files(include, family)
        if family in ("mma_atom", "copy_atom"):
            signature, source = _find_type(name, files)
        else:
            signature, source = _find_function(name, files)
        if signature is None:
            print(f"missing: {name}")
            continue
        entries.append(
            {
                "name": name,
                "signature": signature,
                "header": str(source.relative_to(include)),
                "arch": arch,
                "family": family,
            }
        )

    payload = {
        "version": args.version or _version(include),
        "generated_from": str(include.resolve()),
        "entries": entries,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(entries)} entries to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
