"""SASS mechanism witness detection (tri-state: loaded True/False/None)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

__all__ = [
    "DEFAULT_MAP",
    "FEATURES",
    "MechanismReport",
    "detect",
    "detect_from_sass",
    "dump_sass",
    "expected_features",
    "load_map",
    "source_features",
    "confirm_features",
    "presence",
    "evaluate_witness",
    "opcode_counts_of",
    "total_and_feature_counts",
    "witness_feature_names",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAP = REPO_ROOT / "knowledge_base" / "mechanism_map.json"

# Feature -> (SASS regex, source regex or None, exclude-line regex or None)
_FEATURE_SPECS = {
    "cp_async": (
        r"\bLDGSTS(?:\.\w+)*\b",
        r"cp\.async|__pipeline_memcpy_async|memcpy_async|__pipeline_commit|__pipeline_wait",
        None,
    ),
    "mma": (
        r"\b(?:HMMA|OMMA|QMMA|WGMMA|UTCMMA|IMMA)\b",
        r"mma\.sync|wgmma|wmma::|tcgen05|nvcuda::wmma",
        None,
    ),
    "vec4": (
        r"\b(?:LDG|STG)\.E(?:\.\w+)*\.128\b",
        r"float4|int4|uint4|double2|make_float4",
        None,
    ),
    "shared_memory": (
        r"\b(?:LDS|STS)(?:\.\w+)*\b",
        r"__shared__|extern\s+__shared__|shared_memory",
        None,
    ),
    "setmaxnreg": (
        r"\bSETMAXNREG\b",
        r"setmaxnreg",
        None,
    ),
    "barrier": (
        r"\b(?:BAR\.SYNC|BAR\.ARV|BAR\.RED)\b",
        r"__syncthreads|__syncwarp|bar\.sync|barrier\.sync",
        None,
    ),
    "mbarrier": (
        r"\b(?:MBARRIER|MBAR)\b",
        r"mbarrier|cuda::barrier|__mbarrier",
        None,
    ),
    "cluster_barrier": (
        r"\b(?:BARRIER\.CLUSTER|CLUSTER\.SYNC|SYNCS\.ARRIVES)\b",
        r"cluster\.sync|cluster_group|__cluster",
        None,
    ),
    "l2_persist": (
        r"\.L2::\w+|L2::cache_hint|LDG\.E[^\n]*\.EF\b",
        r"accessPolicyWindow|L2::|cudaAccessPropertyPersisting|persisting",
        None,
    ),
    "warp_shuffle": (
        r"\b(?:SHFL|SHFL\.SYNC)\b",
        r"__shfl|shfl\.sync|__shfl_sync",
        None,
    ),
    "warp_match": (
        r"\bMATCH\.ANY\b",
        r"__match_any|match\.any",
        None,
    ),
    "warp_vote": (
        r"\bVOTE(?:\.\w+)*\b",
        r"__ballot|__any_sync|__all_sync|__vote",
        None,
    ),
    "bit_count": (
        r"\b(?:POPC|FLO|BREV|BFE|BMSK)\b",
        r"__popc|__clz|__ffs|__brev",
        None,
    ),
    "warp_reduce": (
        r"\b(?:REDUX|SHFL\.SYNC\.DOWN)\b",
        r"__reduce_add_sync|redux\.sync|__shfl_down",
        None,
    ),
    "global_atomic": (
        r"\b(?:ATOM|RED)\.(?:E|G)\b|\bATOMG\b",
        r"atomicAdd|atomicCAS|atomicExch|atomicMax|atomicMin|atomicAnd|atomicOr|atomicXor|atom\.",
        None,
    ),
    "half2_math": (
        r"\b(?:HFMA2|HMUL2|HADD2|HSET2)\b",
        r"__half2|half2|__hadd2|__hmul2|__hfma2",
        r"-RZ\s*,\s*RZ\b|RZ\s*,\s*-RZ\b",
    ),
    "dp_int8": (
        r"\b(?:IDP|DP4A)\b",
        r"__dp4a|dp4a|vadd4|vsub4|__vadd|__vsub",
        None,
    ),
    "simd_video": (
        r"\b(?:VABSDIFF4?|PRMT|VSET)\b",
        r"__vavgs|__vabsdiff|prmt",
        None,
    ),
    "fast_mufu": (
        r"\bMUFU(?:\.\w+)*\b",
        r"__expf|__logf|__sinf|__cosf|__powf|__tanf|__frcp|__frsqrt",
        None,
    ),
    "fp16_pack": (
        r"\b(?:F2FP|FP2F|F2F)\b",
        r"__floats2half2|__halves2half2|__half2float",
        None,
    ),
    "membar": (
        r"\bMEMBAR(?:\.\w+)*\b",
        r"__threadfence|membar|fence\.acq_rel|fence\.sc",
        None,
    ),
    "texture": (
        r"\b(?:TEX|TLD|TLD4|SURG)\b",
        r"tex1D|tex2D|tex3D|texture<|cudaTextureObject",
        None,
    ),
    "select": (
        r"\b(?:FSEL|SEL)\b",
        r"\?[^;?]+:",
        None,
    ),
    "tma_tensor": (
        r"\b(?:UTMALDG|UTMASTG|UBLKCP)\b",
        r"cp\.async\.bulk\.tensor|cp_async_bulk_tensor|cuTensorMapEncodeTiled|CUtensorMap|cuda::memcpy_async[^\n]*bulk",
        None,
    ),
    "local_spill": (
        r"\b(?:LDL|STL)(?:\.\w+)*\b",
        None,
        None,
    ),
    "pdl": (
        r"\b(?:GRIDDEPCONTROL|DEPBAR\.LE)\b",
        r"cudaTriggerProgrammaticLaunchCompletion|cudaGridDependencySynchronize|griddepcontrol|programmatic",
        None,
    ),
}

FEATURES = tuple(_FEATURE_SPECS)
_SASS_RE = {
    name: re.compile(spec[0], re.I) for name, spec in _FEATURE_SPECS.items()
}
_SOURCE_RE = {
    name: (re.compile(spec[1], re.I) if spec[1] else None)
    for name, spec in _FEATURE_SPECS.items()
}
_EXCLUDE_RE = {
    name: (re.compile(spec[2], re.I) if spec[2] else None)
    for name, spec in _FEATURE_SPECS.items()
}
_INSTR_RE = re.compile(
    r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)"
)


@dataclass(frozen=True)
class MechanismReport:
    sass_ok: bool
    features: dict
    witness: object = None
    loaded: Optional[bool] = None
    counts: dict = field(default_factory=dict)
    total: int = 0

    def to_dict(self) -> dict:
        return {
            "sass_ok": self.sass_ok,
            "features": dict(self.features),
            "witness": self.witness,
            "loaded": self.loaded,
            "delivered": self.loaded,
            "counts": dict(self.counts),
            "total": self.total,
        }


def _strip_comments(code: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", code or "", flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _valid_witness(witness) -> bool:
    if witness is None:
        return True
    if isinstance(witness, list):
        return all(isinstance(item, str) for item in witness)
    if not isinstance(witness, dict):
        return False
    allowed = {"all", "any", "count", "version"}
    if set(witness) - allowed:
        return False
    for key in ("all", "any"):
        items = witness.get(key, []) or []
        if not isinstance(items, list):
            return False
        for item in items:
            if isinstance(item, str) and item in _FEATURE_SPECS:
                continue
            if (
                isinstance(item, dict)
                and item.get("feature") in _FEATURE_SPECS
            ):
                continue
            return False
    count = witness.get("count", []) or []
    if not isinstance(count, list):
        return False
    for spec in count:
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("opcode"), str)
            or spec.get("direction") not in ("up", "down")
            or not isinstance(spec.get("ratio"), (int, float))
        ):
            return False
    return True


def load_map(path: Path | str = DEFAULT_MAP) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"mechanism map is not an object: {path}")
    declared = payload.get("features", list(FEATURES))
    unknown = [name for name in declared if name not in _FEATURE_SPECS]
    if unknown:
        raise ValueError(f"mechanism map declares unknown features: {unknown}")
    techniques = payload.get("techniques", {})
    if not isinstance(techniques, dict):
        raise ValueError(f"mechanism map techniques is not an object: {path}")
    for name, witness in techniques.items():
        if not isinstance(name, str) or not _valid_witness(witness):
            raise ValueError(f"invalid mechanism witness for {name!r}")
    return payload


def expected_features(
    technique: str, path: Path | str = DEFAULT_MAP
) -> object:
    """Witness specification for one technique, or None when unmapped."""
    if not technique:
        return None
    mapped = load_map(path).get("techniques", {})
    return mapped.get(technique)


def witness_feature_names(witness) -> list:
    names = []
    if isinstance(witness, list):
        items = witness
    elif isinstance(witness, dict):
        items = list(witness.get("all", []) or []) + list(
            witness.get("any", []) or []
        )
    else:
        return names
    for item in items:
        name = item.get("feature") if isinstance(item, dict) else item
        if name and name not in names:
            names.append(name)
    return names


def opcode_counts_of(sass_text: str) -> tuple[dict, int]:
    """Count base and full opcodes from a SASS dump."""
    counts: dict = {}
    total = 0
    for match in _INSTR_RE.finditer(sass_text or ""):
        token = match.group(1).upper()
        base = token.split(".")[0]
        counts[token] = counts.get(token, 0) + 1
        counts[base] = counts.get(base, 0) + 1
        total += 1
    return counts, total


def _feature_occurrences(sass_text: str) -> dict:
    counts = {}
    lines = (sass_text or "").splitlines()
    for name in FEATURES:
        regex = _SASS_RE[name]
        exclude = _EXCLUDE_RE[name]
        count = 0
        for line in lines:
            if exclude is not None and exclude.search(line):
                continue
            count += len(regex.findall(line))
        counts[name] = count
    return counts


def total_and_feature_counts(sass_text: str) -> tuple[int, dict]:
    _, total = opcode_counts_of(sass_text)
    return total, _feature_occurrences(sass_text)


def _witness_item_ok(item, features: dict) -> bool:
    name = item.get("feature") if isinstance(item, dict) else item
    return bool(features.get(name))


def _count_ok(
    spec: dict,
    opcode_counts: Optional[dict],
    total: int,
    baseline_counts: Optional[dict] = None,
    baseline_total: int = 0,
) -> bool:
    if opcode_counts is None or total <= 0:
        return False
    opcode = str(spec.get("opcode", "")).upper()
    count = opcode_counts.get(opcode)
    if count is None:
        count = opcode_counts.get(opcode.split(".")[0], 0)
    share = count / total
    ratio = float(spec.get("ratio", 0.0))
    direction = spec.get("direction")
    if baseline_counts is not None and baseline_total > 0:
        base = baseline_counts.get(opcode)
        if base is None:
            base = baseline_counts.get(opcode.split(".")[0], 0)
        base_share = base / baseline_total
        if direction == "up":
            if base_share <= 0:
                return share > 0
            return share >= base_share * (1.0 + ratio)
        target = base_share * max(0.0, 1.0 - ratio)
        return share <= target
    if direction == "up":
        return share >= ratio
    return share <= ratio


def evaluate_witness(
    witness, features: dict, opcode_counts: Optional[dict] = None,
    total: int = 0, baseline_counts: Optional[dict] = None,
    baseline_total: int = 0,
) -> Optional[bool]:
    """Evaluate a v2 list or v3 ``all``/``any``/``count`` witness.

    Count specs compare the opcode's share of instructions against the
    baseline version when baseline counts are supplied (``ratio`` is a
    relative change), otherwise against the absolute ``ratio`` threshold.
    """
    if witness is None:
        return None
    if isinstance(witness, list):
        if not witness:
            return None
        return any(_witness_item_ok(item, features) for item in witness)
    if not isinstance(witness, dict):
        return None
    all_items = witness.get("all", []) or []
    any_items = witness.get("any", []) or []
    count_specs = witness.get("count", []) or []
    if not all_items and not any_items and not count_specs:
        return None
    if all_items and not all(_witness_item_ok(item, features) for item in all_items):
        return False
    if any_items and not any(_witness_item_ok(item, features) for item in any_items):
        return False
    if count_specs:
        for spec in count_specs:
            if not _count_ok(
                spec,
                opcode_counts,
                total,
                baseline_counts,
                baseline_total,
            ):
                return False
    return True


def presence(features: dict, witness, baseline_counts=None, baseline_total=0) -> Optional[bool]:
    return evaluate_witness(
        witness,
        features,
        baseline_counts=baseline_counts,
        baseline_total=baseline_total,
    )


def confirm_features(features: dict, source_code: str) -> dict:
    """Cross-check SASS features against source patterns when available."""
    if not source_code:
        return dict(features)
    source = source_features(source_code)
    confirmed = dict(features)
    for name, found in features.items():
        if found and _SOURCE_RE.get(name) is not None and not source.get(name):
            confirmed[name] = False
    return confirmed


def source_features(code: str) -> dict:
    text = _strip_comments(code)
    return {
        name: bool(regex.search(text)) if regex is not None else False
        for name, regex in _SOURCE_RE.items()
    }


def dump_sass(binary_path: Path | str, timeout: float = 60.0) -> Optional[str]:
    tool = shutil.which("cuobjdump")
    if tool is None:
        return None
    try:
        result = subprocess.run(
            [tool, "--dump-sass", str(binary_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def detect_from_sass(
    sass_text: str,
    witness=None,
    *,
    source_code: str = "",
    baseline_counts: Optional[dict] = None,
    baseline_total: int = 0,
) -> MechanismReport:
    occurrences = _feature_occurrences(sass_text)
    features = {
        name: bool(occurrences[name]) for name in FEATURES
    }
    if source_code:
        features = confirm_features(features, source_code)
    counts, total = opcode_counts_of(sass_text)
    loaded = evaluate_witness(
        witness,
        features,
        counts,
        total,
        baseline_counts=baseline_counts,
        baseline_total=baseline_total,
    )
    return MechanismReport(True, features, witness, loaded, counts, total)


def detect(
    binary_path: Path | str,
    witness=None,
    *,
    source_code: str = "",
    dump: Optional[Callable[[Path], Optional[str]]] = None,
    baseline_counts: Optional[dict] = None,
    baseline_total: int = 0,
) -> MechanismReport:
    text = (dump or dump_sass)(Path(binary_path))
    if not text:
        return MechanismReport(
            False, {name: False for name in FEATURES}, witness, None, {}, 0
        )
    return detect_from_sass(
        text,
        witness,
        source_code=source_code,
        baseline_counts=baseline_counts,
        baseline_total=baseline_total,
    )
