"""SASS mechanism detection for attempt attribution.
The result is deliberately tri-state: a mechanism is present, absent, or
unknown. Only techniques whose expected mechanism is unambiguous are mapped;
an unmapped technique yields no expectation and can never be classified as
``implementation_weak``.
Witnesses come in three shapes, all deterministic:
* ``present`` — an instruction family appears that the base did not carry
(the original seven features; still written as a bare name).
* ``count`` — an opcode's count changes materially against the base
(redundant-access elimination is *fewer* loads, not a new instruction).
* ``all`` — every listed witness must hold; a combination delivers its
recipe only when every member mechanism is visible (partial delivery is
implementation failure, not success).
"""
from __future__ import annotations
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional
__all__ = [
    "DEFAULT_MAP",
    "FEATURES",
    "MechanismReport",
    "confirm_features",
    "detect",
    "detect_from_sass",
    "dump_sass",
    "expected_features",
    "load_map",
    "opcode_counts_of",
    "source_features",
    "witness_specs",
    ]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAP = REPO_ROOT / "knowledge_base" / "mechanism_map.json"
# Stable SASS spellings for mechanisms that are cheap to verify and hard to
# fake. Each entry answers "was this machine-level construct emitted", not
# "did the source mention it", so a strategy that must change the generated
# code has a witness. A strategy whose effect has no such witness stays
# unmapped and its delivery is unknown, never guessed.
_PATTERNS = {
    # cp.async lowers to LDGSTS; TMA bulk copies use UBLKCP/UTMALDG.
    "cp_async": re.compile(r"\b(?:LDGSTS|UBLKCP|UTMALDG)\b", re.I),
    # tensor-core MMA, including the integer form and the sm_90a
    # warpgroup spellings (wgmma lowers to HGMMA/QGMMA-class ops).
    "mma": re.compile(
    r"\b(?:HMMA|OMMA|QMMA|WGMMA|UTCMMA|IMMA|HGMMA|QGMMA|OGMMA)\b", re.I
    ),
    # 128-bit vector load/store.
    "vec4": re.compile(r"\b(?:LDG|STG)\.E(?:\.\w+)*\.128\b", re.I),
    # Shared memory is addressed through the shared window; a kernel that
    # never touches it cannot be tiling through smem.
    "shared_memory": re.compile(r"\bLDS(?:\.\w+)*\b|\bSTS(?:\.\w+)*\b", re.I),
    # Warp-specialized kernels reallocate registers per role. sm_90a
    # spells it USETMAXREG.{TRY_ALLOC,DEALLOC}.CTAPOOL.
    "setmaxnreg": re.compile(r"\b[BU]?SETMAXNREG\b", re.I),
    # Barrier / mbarrier arrivals, the hand-off in a producer/consumer
    # pipeline. cuda::barrier / mbarrier arrive/wait lowers to the
    # SYNCS family on sm_90a.
    "barrier": re.compile(
    r"\b(?:BAR\.SYNC|BAR\.ARV|MBAR|ARRIVES|DEPBAR|SYNCS\.)"
    r"|\bSYNCS\b|\bCGAERRBAR\b|\bUCGABAR\b",
    re.I,
    ),
    # cuda::barrier / mbarrier arrive-wait — SYNCS.ARRIVE/PHASECHK only;
    # plain __syncthreads lowers to BAR.SYNC and never to SYNCS.
    "mbarrier": re.compile(r"\bSYNCS\.(?:ARRIVE|PHASECHK|EXCH)", re.I),
    # Thread-block clusters: cluster-scope barrier arrivals and the
    # remote-shared-memory handoff; never emitted without a cluster
    # launch.
    "cluster_barrier": re.compile(r"\b(?:CGAERRBAR|UCGABAR)", re.I),
    # L2 residency control and persistent-grid launch hints. __ldg
    # lowers to LDG.E.CONSTANT (no .LTC128B suffix on CUDA 12.9);
    # prefetch.global.L2 lowers to CCTL.E.PF2.
    "l2_persist": re.compile(
    r"\bLDG\.E\.(?:CONSTANT|STRONG\.GPU)(?:\.\w+)*\b|\bCCTL\b", re.I
    ),
    # Deterministic witnesses below were derived by compiling a minimal
    # kernel per mechanism (see knowledge_base/witness_evidence/) and
    # reading the SASS; every opcode is nvcc 12.9 / sm_90a verified.
    # __shfl_sync / warp shuffles.
    "warp_shuffle": re.compile(r"\bSHFL(?:\.\w+)*\b", re.I),
    # __match_any_sync (warp-aggregated atomics).
    "warp_match": re.compile(r"\bMATCH(?:\.\w+)*\b", re.I),
    # __ballot_sync / __activemask.
    "warp_vote": re.compile(r"\bVOTE(?:U)?(?:\.\w+)*\b", re.I),
    # __popc / __clz / __ffs single-instruction bit builtins.
    "bit_count": re.compile(r"\b(?:POPC|FLO)\b", re.I),
    # __reduce_*_sync warp reduction instruction.
    "warp_reduce": re.compile(r"\bREDUX(?:\.\w+)*\b", re.I),
    # Warp-aggregated / global atomics: REDG is the fire-and-forget
    # reduction form, ATOMG the returning form, ATOMG.E.CAS the CAS loop.
    "global_atomic": re.compile(r"\b(?:REDG|ATOMG)\b", re.I),
    # __hfma2 / half2 packed math — with the zeroing idiom excluded.
    # ptxas materializes a zeroed register PAIR as
    # ``HFMA2.MMA Rx, -RZ, RZ, 0, 0`` (multiply -0 by 0): an fp32 kernel
    # with no half arithmetic anywhere carries these, so the bare opcode
    # would fire on pure-fp32 code (observed on 003's V1: 1024 FFMA and
    # 9 zero-init HFMA2, zero half in the source). The witness therefore
    # matches the full instruction and requires a real operand: the source
    # registers must not both be zero registers. A genuine __hfma2 lowers
    # to HFMA2 with data registers or constants, never -RZ,RZ.
    "half2_math": re.compile(
    r"\bH(?:FMA|ADD|MUL|SUB)2(?:\.\w+)*\s+R\d+,"
    r"(?![^;]*\b-?RZ,\s*RZ\b)[^;]*;",
    re.I,
    ),
    # __dp2a / __dp4a int8 dot products.
    "dp_int8": re.compile(r"\bIDP\.\w+a\b", re.I),
    # Video / SIMD instructions (vabsdiff4, vmin/max, etc.).
    "simd_video": re.compile(r"\bV[A-Z]{2,}(?:DIFF|MIN|MAX|AVG|SET|LZ|ABS)\w*\b", re.I),
    # __sinf / __cosf / rsqrtf / __fdividef: MUFU.SIN/.COS/.RSQ/.RCP are
    # emitted ONLY by the fast intrinsics (plain sinf lowers to a
    # polynomial with no MUFU at all). MUFU.EX2 is deliberately excluded:
    # plain expf also emits it (with an FFMA range-reduction prologue), so
    # EX2 alone cannot discriminate fast from standard exp.
    "fast_mufu": re.compile(r"\bMUFU\.(?:SIN|COS|RSQ|RCP|LG2)\b", re.I),
    # fp32 -> fp16 pack (quantization / compression).
    "fp16_pack": re.compile(r"\bF2FP\b", re.I),
    # __threadfence / memory fences.
    "membar": re.compile(r"\bMEMBAR\b", re.I),
    # tex1Dfetch and the texture path.
    "texture": re.compile(r"\bTLD(?:\.\w+)*\b", re.I),
    # Branchless selects: FMNMX (fmaxf/fminf/ternary), FSEL, SEL.
    "select": re.compile(r"\b(?:FMNMX|FSEL|SEL)\b", re.I),
    # cp.async.bulk.tensor (TMA) — narrower than cp_async: the tensor-map
    # path only, for tma-specific strategies.
    "tma_tensor": re.compile(r"\b(?:UTMALDG|UBLKCP)\b", re.I),
    # Spill traffic: local-memory load/store.
    "local_spill": re.compile(r"\b(?:LDL|STL)\b", re.I),
    # programmatic dependent launch: grid dependency acquire/release.
    "pdl": re.compile(r"\b(?:ACQBULK|PREEXIT|GRIDDEP)\b", re.I),
    }
FEATURES = tuple(_PATTERNS)
# Source-level counterparts, used to compare a backup with the current
# version before a compiled artifact exists for the current version. These
# are coarser than the SASS patterns on purpose: they answer "did the source
# reach for the construct", not "did ptxas emit it".
_SOURCE_PATTERNS = {
    "cp_async": re.compile(
    r"cp\.async|__pipeline_memcpy_async|cuda::memcpy_async|"
    r"__pipeline_commit|__pipeline_wait|tma_load|cuTensorMapEncode|"
    r"cp_async_bulk",
    re.I,
    ),
    "mma": re.compile(r"mma\.sync|wgmma|wmma::|tcgen05|nvcuda::wmma", re.I),
    "vec4": re.compile(r"float4|make_float4|double2|int4|uint4|longlong2", re.I),
    "shared_memory": re.compile(
    r"__shared__|extern\s+__shared__|dynamic_shared|__shfl", re.I
    ),
    "setmaxnreg": re.compile(r"setmaxnreg|warp_specializ|warpgroup", re.I),
    "barrier": re.compile(
    r"__syncthreads|__syncwarp|mbarrier|arrive|bar\.sync|NamedBarrier|"
    r"cuda::barrier",
    re.I,
    ),
    "l2_persist": re.compile(
    r"accessPolicyWindow|cudaAccessPropertyPersisting|__ldg|"
    r"cudaStreamSetAttribute|L2_persisting",
    re.I,
    ),
    "warp_shuffle": re.compile(r"__shfl_(?:down|up|xor|idx)_sync", re.I),
    "warp_match": re.compile(r"__match_any_sync|__match_all_sync", re.I),
    "warp_vote": re.compile(r"__ballot_sync|__all_sync|__any_sync|__activemask", re.I),
    "bit_count": re.compile(r"__popc|__clz|__ffs|__brev", re.I),
    "warp_reduce": re.compile(r"__reduce_(?:add|min|max|and|or|xor)_sync", re.I),
    "global_atomic": re.compile(r"atomic(?:Add|Sub|Max|Min|And|Or|Xor|Exch|CAS|Inc|Dec)", re.I),
    "half2_math": re.compile(r"__h(?:fma|add|mul|sub)2|half2", re.I),
    "dp_int8": re.compile(r"__dp2a|__dp4a", re.I),
    "simd_video": re.compile(r"__v(absdiff|min|max|avg|set|clz|abs)\w*", re.I),
    "fast_mufu": re.compile(
    r"__expf|__sinf|__cosf|__logf|rsqrtf|__fdividef|__powf|__tanhf", re.I
    ),
    "fp16_pack": re.compile(r"__float2half|__float2half2|__floats2half2", re.I),
    "membar": re.compile(r"__threadfence(?:_block|_system)?", re.I),
    "texture": re.compile(r"tex1Dfetch|tex2D|cudaTextureObject", re.I),
    "select": re.compile(r"fmaxf|fminf|\?[^;]*:|__saturatef", re.I),
    "tma_tensor": re.compile(r"cp\.async\.bulk\.tensor|cudaTensorMap|CUtensorMap", re.I),
    "local_spill": None, # no source spelling; SASS-only
    "pdl": re.compile(
    r"cudaGridDependencySynchronize|cudaTriggerProgrammaticLaunchCompletion", re.I
    ),
    "mbarrier": re.compile(r"mbarrier|cuda::barrier", re.I),
    "cluster_barrier": re.compile(
    r"__cluster_dims__|cluster\.sync|map_shared_rank|this_cluster", re.I
    ),
    }
@dataclass(frozen=True)
class MechanismReport:
    sass_ok: bool
    features: dict
    expected: tuple
    delivered: Optional[bool]
    def to_dict(self) -> dict:
        return {
            "sass_ok": self.sass_ok,
            "features": dict(self.features),
            "expected": list(self.expected),
            "delivered": self.delivered,
            }
def _validate_witness(name: str, witness) -> None:
    """One witness entry: a known feature name or a count spec."""
    if isinstance(witness, str):
        if witness not in FEATURES:
            raise ValueError(
                f"technique {name}: unknown witness feature {witness!r}"
                )
        return
    if isinstance(witness, dict) and "opcode" in witness:
        direction = witness.get("direction", "decrease")
        if direction not in ("decrease", "increase"):
            raise ValueError(
                f"technique {name}: witness direction must be "
                f"increase/decrease, got {direction!r}"
                )
        ratio = witness.get("ratio", 0.7)
        if not isinstance(ratio, (int, float)) or not 0 < ratio < 10:
            raise ValueError(
                f"technique {name}: witness ratio must be a positive "
                f"number, got {ratio!r}"
                )
        return
    raise ValueError(f"technique {name}: invalid witness {witness!r}")
def load_map(path: Path | str = DEFAULT_MAP) -> dict:
    """Load and validate the technique -> expected-feature map.
    v2 entries are feature-name lists. v3 entries are witness objects
    ``{"all": [...], "any": [...]}`` where each witness is a feature name
    or a count spec ``{"opcode", "direction", "ratio"}``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"mechanism map is not an object: {path}")
    declared = payload.get("features", list(FEATURES))
    unknown_declared = [name for name in declared if name not in FEATURES]
    if unknown_declared:
        raise ValueError(
            f"mechanism map declares unknown features: {unknown_declared}"
            )
    techniques = payload.get("techniques", {})
    if not isinstance(techniques, dict):
        raise ValueError(f"mechanism map techniques is not an object: {path}")
    for name, expected in techniques.items():
        if not isinstance(name, str):
            raise ValueError(f"invalid mechanism map entry: {name!r}")
        if isinstance(expected, list):
            unknown = [f for f in expected if f not in FEATURES]
            if unknown:
                raise ValueError(
                    f"technique {name}: unknown expected features {unknown}"
                    )
            continue
        if isinstance(expected, dict):
            for key in expected:
                if key not in ("all", "any"):
                    raise ValueError(
                        f"technique {name}: witness object keys must be "
                        f"all/any, got {key!r}"
                        )
            for witness in expected.get("all", []) or []:
                _validate_witness(name, witness)
            for witness in expected.get("any", []) or []:
                _validate_witness(name, witness)
            continue
        raise ValueError(f"invalid mechanism map entry: {name!r}")
    return payload
def witness_specs(
    technique: str, path: Path | str = DEFAULT_MAP
    ) -> Optional[dict]:
    """The v3 witness object for a technique; None for v2/unmapped entries."""
    mapped = load_map(path).get("techniques", {})
    spec = mapped.get(technique)
    if isinstance(spec, dict):
        return spec
    return None
def expected_features(
    technique: str,
    path: Path | str = DEFAULT_MAP,
    members: Optional[Callable[[str], tuple[str, ...]]] = None,
    ) -> tuple:
    """Expected features for a technique; ``()`` when unmapped.
    With ``members`` (a callable resolving a combination to its member
    technique names), a combination's expectation is the union of its
    members' expectations. A hand-written entry on the combination still
    wins, so an explicitly mapped recipe is never widened by derivation.
    """
    if not technique:
        return ()
    mapped = load_map(path).get("techniques", {})
    if technique in mapped:
        return _witness_names(mapped[technique])
    if members is not None:
        union: list[str] = []
        for member in members(technique):
            for name in _witness_names(mapped.get(member, ())):
                if name not in union:
                    union.append(name)
        return tuple(union)
    return ()
def _witness_names(spec) -> tuple[str, ...]:
    """Feature names from a v2 list or v3 witness spec, order preserved."""
    if isinstance(spec, str):
        return (spec,)
    if isinstance(spec, list) and spec and all(isinstance(x, str) for x in spec):
        return tuple(spec)
    # v3 object spec: witnesses under "all" / "any" / bare names.
    if isinstance(spec, dict):
        out: list[str] = []
        for key in ("all", "any"):
            for entry in spec.get(key, []) or []:
                for name in _witness_names(entry):
                    if name not in out:
                        out.append(name)
        return tuple(out)
    return ()
def _opcode_counts(sass_text: str) -> dict[str, int]:
    """Count SASS instructions per opcode, address comments stripped."""
    counts: dict[str, int] = {}
    for line in sass_text.splitlines():
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9.]*)", line)
        if m:
            op = m.group(1).split(".")[0]
            counts[op] = counts.get(op, 0) + 1
    return counts
def _witness_holds(
    witness,
    features: dict,
    counts: dict[str, int],
    base_features: Optional[dict],
    base_counts: Optional[dict[str, int]],
    ) -> Optional[bool]:
    """Evaluate one witness spec; None when it cannot be decided."""
    if isinstance(witness, str):
        if witness not in features:
            return None
        if base_features is None:
            return None
        return bool(features[witness]) and not base_features.get(witness)
    if isinstance(witness, dict) and "opcode" in witness:
        op = witness["opcode"]
        direction = witness.get("direction", "decrease")
        ratio = float(witness.get("ratio", 0.7))
        if counts is None or base_counts is None:
            return None
        if op not in counts and op not in base_counts:
            return None
        now, before = counts.get(op, 0), base_counts.get(op, 0)
        if direction == "decrease":
            if before == 0:
                return None
            return now <= before * ratio
        if direction == "increase":
            return now >= max(before, 1) * (1.0 / max(ratio, 1e-9))
        return None
    return None
def detect_from_sass(
    sass_text: str,
    expected: Iterable[str] = (),
    base_features: Optional[dict] = None,
    expected_specs: Optional[dict] = None,
    base_opcode_counts: Optional[dict] = None,
    ) -> MechanismReport:
    """Classify known mechanisms in a SASS dump.
    ``delivered`` answers "did this attempt ADD the mechanism", not "does
    the binary contain it": a feature the base version already carries is
    not something the attempt delivered, and reading it as delivery made
    ``implementation_weak`` unreachable for any technique whose mechanism
    the base already had. Without ``base_features`` the question cannot be
    asked, so ``delivered`` stays None rather than asserting presence.
    v2 semantics (feature names only): any expected feature newly present
    counts as delivered — single-feature techniques; multi-feature entries
    were combinations where any() let a partial recipe pass.
    v3 semantics (``expected_specs``): the map entry is an object with
    ``all`` and/or ``any`` witness lists. ``all`` requires every witness to
    hold (a combination delivers only its whole recipe), ``any`` requires
    at least one. ``count`` witnesses compare opcode counts against
    ``base_opcode_counts``, so "fewer loads" is as checkable as "new
    instruction".
    """
    expected = tuple(expected)
    features = {
        name: bool(pattern.search(sass_text or ""))
        for name, pattern in _PATTERNS.items()
        }
    counts = None
    base_counts = None
    if expected_specs is not None:
        counts = _opcode_counts(sass_text or "")
        base_counts = base_opcode_counts or None
        all_witnesses = list(expected_specs.get("all", []) or [])
        any_witnesses = list(expected_specs.get("any", []) or [])
        if not all_witnesses and not any_witnesses:
            delivered = None
        else:
            evaluated_all = [
                _witness_holds(w, features, counts, base_features, base_counts)
                for w in all_witnesses
                ]
            evaluated_any = [
                _witness_holds(w, features, counts, base_features, base_counts)
                for w in any_witnesses
                ]
            # "all" is a conjunction: one undecidable witness makes the
            # whole question undecidable. "any" is a disjunction: a
            # witness that cannot be asked (e.g. a division-elimination
            # count witness on a base that never divided) simply fails
            # to fire; another arm can still deliver.
            if any(v is None for v in evaluated_all):
                delivered = None
            elif not evaluated_any:
                delivered = all(evaluated_all)
            else:
                fired = [v for v in evaluated_any if v is True]
                delivered = all(evaluated_all) and bool(fired)
        return MechanismReport(True, features, expected, delivered)
    if not expected or not set(expected) <= set(features):
        delivered = None
    elif base_features is None:
        delivered = None
    else:
        delivered = any(
            features[name] and not base_features.get(name)
            for name in expected
            )
    return MechanismReport(True, features, expected, delivered)
_SOURCE_CONFIRMED = {
    # SASS features that can also be asked of the source. A feature fired in
    # SASS but absent from the source is a compiler idiom (the HFMA2 -RZ,RZ
    # register-zeroing form), not a mechanism the code carries, so the
    # witness requires both. Features not listed (cp_async, tma_tensor, ...)
    # have no benign compiler-generated form: if the opcode appears, the
    # mechanism is there.
    "half2_math",
    }
def confirm_features(features: dict, source: dict) -> dict:
    """Drop SASS features a clean source contradicts.
    ``features`` come from the compiled SASS; ``source`` from scanning the
    candidate's source text. For the witnesses in _SOURCE_CONFIRMED, the
    mechanism must appear in BOTH: ptxas emits HFMA2.MMA Rx, -RZ, RZ as a
    register-pair zeroing idiom for code with no half arithmetic at all,
    so the SASS alone cannot prove the mechanism. The source scan is the
    tie-breaker: a genuine __hfma2/half2 leaves a token the compiler
    cannot invent.
    """
    if not features:
        return features
    return {
        name: value
        and (name not in _SOURCE_CONFIRMED or bool(source.get(name)))
        for name, value in features.items()
        }
def source_features(code: str) -> dict:
    """Detect the same mechanisms in source code (comments ignored)."""
    text = re.sub(r"/\*.*?\*/", "", code or "", flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return {
        name: bool(pattern.search(text)) if pattern else False
        for name, pattern in _SOURCE_PATTERNS.items()
        }
def opcode_counts_of(
    binary_path: Path | str, dump: Optional[Callable[[Path], Optional[str]]] = None
    ) -> dict:
    """Opcode counts of a compiled binary; ``{}`` when SASS is unavailable."""
    text = (dump or dump_sass)(Path(binary_path))
    if not text:
        return {}
    return _opcode_counts(text)
def _presence_of_witness(
    witness,
    features: dict,
    counts: Optional[dict],
    base_counts: Optional[dict],
    ) -> Optional[bool]:
    """Presence of one witness in THIS code.
    ``_witness_holds`` answers delivery (did the attempt ADD the mechanism,
    against the base); this answers the audit question (does the committed
    code CONTAIN it). A feature witness is present when the feature fires.
    An ``increase`` count witness (use MORE of the opcode) is present when
    the opcode exists at all — code that carries FFMA is code that uses
    FMA, whatever the base carried. A ``decrease`` count witness (use
    LESS) can only be answered against the base: the strategy's mark on
    the code IS the reduction, so without a base count it stays unknown,
    and a base that never carried the opcode (nothing to reduce) is
    unknown too — matching ``_witness_holds``.
    """
    if isinstance(witness, str):
        if witness not in features:
            return None
        return bool(features[witness])
    if isinstance(witness, dict) and "opcode" in witness:
        if counts is None:
            return None
        op = witness["opcode"]
        if witness.get("direction", "decrease") == "increase":
            return counts.get(op, 0) > 0
        if base_counts is None or base_counts.get(op, 0) == 0:
            return None
        return counts.get(op, 0) <= base_counts.get(op, 0) * float(
            witness.get("ratio", 0.7)
            )
    return None
def presence_from_specs(
    specs: Optional[dict],
    features: dict,
    counts: Optional[dict] = None,
    base_counts: Optional[dict] = None,
    ) -> Optional[bool]:
    """Whether the code contains the mechanism a v3 witness spec describes.
    Evaluates the spec's ``all``/``any`` structure the same way
    ``detect_from_sass`` evaluates it for delivery, but each witness asks
    only "is it in this code" (see ``_presence_of_witness``). None when
    the spec has no witnesses or a witness cannot be asked — the caller
    treats that as "presence unknown", never as absent.
    """
    if not isinstance(specs, dict):
        return None
    all_witnesses = list(specs.get("all", []) or [])
    any_witnesses = list(specs.get("any", []) or [])
    if not all_witnesses and not any_witnesses:
        return None
    evaluated_all = [
        _presence_of_witness(w, features, counts, base_counts)
        for w in all_witnesses
        ]
    if any(v is None for v in evaluated_all):
        return None
    if not any_witnesses:
        return all(evaluated_all)
    evaluated_any = [
        _presence_of_witness(w, features, counts, base_counts)
        for w in any_witnesses
        ]
    if all(v is not True for v in evaluated_any):
        # No arm of the disjunction fires. An arm that is None (cannot be
        # asked) did not fire either; if every arm is None the whole
        # question is unknown, not absent.
        if all(v is None for v in evaluated_any):
            return None
        return False
    return all(evaluated_all) and True
# Labels for the code-diagnosed bottleneck signals. "sass:total" is the
# whole-instruction count; per-opcode labels let a signal watch one family
# (loads, stores) without tying the verdict to a single strategy's witness.
_SASS_SIGNAL_OPS = ("LDG", "LDL", "LDS", "STG", "STL", "STS", "BRA")
def total_and_feature_counts(counts: dict) -> dict:
    """Signal-space view of an opcode-count dict.
    Returns ``sass:total`` (all instructions), ``sass:<opcode>`` for the
    watched instruction families, and ``sass:launches`` (S2R-based is not
    reliable; leave launches to the e2e split). Only what a bottleneck
    signal can reference appears here, so unmapped labels never pretend
    to be evidence.
    """
    out: dict[str, int] = {"sass:total": sum(counts.values())}
    for op in _SASS_SIGNAL_OPS:
        if counts.get(op):
            out[f"sass:{op}"] = counts[op]
    return out
def dump_sass(binary_path: Path | str, timeout: float = 60.0) -> Optional[str]:
    """Dump SASS with cuobjdump; None when the tool is unavailable/fails."""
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
def detect(
    binary_path: Path | str,
    expected: Iterable[str] = (),
    *,
    dump: Optional[Callable[[Path], Optional[str]]] = None,
    base_features: Optional[dict] = None,
    expected_specs: Optional[dict] = None,
    base_opcode_counts: Optional[dict] = None,
    ) -> MechanismReport:
    """Detect mechanisms in a compiled binary; unknown when SASS is unavailable.
    ``base_features`` are the features of the version this attempt started
    from, so ``delivered`` describes what the attempt added. Pass None when
    the base SASS could not be read; ``delivered`` is then unknown.
    ``expected_specs`` is the v3 witness object from the map (all/any);
    ``base_opcode_counts`` (captured when the base was measured) enables
    count witnesses.
    """
    expected = tuple(expected)
    text = (dump or dump_sass)(Path(binary_path))
    if not text:
        return MechanismReport(
            False, {name: False for name in FEATURES}, expected, None
            )
    return detect_from_sass(
        text,
        expected,
        base_features,
        expected_specs=expected_specs,
        base_opcode_counts=base_opcode_counts,
        )
