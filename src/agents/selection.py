"""Measurement, routing, diagnosis, strategy selection, generation, repair."""
from __future__ import annotations
import re
import time
from dataclasses import dataclass, field, replace as dc_replace
from pathlib import Path
from typing import Callable, Optional
from ..config import config
from . import artifacts, attribution, cheating_guard, mechanism, selector
from .adapters import compile_cu, lint_cu
from .errors import (
    CompileError,
    ContractError,
    FailureKind,
    FeedbackError,
    NcuError,
    NetworkError,
    )
from .mechanical_fixes import lint_with_mechanical_fixes
from .execution import (
    KernelEvaluator,
    classify_error,
    classify_failure,
    cross_call_state,
    extract_error_report,
    harness_float_dtype,
    narrow_float_tokens,
    repair_guidance,
    )
from .knowledge import KnowledgeBase, Route
from .llm import (
    ChatModel,
    NoResponseError,
    ParseError,
    parse_code_fence,
    parse_field,
    parse_operator_type,
    )
from .prompts import (
    commit_rule_text,
    extract_host_launch_function,
    build_bottleneck_prompt,
    build_generation_prompt,
    build_launcher_prompt,
    build_mechanism_review_prompt,
    build_reformat_prompt,
    build_repair_prompt,
    build_technique_prompt,
    render_not_offered,
    )
from .profiling import KernelProfiler, clean_kernel_name
from .profile_digest import digest_profile
__all__ = [
    "LAUNCHER_ROUTE_SHARE",
    "MAX_FIX_ATTEMPTS",
    "MAX_REPAIR_CALLS",
    "NO_LAUNCHER_BOTTLENECK",
    "TOP_K_COVERAGE_THRESHOLD",
    "Measurement",
    "Diagnosis",
    "BottleneckAlternative",
    "TechniqueChoice",
    "Validation",
    "match_name",
    "is_deterministic_ncu_failure",
    "measure_and_route",
    "observe_candidate",
    "attribution_of",
    "diagnose",
    "choose_technique",
    "generate",
    "repair_until_valid",
    "commit_rule_text",
    "bare_launcher",
    "menu_entries",
    "priority_menu_entries",
    "gemm_uplift_entries",
    "operator_type_hint",
    "repair_stop_text",
    "stopped_on_llm_fault",
    ]
LAUNCHER_ROUTE_SHARE = 0.20
# Ten LLM repair calls, plus the final validation that is not repaired.
MAX_REPAIR_CALLS = 10
MAX_FIX_ATTEMPTS = MAX_REPAIR_CALLS + 1
NO_LAUNCHER_BOTTLENECK = "no_launcher_bottleneck"
TOP_K_COVERAGE_THRESHOLD = 0.80
# A direction that fails to produce a valid candidate this many times in a row
# is treated as a harness/selection fault, not a bad candidate.
DIRECTION_FAILURE_LIMIT = 3
# Consecutive NCU collection failures tolerated before the operator is
# abandoned. NCU failing is an instrumentation problem, not a judgement on the
# direction.
NCU_FAILURE_LIMIT = 20
# Identical consecutive error reports tolerated inside one repair loop.
REPEAT_ERROR_LIMIT = 2
# Fallback reason tokens, recorded on Diagnosis.fallback / TechniqueChoice.fallback
# and rendered into the step row. A non-empty value means: this stage's LLM
# answer was unusable, so the choice came from the deterministic rule (menu
# order, first entry never tried on this version) instead of the model.
EMPTY_RESPONSE_FALLBACK = "no LLM answer"
UNPARSED_FALLBACK = "unparsed answer"
VERIFICATION_WARNING = (
    "VERIFICATION WARNING: this driver reports 'passed' for a kernel that "
    "writes no output. Numerics cannot reject a wrong kernel on this "
    "operator, so every speedup measured here is UNVERIFIED. Do not exploit "
    "the tolerance, skip outputs, or narrow the computation."
    )
# Reference calls in the driver that identify an operator whose math has a
# tensor-core formulation. Read off the driver rather than the model's answer:
# the lane check has to be computed before the diagnosis exists.
_TENSOR_REFERENCE_CALLS = {
    "matmul": "gemm",
    "mm": "gemm",
    "bmm": "gemm",
    "einsum": "gemm",
    "addmm": "gemm",
    "baddbmm": "gemm",
    "conv1d": "conv",
    "conv2d": "conv",
    "conv3d": "conv",
    "conv_transpose1d": "conv",
    "conv_transpose2d": "conv",
    "conv_transpose3d": "conv",
    }
def operator_type_hint(driver_code: str) -> str:
    """Best-effort operator type from the driver's reference call, or "".
    Only used to decide whether an idle tensor pipe is a missing lane. The
    model still names the type; this is the deterministic half of the check.
    """
    for match in re.finditer(r"(?:torch|at)::(\w+)\s*\(", driver_code or ""):
        found = _TENSOR_REFERENCE_CALLS.get(match.group(1).lower())
        if found:
            return found
    return ""
def _driver_dtype(driver_code: str) -> str:
    """Precision bucket from the declared dtype.
    The harness template mentions every dtype it can validate (``kb_poison``
    branches on kFloat16 / kFloat32 / kFloat64), so scanning for the first
    token that appears always finds kFloat16. The tensor's actual type is the
    one in the TensorOptions chain.
    """
    match = re.search(
        r"TensorOptions\(\)\s*\.dtype\(\s*(?:torch|at)::(\w+)\s*\)",
        driver_code or "",
        )
    if not match:
        return "fp32"
    return {
        "kFloat16": "fp16",
        "kHalf": "fp16",
        "kBFloat16": "bf16",
        "kFloat64": "fp64",
        "kDouble": "fp64",
        }.get(match.group(1), "fp32")
def _with_verification_warning(evidence: str, warning: str) -> str:
    if not warning:
        return evidence or ""
    return f"{warning}\n{evidence}" if evidence else warning
def _with_reference(evidence: str, reference_line: str) -> str:
    """Append the reference-time line to the measured evidence."""
    if not reference_line:
        return evidence
    body = evidence.rstrip("\n") + "\n" if evidence else ""
    return body + reference_line + "\n"
def _require_answer(text: str, purpose: str) -> str:
    """Treat an empty LLM reply as a fault, not as a silent fallback.
    The real client already raises NoResponseError; this also covers fakes and
    any transport that returns text without content.
    """
    if not (text or "").strip():
        exc = NoResponseError(f"LLM {purpose} response was empty")
        exc.kb_stop = "empty-response"
        raise exc
    return text
def _log_unparsed(
    folder: Path, *, step: int, stage: str, purpose: str, text: str
    ) -> None:
    """Record a non-empty LLM reply that carried no usable selection field."""
    artifacts.log_error(
        folder,
        step=step,
        attempt=None,
        stage=stage,
        error_kind="llm",
        error_type=f"LLM {purpose} answer could not be parsed",
        raw_error=(text or "")[:500],
        report="the reply did not contain a usable selection field",
        )
@dataclass
class Measurement:
    e2e_ms: float
    kernel_ms: float
    non_kernel_ms: float
    share: float
    durations: dict
    top_kernel: Optional[str]
    route: Route
    ncu_summary: str
    probe_ok: bool
    evidence: str
    ncu_kernels: tuple[str, ...] = ()
    # SASS mechanism features of this version. Captured here because the
    # binary is deleted on the way out; a candidate's ``delivered`` is judged
    # against these, so the base has to survive as data, not as a path.
    features: dict = field(default_factory=dict)
    features_ok: bool = False
    # Opcode counts of the same dump, for count witnesses ("fewer loads").
    opcode_counts: dict = field(default_factory=dict)
@dataclass
class BottleneckAlternative:
    """A ranked runner-up diagnosis, never the one used for the first attempt."""
    bottleneck: str
    confidence: str
    reason: str
@dataclass
class Diagnosis:
    bottleneck: str
    route: Route
    reason: str
    operator_type: Optional[str]
    evidence: str
    ncu_summary: str
    target_kernel: Optional[str] = None
    # How directly the evidence supports ``bottleneck``: high, medium, low.
    confidence: str = ""
    # Ranked alternatives, used only when the primary bottleneck has no
    # selectable strategy.
    alternatives: tuple[BottleneckAlternative, ...] = ()
    # Set when the choice came from a deterministic fallback, not the model.
    fallback: str = ""
@dataclass
class TechniqueChoice:
    name: str
    kind: str
    reason: str
    generation_excerpt: str
    # Set when the choice came from a deterministic fallback, not the model.
    fallback: str = ""
@dataclass
class Validation:
    code: str
    binary_path: Path
    e2e_ms: float
    attempt: int
    first_error: str = ""
def _normalize_token(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", (value or "").lower())
def _edit_distance(a: str, b: str, cutoff: int = 3) -> int:
    """Levenshtein distance with an early-out (kernel-opt lineage): once a
    COMPLETED row's minimum reaches the cutoff the final distance cannot
    come back under it, so >= cutoff is returned."""
    if abs(len(a) - len(b)) >= cutoff:
        return cutoff
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
                ))
        if min(cur) >= cutoff:
            return cutoff
        prev = cur
    return prev[-1]
def match_name(candidates: list[str], name: Optional[str]) -> Optional[str]:
    """Match an LLM-returned name to a canonical candidate name.
    Exact match, case/space/separator-insensitive match, then the first
    token (LLMs sometimes append explanations), then an edit-distance
    typo match. The typo layer comes from kernel-opt's measured data:
    LLM menu picks are REGENERATED from semantic memory, not copied, so
    word-formation variants leak in (46 of 118 "missing technique"
    proposals there were typos of in-menu names, e.g.
    instruction_level_parallism). Accept the nearest normalized
    candidate at distance <= 3 (this KB's 134 names have minimum
    pairwise distance 4, so a 3-window can never bridge two real
    names); at distance 4 only when unambiguous (second-nearest >= 6).
    Names shorter than 8 characters get no fuzzy matching at all
    (collisions).
    """
    if not name:
        return None
    name = name.strip().strip("`\"'")
    if not name:
        return None
    variants = [name, _normalize_token(name)]
    if name.split():
        variants.append(_normalize_token(name.split()[0].strip(":,;.")))
    normalized = {_normalize_token(candidate): candidate for candidate in candidates}
    for variant in variants:
        if variant in candidates:
            return variant
        if variant in normalized:
            return normalized[variant]
    v = _normalize_token(name)
    if len(v) >= 8 and normalized:
        ranked = sorted(
            (_edit_distance(v, nc, cutoff=8), cand)
            for nc, cand in normalized.items()
            )
        d1, c1 = ranked[0]
        d2 = ranked[1][0] if len(ranked) > 1 else 99
        if d1 <= 3 or (d1 == 4 and d2 >= 6):
            return c1
    return None
def _first_fresh(candidates, stale) -> str:
    """The first candidate that has not been worked through, else the first.
    The menu is ordered by the knowledge base, so this is a deterministic
    last resort: it keeps the loop moving to a different angle even when the
    model picked nothing usable.
    """
    for name in candidates:
        if name not in stale:
            return name
    return candidates[0]
_CONFIDENCE_LEVELS = ("high", "medium", "low")
def parse_confidence(value: Optional[str]) -> str:
    """Normalize a model confidence to high/medium/low, else empty."""
    token = (value or "").strip().strip("`\"'").lower()
    return token if token in _CONFIDENCE_LEVELS else ""
def parse_alternatives(
    text: str,
    names: list[str],
    selected: str,
    limit: int = 2,
    ) -> tuple[BottleneckAlternative, ...]:
    """Parse the ranked alternatives, keeping only distinct menu names."""
    alternatives = []
    seen = {selected}
    for index in range(1, limit + 1):
        name = match_name(
            names, parse_field(text, f"ALTERNATIVE_BOTTLENECK_{index}")
            )
        if not name or name in seen:
            continue
        seen.add(name)
        alternatives.append(
            BottleneckAlternative(
            bottleneck=name,
            confidence=parse_confidence(
            parse_field(text, f"ALTERNATIVE_CONFIDENCE_{index}")
            ),
            reason=parse_field(text, f"ALTERNATIVE_REASON_{index}") or "",
            )
            )
    return tuple(alternatives)
def _operator_type_applies(doc, operator_type: str) -> bool:
    """An entry with no declared types stays applicable to every type."""
    if not operator_type or operator_type == "other":
        return True
    types = getattr(doc, "applicable_operator_types", None)
    return not types or operator_type in types
def menu_entries(
    kb: KnowledgeBase,
    bottleneck: str,
    gpu_sm: str = "",
    operator_type: str = "",
    ):
    """Every entry mounted under one bottleneck that this GPU can run.
    The architecture whitelist is always applied. When ``operator_type`` is
    given, entries that explicitly declare other operator types are left out;
    an entry with no declared types stays selectable. Usage history is not a
    gate and is reported to the model in the prompt instead. Entries are
    returned in knowledge-base order.
    """
    techniques = []
    seen = set()
    for technique in kb.techniques_for(bottleneck, gpu_sm):
        if technique.name in seen:
            continue
        if not _operator_type_applies(
            kb.strategy_doc(technique.name), operator_type
            ):
            continue
        seen.add(technique.name)
        techniques.append(technique)
    combinations = [
        combination
        for combination in kb.combinations_for(bottleneck, gpu_sm)
        if _operator_type_applies(combination, operator_type)
        ]
    return techniques, combinations
def priority_menu_entries(
    kb: KnowledgeBase,
    techniques,
    combinations,
    *,
    bottleneck_name: str,
    ncu_summary: str = "",
    p1_stale_steps: int = 0,
):
    """Apply C2 priority rules to one bottleneck's menu entries."""
    try:
        diagnosis_class = kb.bottleneck(bottleneck_name).priority_class
    except Exception:
        diagnosis_class = "P2"
    priority_map = selector.technique_priority_map(
        kb,
        selector.parse_p3_techniques(
            getattr(config, "SEARCH_P3_TECHNIQUES", "")
        ),
    )
    p3_default = selector.PRIORITY_P2

    def priority_of(name: str) -> str:
        return priority_map.get(name, p3_default)

    saturation = attribution.binding_saturation(ncu_summary)
    headroom = attribution.headroom(saturation)
    return selector.filter_priority_menu(
        techniques,
        combinations,
        priority_of=priority_of,
        diagnosis_class=diagnosis_class,
        p1_stale_steps=p1_stale_steps,
        p1_stale_limit=getattr(config, "SEARCH_P1_STALE_LIMIT", 15),
        headroom=headroom,
        p3_headroom_gate=getattr(
            config, "SEARCH_P3_HEADROOM_GATE", 1.15
        ),
    )


_GEMM_UPLIFT_BOTTLENECK = "compute_throughput_saturated"


def gemm_uplift_entries(
    kb: KnowledgeBase,
    techniques,
    combinations,
    *,
    operator_type: str,
    diagnosis_bottleneck: str,
):
    """Inject sm90 TC pipeline recipes into a GEMM menu (deduplicated)."""
    if operator_type != "gemm":
        return techniques, combinations
    if diagnosis_bottleneck == _GEMM_UPLIFT_BOTTLENECK:
        return techniques, combinations
    try:
        source = kb.bottleneck(_GEMM_UPLIFT_BOTTLENECK)
    except Exception:
        return techniques, combinations
    existing = {t.name for t in techniques} | {c.name for c in combinations}
    extra_techniques = []
    for ref in source.techniques:
        doc = kb.strategy_doc(ref.name)
        target = getattr(doc, "target_arch", "") if doc else ""
        if not target.startswith("sm_90"):
            continue
        if ref.name in existing:
            continue
        extra_techniques.append(ref)
        existing.add(ref.name)
    extra_combinations = []
    for name in source.combinations:
        if not name.startswith("sm90_gemm"):
            continue
        if name in existing:
            continue
        doc = kb.combination_doc(name)
        if doc is None:
            continue
        extra_combinations.append(doc)
        existing.add(name)
    if extra_techniques:
        techniques = list(techniques) + extra_techniques
    if extra_combinations:
        combinations = list(combinations) + extra_combinations
    return techniques, combinations


_BEFORE_LAUNCH = ("cudaMalloc", "cudaFree", "cudaMemcpy", "cudaMemset")
_AROUND_LAUNCH = (
    "cudaStream",
    "cudaEvent",
    "cudaDeviceSynchronize",
    "cudaHostAlloc",
    "cudaFuncSetAttribute",
    "cuTensorMapEncode",
    "cudaLaunch",
    )
def bare_launcher(code: str) -> bool:
    """True when the launch path is one bare kernel launch with no host work.
    That shape cannot have a launcher-side bottleneck: the non-kernel share is
    fixed harness/benchmark overhead. The check only skips a pointless LLM
    question - the kernel route is entered directly.
    """
    host = extract_host_launch_function(code)
    if not host or host.count("<<<") != 1:
        return False
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", host, flags=re.S)
    body = body[body.find("{") :]
    if any(token in body for token in _BEFORE_LAUNCH + _AROUND_LAUNCH):
        return False
        # A helper called from the launch path can hide cudaMalloc/stream setup.
        # Only a single launch plus harmless error/print calls is "bare".
    calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))
    # ``const dim3 grid(...)`` / ``const dim3 block(...)`` construct the launch
    # configuration; the initializer looks like a call but is a declaration.
    # Every seed in level1-oneshape uses this form.
    declared = set(
        re.findall(
        r"\b(?:dim3|unsigned|u?int\d*_t|size_t|auto|float|double|int"
        r"|long|short|char|bool)\s+([A-Za-z_]\w*)\s*[=({\[,;]",
        body,
        )
        )
    allowed = {
        "cudaGetLastError",
        "cudaPeekAtLastError",
        "cudaDeviceSynchronize",
        "cudaGetErrorString",
        "printf",
        "fprintf",
        "if",
        "for",
        "while",
        "switch",
        "return",
        "sizeof",
        "decltype",
        "static_cast",
        "reinterpret_cast",
        "const_cast",
        "dynamic_cast",
        }
    return not (calls - allowed - declared)
_REPAIR_STOP_TEXT = {
    "budget": "the repair budget was used up",
    "repeated-error": "it kept failing with the same error",
    "llm-error": "the repair request itself failed",
    "empty-response": "the repair reply was empty",
    "request-timeout": "the LLM request timed out",
    "parse-error": "the repair reply contained no code block",
    "network-error": "the lint/compile service failed before judging the candidate",
    }
def tag_repair_stop(exc: BaseException, attempts: int, reason: str) -> None:
    """Record on the exception why the repair loop stopped, for the log.
    An LLM reply that was empty or fully truncated already carries a more
    specific tag; keep it instead of overwriting it with the generic one.
    """
    exc.kb_attempts = attempts
    if not getattr(exc, "kb_stop", ""):
        exc.kb_stop = reason
def stopped_on_llm_fault(exc: BaseException) -> bool:
    """True when the repair loop ended because the LLM or service failed.
    The candidate then never got its repairs, so the stop says nothing about
    whether the technique can be made to work. ``network-error`` belongs here:
    the lint/compile service failed before judging the code.
    """
    return getattr(exc, "kb_stop", "") in (
        "llm-error",
        "parse-error",
        "empty-response",
        "request-timeout",
        "network-error",
        )
def direction_error_type(exc: BaseException) -> str:
    """Human-readable failure type for the diagnosis/technique phase.
    That phase never compiles a candidate, so reusing the candidate error
    classifier would label an LLM timeout as a compilation error.
    """
    stop = getattr(exc, "kb_stop", "")
    if stop == "request-timeout":
        return (
            "LLM DIRECTION REQUEST TIMED OUT "
            "(the request exceeded its time limit)"
            )
    if stop == "empty-response":
        return "LLM DIRECTION REQUEST RETURNED NO ANSWER"
    if stop in ("llm-error", "parse-error"):
        return "LLM DIRECTION REQUEST FAILED"
    return f"DIRECTION SELECTION FAILED ({type(exc).__name__})"
def repair_stop_text(exc: BaseException, phase: str = "repair") -> str:
    """One clause describing how a generate/repair failure ended.
    The repair loop can stop for four different reasons, not only when the
    budget runs out, so the log must not claim exhaustion unconditionally.
    """
    if phase == "direction":
        stop = getattr(exc, "kb_stop", "")
        if stop == "request-timeout":
            return "no direction chosen: the LLM request timed out"
        if stop == "empty-response":
            return "no direction chosen: the LLM answer was empty"
        if stop in ("llm-error", "parse-error"):
            return "no direction chosen: the LLM direction request failed"
        return "no direction chosen: the direction request failed"
    if phase == "generate":
        if getattr(exc, "kb_stop", "") == "request-timeout":
            return (
                "the LLM request timed out before any candidate was "
                "validated"
                )
        return "generation failed before any candidate was validated"
    attempts = getattr(exc, "kb_attempts", None)
    label = _REPAIR_STOP_TEXT.get(getattr(exc, "kb_stop", ""))
    if label is None:
        # Not raised by the repair loop's own stop paths (for example a write
        # error before the first validation): do not invent a reason.
        return "no valid candidate was produced"
    if attempts is None:
        return f"no valid candidate ({label})"
    plural = "attempt" if attempts == 1 else "attempts"
    return f"no valid candidate after {attempts} {plural} ({label})"
_DETERMINISTIC_NCU_FAILURES = (
    "profiled no kernels",
    "failed to parse ncu duration csv",
    "failed to parse ncu details csv",
    )
def is_deterministic_ncu_failure(message: str) -> bool:
    """True when retrying cannot fix this NCU failure (no kernels/parse)."""
    text = (message or "").lower()
    return any(marker in text for marker in _DETERMINISTIC_NCU_FAILURES)
async def measure_and_route(
    *,
    current_code: str,
    current_e2e: float,
    folder: Path,
    driver_path: Path,
    ncu_driver_path: Optional[Path],
    gpu_sm: str,
    profiler: KernelProfiler,
    logger,
    force_kernel: bool = False,
    label: str = "step-start",
    ) -> Measurement:
    """Duration probe, launcher/kernel routing, top-kernel detail."""
    step_input = artifacts.write_step_input(folder, current_code)
    profile_driver = ncu_driver_path or driver_path
    binary_path = await compile_cu(
        profile_driver,
        step_input,
        gpu_sm,
        timeout=600,
        job_name=f"{step_input} ({label})",
        inject_stress=False,
        )
    if ncu_driver_path is None:
        logger.warning(
            f"ncu_driver.cpp not found next to {driver_path}; profiling driver.cpp"
            )
    try:
        durations = await profiler.profile_kernel_durations(binary_path, step_input)
        if not durations:
            raise NcuError(
                f"NCU duration probe returned no kernel durations for {step_input}"
                )
        kernel_ms = sum(durations.values())
        non_kernel_ms = max(0.0, current_e2e - kernel_ms)
        share = non_kernel_ms / current_e2e if current_e2e > 0 else 0.0
        top_sorted = sorted(durations, key=durations.get, reverse=True)
        top1 = None
        primary_kernel: str | None = None
        hidden_detail: list[tuple[str, float]] = []
        ncu_summary = ""
        ncu_kernels: list[str] = []
        profiles: list[tuple[str, str]] = []
        if share > LAUNCHER_ROUTE_SHARE and not force_kernel:
            route = Route.LAUNCHER
        else:
            route = Route.KERNEL
            top1 = top_sorted[0]
            summaries, ordered, hidden = await profiler.profile_details(
                binary_path, step_input
                )
            primary_kernel = summaries[0][0] if summaries else None
            selected = summaries[:1]
            if len(summaries) > 1 and kernel_ms > 0:
                primary_share = (
                    durations.get(primary_kernel, 0.0) / kernel_ms
                    )
                # top-1 explains enough of the kernel time on its own, unless
                # the launch holds exactly two kernels: a two-kernel launch is
                # usually an operator split into two real passes (e.g. a
                # depthwise companion), so the second one is part of the
                # operator no matter how small its share is.
                if (
                    primary_share < TOP_K_COVERAGE_THRESHOLD
                    or len(ordered) == 2
                    ):
                    selected = summaries[:2]
            shown = {name for name, _ in selected}
            hidden_detail = [
                (name, ms) for name, ms in hidden if name not in shown
                ]
            for rank, (name, summary) in enumerate(selected, 1):
                covered_ms = durations.get(name, 0.0)
                kernel_share = (
                    100.0 * covered_ms / kernel_ms if kernel_ms else 0.0
                    )
                profiles.append(
                    (
                    f"NCU PROFILE — KERNEL {rank}: {name} "
                    f"({kernel_share:.1f}% of kernel time)",
                    summary,
                    )
                    )
                ncu_kernels.append(name)
            if len(profiles) > 1:
                ncu_summary = "\n\n".join(
                    f"{header}\n{summary}" for header, summary in profiles
                    )
            elif profiles:
                ncu_summary = profiles[0][1]
        def _covered_ms(kernel: str) -> float:
            return durations.get(kernel, 0.0)
        top_kernel_name = (
            primary_kernel if primary_kernel is not None else top1
            )
        evidence = (
            f"- Route: {route.value}\n"
            f"- e2e: {current_e2e:.6f} ms\n"
            f"- kernel (NCU): {kernel_ms:.6f} ms\n"
            f"- non-kernel: {non_kernel_ms:.6f} ms ({share * 100:.1f}% of e2e)\n"
            )
        # A launcher route optimizes the host path; which kernel runs and
        # how the kernel time splits is not its evidence, so no kernel line
        # is offered to the diagnosis.
        if route == Route.KERNEL and top_kernel_name is not None:
            matched_ms = _covered_ms(top_kernel_name)
            matched_pct = (
                100.0 * matched_ms / kernel_ms if kernel_ms else 0.0
                )
            if top1 is not None and top_kernel_name != top1:
                top1_ms = _covered_ms(top1)
                top1_pct = 100.0 * top1_ms / kernel_ms if kernel_ms else 0.0
                evidence += (
                    f"- top-1 kernel (duration): {top1} "
                    f"({top1_ms:.6f} ms, {top1_pct:.1f}% of kernel time)\n"
                    f"- profiled kernel (detail): {top_kernel_name} "
                    f"({matched_ms:.6f} ms, {matched_pct:.1f}% of kernel "
                    "time)\n"
                    )
            else:
                evidence += (
                    f"- top-1 kernel: {top_kernel_name} "
                    f"({matched_ms:.6f} ms, {matched_pct:.1f}% of kernel "
                    "time)\n"
                    )
        if route == Route.KERNEL and kernel_ms > 0:
            evidence += "- kernel duration split:\n"
            for name in top_sorted:
                pct = 100.0 * durations[name] / kernel_ms
                evidence += (
                    f" - {name}: {durations[name]:.6f} ms "
                    f"({pct:.1f}% of kernel time)\n"
                    )
            for name, ms in hidden_detail:
                pct = 100.0 * ms / kernel_ms if kernel_ms else 0.0
                evidence += (
                    f"- also in this launch, metrics not detailed: {name} "
                    f"({ms:.6f} ms, {pct:.1f}% of kernel time)\n"
                    )
            if not profiles:
                # A kernel route without collected detail is an
                # instrumentation failure, not evidence to diagnose from:
                # raise so the step is retried and counted against the NCU
                # failure limit instead of letting the model guess on an
                # empty profile.
                raise NcuError(
                    "kernel route collected no NCU detail for "
                    f"{step_input} (profiles empty)"
                    )
    finally:
        # The binary goes away here, so read its mechanisms first: a
        # candidate's delivery is judged against this version's features.
        features, features_ok = _sass_features(binary_path)
        opcode_counts = mechanism.opcode_counts_of(binary_path)
        Path(binary_path).unlink(missing_ok=True)
    return Measurement(
        e2e_ms=current_e2e,
        kernel_ms=kernel_ms,
        non_kernel_ms=non_kernel_ms,
        share=share,
        durations=durations,
        # Only a kernel route has a target to optimize; a launcher route's
        # top kernel is bookkeeping, not evidence.
        top_kernel=(
        top_kernel_name if route == Route.KERNEL else None
        ),
        route=route,
        ncu_summary=ncu_summary,
        probe_ok=True,
        evidence=evidence,
        ncu_kernels=tuple(ncu_kernels),
        features=features,
        features_ok=features_ok,
        opcode_counts=opcode_counts,
        )
def _sass_features(binary_path) -> tuple[dict, bool]:
    """SASS mechanism features of one binary, and whether they were read.
    A missing cuobjdump or an unreadable binary is not an error: the caller
    records the delivery question as unknown instead of inventing an answer.
    """
    report = mechanism.detect(binary_path)
    if not report.sass_ok:
        return {}, False
    return dict(report.features), True
def _combination_members(kb) -> Callable[[str], tuple[str, ...]]:
    """Resolve a combination name to its members via the knowledge base."""
    def resolve(name: str) -> tuple[str, ...]:
        if kb is None:
            return ()
        doc = kb.combination_doc(name)
        return doc.members if doc else ()
    return resolve
async def observe_candidate(
    *,
    folder: Path,
    step: int,
    strategy: str,
    kind: str,
    code: str,
    base_code: str,
    base_id: str,
    base_path: str,
    base_e2e: float,
    incumbent_e2e: float,
    e2e_ms: float,
    binary_path: Path,
    driver_path: Path,
    ncu_driver_path: Optional[Path],
    gpu_sm: str,
    profiler: KernelProfiler,
    logger,
    chat: Optional[ChatModel] = None,
    edit: Optional[int] = None,
    bottleneck: str = "",
    base_summary: str = "",
    base_kernels: tuple | list = (),
    base_features: Optional[dict] = None,
    gate: float = 0.0,
    kb_members=None,
    base_opcode_counts: Optional[dict] = None,
    node_id: Optional[str] = None,
    parent: Optional[str] = None,
    ) -> dict:
    """Record one validated candidate's mechanism, diff, profile, and verdict.
    Observation only: this never changes the commit decision. A missing SASS
    dump or a failed candidate profile is recorded as unknown/not_measured and
    must not fail the step. ``edit`` numbers a performance edit of the
    first candidate; ``bottleneck``, ``base_summary`` and ``gate`` let the
    record say why the candidate did or did not clear the gate.
    ``base_features`` are the mechanisms of the version this candidate
    started from. Delivery asks what the attempt ADDED, so a mechanism the
    base already carried does not count; pass None when the base SASS could
    not be read, which leaves delivery unknown. ``kb_members`` resolves a
    combination name to its members so an unmapped combination inherits the
    union of its members' expectations instead of nothing.
    """
    try:
        expected = mechanism.expected_features(
            strategy, members=_combination_members(kb_members)
            )
        specs = mechanism.witness_specs(strategy)
    except Exception as exc:
        logger.warning(f"Step {step}: mechanism map unavailable: {exc}")
        expected = ()
        specs = None
    report = mechanism.detect(
        binary_path,
        expected,
        base_features=base_features,
        expected_specs=specs,
        base_opcode_counts=base_opcode_counts,
        )
    if report.sass_ok:
        # Cross-validate the SASS features against the candidate's own
        # source: a witness that fires in SASS but has no trace in the
        # source is a compiler idiom (the HFMA2 -RZ,RZ register-zeroing
        # form), not a mechanism this code carries.
        report = dc_replace(
            report,
            features=mechanism.confirm_features(
            report.features, mechanism.source_features(code)
            ),
            )
    diff = artifacts.save_attempt_diff(
        folder, step, strategy, base_code, code, edit
        )
    profile = None
    profile_path = None
    profile_error = ""
    try:
        measurement = await measure_and_route(
            current_code=code,
            current_e2e=e2e_ms,
            folder=folder,
            driver_path=driver_path,
            ncu_driver_path=ncu_driver_path,
            gpu_sm=gpu_sm,
            profiler=profiler,
            logger=logger,
            label="candidate",
            )
        profile = {
            "route": measurement.route.value,
            "e2e_ms": measurement.e2e_ms,
            "kernel_ms": measurement.kernel_ms,
            "non_kernel_ms": measurement.non_kernel_ms,
            "share": measurement.share,
            "top_kernel": measurement.top_kernel,
            "ncu_kernels": list(measurement.ncu_kernels),
            "evidence": measurement.evidence,
            "ncu_summary": measurement.ncu_summary,
            }
        profile_path = artifacts.save_candidate_profile(
            folder, step, strategy, profile, edit
            )
    except Exception as exc:
        profile_error = f"{type(exc).__name__}: {exc}"
        logger.warning(
            f"Step {step}: candidate profile failed ({profile_error}); "
            "observation continues without it."
            )
    speedup = base_e2e / e2e_ms if e2e_ms > 0 else 0.0
    speedup_vs_incumbent = incumbent_e2e / e2e_ms if e2e_ms > 0 else 0.0
    expected_metrics = attribution.expected_metrics(bottleneck)
    deltas = {}
    if profile is not None and base_summary:
        deltas = attribution.metric_deltas(
            attribution.parse_metrics(base_summary),
            attribution.parse_metrics(profile["ncu_summary"]),
            )
        # Code-diagnosed bottlenecks are verified by the same evidence they are
        # diagnosed from: workload counts in the compiled code, not NCU. SASS
        # opcode counts carry the same label space as the mechanism features
        # plus a total; the candidate's own dump was read for the mechanism
        # check, the base's counts were captured at measurement time.
    cand_counts = mechanism.opcode_counts_of(binary_path) if report.sass_ok else {}
    if cand_counts and base_opcode_counts:
        for label, after in mechanism.total_and_feature_counts(cand_counts).items():
            before = mechanism.total_and_feature_counts(base_opcode_counts).get(label)
            if before is not None:
                deltas[label] = (before, after, after - before)
    moved = attribution.moved_metrics(deltas, expected_metrics)
    metric_table = attribution.render_metric_table(
        deltas,
        moved,
        base_kernels=base_kernels,
        candidate_kernels=(profile or {}).get("ncu_kernels") or (),
        )
    verdict = attribution.Attribution("measured", "not classified", {}, deltas)
    if gate > 0:
        verdict = attribution.classify(
            speedup_vs_incumbent=speedup_vs_incumbent,
            gate=gate,
            delivered=report.delivered,
            moved=moved or None,
            deltas=deltas,
            )
        # Source-diff mechanism review: only when the SASS witness could not
        # answer (no witness, or one that stayed undecidable). The verdict
        # never changes the commit decision; it fills the delivery question
        # for techniques whose mechanism has no distinctive opcode.
    source_review = None
    if chat is not None and report.delivered is None:
        try:
            source_review = await review_mechanism(
                chat=chat,
                kb=(kb_members if isinstance(kb_members, KnowledgeBase) else None),
                folder=folder,
                step=step,
                technique=strategy,
                diff_summary=diff,
                logger=logger,
                )
        except Exception as exc:
            logger.warning(
                f"Step {step}: source review failed "
                f"({type(exc).__name__}: {exc}); delivery stays unknown."
                )
            source_review = None
            # A decided source review refines the fallback verdicts: an
            # unclassified/mechanism_unchecked attempt whose diff visibly lacks the
            # strategy is implementation_weak by the source evidence.
    if (
        source_review
        and source_review.get("verdict") == "NOT_IMPLEMENTED"
        and verdict.status in ("mechanism_unchecked", "unclassified")
        ):
        verdict = attribution.Attribution(
            "implementation_weak",
            "source review: the diff does not contain the strategy's "
            "changes",
            verdict.moved,
            deltas,
            )
    record = {
        "time": artifacts.now_str(),
        "step": step,
        "strategy": strategy,
        "kind": kind,
        "base_id": base_id,
        "base_path": base_path,
        "base_e2e": base_e2e,
        "expected_mechanism": list(report.expected),
        "mechanism": report.to_dict(),
        # Presence audit: does the strategy's mechanism exist in THIS code,
        # regardless of what the base carried. ``delivered`` (inside
        # ``mechanism``) answers "did the attempt ADD the mechanism" — the
        # right question for failure attribution, and False for a
        # precision-tuning commit whose base already had tensor cores.
        # Whether a COMMITTED kernel actually contains its claimed
        # mechanism is the audit question, and it needs the
        # base-independent view recorded alongside. A v3 witness spec is
        # re-evaluated with its any/all structure (an any-witness strategy
        # is present when one arm fires, matching how ``delivered`` was
        # decided — flattening the spec into a name list and requiring
        # every name contradicted a True delivery); the v2 fallback keeps
        # the old all() behaviour because a plain name list is an
        # exhaustive enumeration.
        "mechanism_present": (
        mechanism.presence_from_specs(
        specs,
        report.features,
        cand_counts or None,
        base_opcode_counts or None,
        )
        if specs is not None
        else (
        bool(report.expected)
        and all(report.features.get(name) for name in report.expected)
        if report.expected
        else None
        )
        ),
        "base_features": dict(base_features) if base_features else {},
        "cross_call_state": cross_call_state(code),
        # Source-diff mechanism review, present only when SASS could not
        # answer and the model was asked. ``verdict`` is IMPLEMENTED /
        # NOT_IMPLEMENTED / UNCLEAR; ``reason`` quotes the diff lines it
        # judged. Consumers treat it as a weaker tier of evidence than
        # the SASS witness (which stays in ``mechanism``).
        "source_review": source_review,
        "diff": diff,
        "profile_ok": profile is not None,
        "profile_path": profile_path,
        "profile_error": profile_error or None,
        "candidate_route": (profile or {}).get("route"),
        "candidate_kernels": list((profile or {}).get("ncu_kernels") or ()),
        "base_kernels": [str(k) for k in (base_kernels or ())],
        "kernel_ms": (profile or {}).get("kernel_ms"),
        "non_kernel_ms": (profile or {}).get("non_kernel_ms"),
        "non_kernel_share": (profile or {}).get("share"),
        "e2e_ms": e2e_ms,
        "speedup_vs_base": speedup,
        "speedup_vs_incumbent": speedup_vs_incumbent,
        "edit": edit,
        "expected_metrics": expected_metrics,
        "metric_deltas": deltas,
        "metric_table": metric_table,
        "attribution": {
        "status": verdict.status,
        "reason": verdict.reason,
        "moved": moved,
        },
        "status": verdict.status,
        }
    if node_id is not None:
        record["node_id"] = node_id
    if parent is not None:
        record["parent"] = parent
    artifacts.log_attempt(folder, record)
    logger.info(
        f"Step {step}: candidate observed strategy={strategy} "
        f"route={record['candidate_route']} "
        f"profile_ok={record['profile_ok']} "
        f"mechanism={report.delivered} e2e={e2e_ms:.6f} ms "
        f"({speedup:.3f}x vs base) status={verdict.status}"
        )
    return record
    # A source-diff mechanism review is worth one request only when the diff is
    # big enough to carry a mechanism and small enough to read. A diff beyond
    # the cap is judged unreadable for a single request; an identical or
    # comment-only diff needs no model to say NOT_IMPLEMENTED.
_SOURCE_REVIEW_MAX_DIFF_LINES = 400
_SOURCE_REVIEW_VERDICTS = ("IMPLEMENTED", "NOT_IMPLEMENTED", "UNCLEAR")
async def review_mechanism(
    *,
    chat: ChatModel,
    kb: KnowledgeBase,
    folder: Path,
    step: int,
    technique: str,
    diff_summary: dict,
    logger,
    ) -> Optional[dict]:
    """Source-diff mechanism review for techniques SASS cannot check.
    The deterministic witness map covers techniques whose mechanism has a
    distinctive opcode. For the rest (host-side APIs, launch shapes, pure
    schedule changes, address-arithmetic rewrites) the machine code cannot
    answer "was this strategy applied", so the model reads the unified
    diff against the base next to the strategy's implementation notes and
    answers IMPLEMENTED / NOT_IMPLEMENTED / UNCLEAR. The verdict never
    changes the commit decision; it fills the ``source_review`` field of
    the attribution record so unclassifiable attempts become attributable.
    Returns None when the review is not applicable or could not run;
    ``delivered`` then stays unknown, as before.
    """
    if not diff_summary or diff_summary.get("identical"):
        return None
    if diff_summary.get("only_comments"):
        return {
            "verdict": "NOT_IMPLEMENTED",
            "reason": "the diff contains only comment changes",
            }
    changed = diff_summary.get("added", 0) + diff_summary.get("removed", 0)
    if changed <= 0:
        return None
    doc = kb.strategy_doc(technique)
    combination = kb.combination_doc(technique) if doc is None else None
    if doc is None and combination is None:
        return None
    if doc is not None:
        strategy_text = "\n\n".join(
            doc.sections.get(name, "")
            for name in ("Principle", "Implementation Notes")
            if doc.sections.get(name)
            )
    else:
        strategy_text = (
            f"Members (in application order): {' -> '.join(combination.members)}\n\n"
            + "\n\n".join(
            (kb.strategy_doc(m).sections.get("Implementation Notes", "")
            if kb.strategy_doc(m) else "")
            for m in combination.members
            )
            )
    diff_path = Path(folder) / diff_summary.get("path", "")
    try:
        diff_text = diff_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning(
            f"Step {step}: source review unreadable diff "
            f"({type(exc).__name__}: {exc})."
            )
        return None
    if len(diff_text.splitlines()) > _SOURCE_REVIEW_MAX_DIFF_LINES:
        return {
            "verdict": "UNCLEAR",
            "reason": "the diff is too large to review in one pass",
            }
    prompt = build_mechanism_review_prompt(
        technique_name=technique,
        strategy_text=strategy_text,
        diff_text=diff_text,
        diff_stat=(
        f"+{diff_summary.get('added', 0)}/-"
        f"{diff_summary.get('removed', 0)} lines"
        + (f", APIs added: {', '.join(diff_summary['added_apis'])}"
        if diff_summary.get("added_apis") else "")
        + (f", APIs removed: {', '.join(diff_summary['removed_apis'])}"
        if diff_summary.get("removed_apis") else "")
        ),
        )
    try:
        text = await chat.complete(
            prompt.text, step=step, purpose="mechanism_review"
            )
    except Exception as exc:
        logger.warning(
            f"Step {step}: source review request failed "
            f"({type(exc).__name__}: {exc}); delivery stays unknown."
            )
        return None
    answer = (text or "").strip().upper()
    verdict = next(
        (v for v in _SOURCE_REVIEW_VERDICTS if answer.startswith(v)), ""
        )
    if not verdict:
        logger.warning(
            f"Step {step}: source review gave no verdict; delivery stays "
            "unknown."
            )
        return None
    reason = ""
    lines = (text or "").strip().splitlines()
    if len(lines) > 1:
        reason = " ".join(lines[1:]).strip()[:500]
    record = {"verdict": verdict, "reason": reason}
    if diff_summary.get("added_apis"):
        record["added_apis"] = list(diff_summary["added_apis"])
    logger.info(
        f"Step {step}: source review of {technique}: {verdict}"
        )
    return record
def attribution_of(record: dict) -> attribution.Attribution:
    """Rebuild the verdict stored in an observation record."""
    verdict = record.get("attribution") or {}
    return attribution.Attribution(
        status=verdict.get("status", "measured"),
        reason=verdict.get("reason", ""),
        moved=verdict.get("moved") or {},
        deltas=record.get("metric_deltas") or {},
        )
async def diagnose(
    *,
    kb: KnowledgeBase,
    chat: ChatModel,
    measurement: Measurement,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    logger,
    model: str = "",
    history: str = "",
    verification_warning: str = "",
    reference_text: str = "",
    shortlist: bool = False,
    stale_bottlenecks: frozenset = frozenset(),
    ) -> Diagnosis:
    """Ask the LLM for one bottleneck, with deterministic fallback.
    ``stale_bottlenecks`` names diagnoses that have been tried on this code
    version and produced nothing: every strategy under them was implemented
    or failed, and no candidate beat the incumbent. They stay in the menu —
    the evidence may still point at them — but they must not be selected
    again, because repeating them just repeats the same work. When the model
    picks one anyway, the best-ranked alternative that is not stale is used
    instead, so the step moves to a different angle rather than looping.
    ``verification_warning`` is prepended to the evidence shown to the model
    (empty when verification is sound); the Measurement object itself is not
    mutated. ``shortlist`` also asks for a confidence and ranked alternatives;
    they are otherwise empty.
    """
    evidence = _with_reference(
        _with_verification_warning(measurement.evidence, verification_warning),
        reference_text,
        )
    if measurement.route == Route.KERNEL and not (
        measurement.ncu_summary or ""
        ).strip():
        # A kernel route always carries NCU detail: measure_and_route raises
        # instead of building a kernel-route Measurement without it, so an
        # empty summary here means the Measurement was built wrongly (e.g. a
        # resumed state or a future route change) and must not be diagnosed
        # from silently.
        raise NcuError(
            "kernel-route measurement carries no NCU summary; refusing to "
            "diagnose from an empty profile"
            )
    if measurement.route == Route.LAUNCHER:
        prompt = build_launcher_prompt(
            kb,
            code=code,
            driver_code=driver_code,
            gpu_info=gpu_info,
            evidence=evidence,
            history=history,
            )
    else:
        operator_hint = operator_type_hint(driver_code)
        digest = ""
        if operator_hint:
            digest = digest_profile(
                measurement.ncu_summary or "",
                _driver_dtype(driver_code),
                operator_hint,
                ).render()
        prompt = build_bottleneck_prompt(
            kb,
            code=code,
            driver_code=driver_code,
            gpu_info=gpu_info,
            ncu_summary=measurement.ncu_summary,
            evidence=evidence,
            ncu_kernels=measurement.ncu_kernels,
            history=history,
            profiler_digest=digest,
            shortlist=shortlist,
            )
    candidates = kb.bottlenecks_for_route(measurement.route)
    names = [bottleneck.name for bottleneck in candidates]
    if not names:
        raise RuntimeError(f"no bottleneck candidates for route {measurement.route}")
    target_default = (
        measurement.ncu_kernels[0] if measurement.ncu_kernels else None
        )
    try:
        text = await chat.complete(
            prompt.text, step=step, purpose="diagnose" )
        _require_answer(text, "diagnosis")
    except Exception as exc:
        logger.warning(f"LLM bottleneck selection failed: {exc}")
        artifacts.log_error(
            folder,
            step=step,
            attempt=None,
            stage="diagnose_llm",
            error_kind="llm",
            error_type="LLM diagnosis request failed or returned no answer",
            raw_error=str(exc),
            report=extract_error_report(exc),
            )
        return Diagnosis(
            bottleneck=_first_fresh(names, stale_bottlenecks),
            route=measurement.route,
            reason=f"LLM diagnosis failed: {exc}",
            operator_type=None,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
            target_kernel=target_default,
            fallback=EMPTY_RESPONSE_FALLBACK,
            )
    selected = parse_field(text, "SELECTED_BOTTLENECK") or parse_field(
        text, "BOTTLENECK"
        )
    operator_type = parse_operator_type(text)
    reason = parse_field(text, "REASON") or ""
    target_raw = parse_field(text, "TARGET_KERNEL")
    target_kernel = target_default
    if measurement.ncu_kernels:
        matched_target = match_name(
            list(measurement.ncu_kernels), target_raw
            ) or match_name(
            list(measurement.ncu_kernels),
            clean_kernel_name(target_raw or ""),
            )
        if matched_target is not None:
            target_kernel = matched_target
        elif target_raw:
            logger.warning(
                f"LLM target kernel {target_raw!r} is not in "
                f"{measurement.ncu_kernels!r}; using {target_default!r}"
                )
    proposed = (parse_field(text, "PROPOSED_BOTTLENECK") or "").strip()
    if proposed:
        artifacts.save_proposal(
            folder,
            "bottlenecks",
            {
            "name": proposed,
            "reason": parse_field(text, "PROPOSAL_REASON") or reason,
            "route": measurement.route.value,
            "evidence": measurement.evidence,
            "code_head": code[:4000],
            },
            model,
            )
        logger.info(
            f"Saved proposed bottleneck: {proposed} "
            "(recorded only; not used in this run)"
            )
    if (
        measurement.route == Route.LAUNCHER
        and selected
        and _normalize_token(selected)
        in ("nolauncherbottleneck", "nolauncherfix", "nolauncher")
        ):
        return Diagnosis(
            bottleneck=NO_LAUNCHER_BOTTLENECK,
            route=measurement.route,
            reason=reason or "No launcher-side bottleneck applies.",
            operator_type=operator_type,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
            )
    matched = match_name(names, selected)
    alternatives = (
        parse_alternatives(text, names, matched) if shortlist and matched else ()
        )
    if matched and matched in stale_bottlenecks:
        # The model went back to a diagnosis this version already worked
        # through. Take its own next-ranked choice instead of repeating the
        # step; only fall back to the stale one when it ranked nothing else.
        fresh = next(
            (
            alternative.bottleneck
            for alternative in alternatives
            if alternative.bottleneck not in stale_bottlenecks
            ),
            None,
            )
        if fresh is None:
            fresh = _first_fresh(
                [name for name in names if name != matched], stale_bottlenecks
                )
        logger.info(
            f"Step {step}: diagnosis {matched} was already exhausted on this "
            f"code version; using {fresh} instead "
            f"({len(stale_bottlenecks)} stale: {sorted(stale_bottlenecks)})"
            )
        return Diagnosis(
            bottleneck=fresh,
            route=measurement.route,
            reason=(
            f"{reason} (moved off {matched}: that diagnosis was already "
            "worked through on this code version without a faster "
            "kernel)"
            ).strip(),
            operator_type=operator_type,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
            target_kernel=target_kernel,
            confidence="",
            alternatives=(),
            )
    if matched:
        return Diagnosis(
            bottleneck=matched,
            route=measurement.route,
            reason=reason,
            operator_type=operator_type,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
            target_kernel=target_kernel,
            confidence=(
            parse_confidence(parse_field(text, "CONFIDENCE"))
            if shortlist
            else ""
            ),
            alternatives=alternatives,
            )
    _log_unparsed(
        folder,
        step=step,
        stage="diagnose_llm",
        purpose="diagnosis",
        text=text,
        )
    fallback_name = _first_fresh(names, stale_bottlenecks)
    logger.warning(
        f"LLM bottleneck {selected!r} is missing or not in the routed menu; "
        f"using {fallback_name}"
        )
    return Diagnosis(
        bottleneck=fallback_name,
        route=measurement.route,
        reason=reason,
        operator_type=operator_type,
        evidence=measurement.evidence,
        ncu_summary=measurement.ncu_summary,
        target_kernel=target_kernel,
        fallback=UNPARSED_FALLBACK,
        )
async def choose_technique(
    *,
    kb: KnowledgeBase,
    chat: ChatModel,
    diagnosis: Diagnosis,
    measurement: Measurement,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    logger,
    model: str = "",
    previous_technique: str = "",
    gpu_sm: str = "",
    history=None,
    tried_on_version=(),
    verification_warning: str = "",
    failure_notes: str = "",
    reference_text: str = "",
    exhausted: Optional[dict] = None,
    diagnosis_reason: str = "",
    confidence: str = "",
    alternatives=(),
    exhausted_fallback: bool = False,
    p1_stale_steps: int = 0,
    ) -> Optional[TechniqueChoice]:
    """Pick one technique or combination.
    None means no entry under this bottleneck survives the GPU filter.
    ``history`` and ``tried_on_version`` are usage statistics passed to the
    prompt as soft guidance; no entry is filtered for having been tried.
    ``exhausted`` maps entry names to how often they were implemented on the
    current version without a faster version; those entries are left out of
    the menu unless nothing else remains. When every entry is exhausted,
    ``exhausted_fallback`` returns None instead of re-offering the full menu,
    so the caller can try a shortlisted alternative diagnosis.
    ``diagnosis_reason``, ``confidence`` and ``alternatives`` explain the
    diagnosis ranking; they do not change the menu.
    """
    evidence = _with_reference(
        _with_verification_warning(measurement.evidence, verification_warning),
        reference_text,
        )
    info = kb.bottleneck(diagnosis.bottleneck)
    operator_type = ""
    if getattr(config, "OPERATOR_TYPE_FILTER", False):
        operator_type = (
            operator_type_hint(driver_code)
            or diagnosis.operator_type
            or ""
            )
    techniques, combinations = menu_entries(
        kb, info.name, gpu_sm, operator_type=operator_type
        )
    if not techniques and not combinations:
        return None
    if getattr(config, "SEARCH_PRIORITY_CLASSES", False):
        techniques, combinations = priority_menu_entries(
            kb,
            techniques,
            combinations,
            bottleneck_name=diagnosis.bottleneck,
            ncu_summary=measurement.ncu_summary,
            p1_stale_steps=p1_stale_steps,
        )
        if not techniques and not combinations:
            return None
    if getattr(config, "SEARCH_GEMM_UPLIFT", False):
        techniques, combinations = gemm_uplift_entries(
            kb,
            techniques,
            combinations,
            operator_type=operator_type_hint(driver_code),
            diagnosis_bottleneck=diagnosis.bottleneck,
        )
    not_offered = ""
    if exhausted:
        remaining = (
            [t for t in techniques if t.name not in exhausted],
            [c for c in combinations if c.name not in exhausted],
            )
        if remaining[0] or remaining[1]:
            techniques, combinations = remaining
            not_offered = render_not_offered(exhausted, history)
        elif exhausted_fallback:
            # Every entry under this diagnosis has failed too often. Let the
            # caller try a shortlisted alternative instead of the full menu.
            return None
    prompt = build_technique_prompt(
        kb,
        bottleneck=info.name,
        operator_type=diagnosis.operator_type or "other",
        code=code,
        driver_code=driver_code,
        gpu_info=gpu_info,
        ncu_summary=measurement.ncu_summary,
        evidence=evidence,
        target_kernel=diagnosis.target_kernel or "",
        previous_technique=previous_technique,
        history=history,
        tried_on_version=tried_on_version,
        techniques=techniques,
        combinations=combinations,
        failure_notes=failure_notes,
        not_offered=not_offered,
        diagnosis_reason=diagnosis_reason,
        confidence=confidence,
        alternatives=alternatives,
        remaining_room=attribution.headroom_reason(
        attribution.binding_saturation(measurement.ncu_summary)
        ),
        )
    fallback = ""
    try:
        text = await chat.complete(
            prompt.text, step=step, purpose="technique" )
        _require_answer(text, "technique")
    except Exception as exc:
        logger.warning(f"LLM technique selection failed: {exc}")
        artifacts.log_error(
            folder,
            step=step,
            attempt=None,
            stage="technique_llm",
            error_kind="llm",
            error_type="LLM technique request failed or returned no answer",
            raw_error=str(exc),
            report=extract_error_report(exc),
            )
        text = ""
        fallback = EMPTY_RESPONSE_FALLBACK
    reason = parse_field(text, "REASON") or ""
    selected = parse_field(text, "SELECTED_OPTIMIZATION")
    proposed = (parse_field(text, "PROPOSED_STRATEGY") or "").strip()
    if proposed:
        description = (
            parse_field(text, "PROPOSED_STRATEGY_DESCRIPTION")
            or f"Apply the proposed strategy '{proposed}'."
            )
        artifacts.save_proposal(
            folder,
            "strategies",
            {
            "name": proposed,
            "description": description,
            "bottleneck": diagnosis.bottleneck,
            "route": diagnosis.route.value,
            "evidence": measurement.evidence,
            "code_head": code[:4000],
            },
            model,
            )
        logger.info(
            f"Saved proposed strategy: {proposed} "
            "(recorded only; not used in this run)"
            )
    matched = match_name([technique.name for technique in techniques], selected)
    if matched:
        description = next(
            t.description for t in techniques if t.name == matched
            )
        doc = kb.strategy_doc(matched)
        return TechniqueChoice(
            name=matched,
            kind="single",
            reason=reason,
            generation_excerpt=(
            doc.generation_excerpt if doc else description
            ),
            fallback=fallback,
            )
    combination_name = match_name(
        [combination.name for combination in combinations], selected
        )
    if combination_name:
        doc = kb.combination_doc(combination_name)
        return TechniqueChoice(
            name=combination_name,
            kind="combination",
            reason=reason,
            generation_excerpt=(
            doc.generation_excerpt if doc else ""
            ),
            fallback=fallback,
            )
    if not fallback:
        _log_unparsed(
            folder,
            step=step,
            stage="technique_llm",
            purpose="technique",
            text=text,
            )
        fallback = UNPARSED_FALLBACK
    logger.warning(
        f"LLM selected unknown or repeated technique {selected!r}; "
        "using deterministic fallback"
        )
    def never_tried(name: str) -> bool:
        # ``history`` is a dict of dict records (agent._attempt_record);
        # the tuple default is gone but stays tolerated for old callers.
        record = (history or {}).get(name)
        if isinstance(record, dict):
            return not record.get("attempts")
        if isinstance(record, tuple):
            return not record[:2]
        return True
    pool = [
        (t.name, "single", kb.strategy_doc(t.name)) for t in techniques
        ] + [
        (c.name, "combination", kb.combination_doc(c.name))
        for c in combinations
        ]
    pool.sort(key=lambda item: (not never_tried(item[0]), item[1] != "single"))
    name, kind, doc = pool[0]
    fallback_desc = next(
        (t.description for t in techniques if t.name == name), ""
        )
    return TechniqueChoice(
        name=name,
        kind=kind,
        reason=reason,
        generation_excerpt=(doc.generation_excerpt if doc else fallback_desc),
        fallback=fallback,
        )
async def generate(
    *,
    kb: KnowledgeBase,
    chat: ChatModel,
    diagnosis: Diagnosis,
    measurement: Measurement,
    choice: TechniqueChoice,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    logger,
    commit_rule: str = "",
    verification_warning: str = "",
    attempt_context: str = "",
    attempt_diff: str = "",
    attempt_close: Optional[bool] = None,
    continuation_analysis: str = "",
    reference_text: str = "",
    failure_notes: str = "",
    large_step: bool = False,
    sample_index: int = 0,
    sample_count: int = 1,
    ) -> str:
    """Generate one candidate; one format retry is not a repair attempt."""
    prompt = build_generation_prompt(
        kb,
        bottleneck=diagnosis.bottleneck,
        route=diagnosis.route.value,
        evidence=_with_reference(
        _with_verification_warning(diagnosis.evidence, verification_warning),
        reference_text,
        ),
        technique_name=choice.name,
        generation_excerpt=choice.generation_excerpt,
        code=code,
        driver_code=driver_code,
        gpu_info=gpu_info,
        ncu_summary=measurement.ncu_summary,
        target_kernel=diagnosis.target_kernel or "",
        diagnosis_reason=diagnosis.reason,
        selection_reason=choice.reason,
        commit_rule=commit_rule,
        attempt_context=attempt_context,
        attempt_diff=attempt_diff,
        attempt_close=attempt_close,
        continuation_analysis=continuation_analysis,
        failure_notes=failure_notes,
        large_step=large_step,
        sample_index=sample_index,
        sample_count=sample_count,
        )
    text = await chat.complete(
        prompt.text,
        step=step,
        purpose="generate",
        attempt=(sample_index or None),
        )
    _require_answer(text, "generation")
    try:
        return parse_code_fence(text)
    except ParseError as exc:
        format_issue = str(exc)
        logger.warning(
            "Generation response failed the code-block format check; "
            "sending one format retry"
            )
    reformat = build_reformat_prompt(
        code="" if large_step else code,
        previous_response=text,
        technique_name=choice.name,
        target_kernel=diagnosis.target_kernel or "",
        driver_code=driver_code,
        format_issue=format_issue,
        )
    text = await chat.complete(
        reformat.text,
        step=step,
        purpose="reformat",
        format_issue=format_issue,
        attempt=(sample_index or None),
        )
    _require_answer(text, "reformat")
    try:
        return parse_code_fence(text)
    except ParseError as exc:
        raise FeedbackError(str(exc)) from exc
async def repair_until_valid(
    *,
    evaluator: KernelEvaluator,
    chat: ChatModel,
    kb: KnowledgeBase,
    driver_path: Path,
    gpu_sm: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    bottleneck,
    technique,
    logger,
    route: str = "",
    target_kernel: str = "",
    max_attempts: int = MAX_FIX_ATTEMPTS,
    precheck_issue: str = "",
    ) -> Validation:
    """Lint + compile + run + numerics + stability, repairing on failure.
    ``precheck_issue`` is a deterministic pre-compile finding (the
    anti-cheat guard). It is treated as attempt 1's failure so one repair
    request is made with that exact reason; no separate LLM round is added.
    Every attempt is also re-scanned by the C14 guard, because a repair may
    reintroduce a forbidden library that the initial generation did not use.
    A report identical to the previous attempt's means the repair changed
    nothing observable; after ``REPEAT_ERROR_LIMIT`` such repeats the loop
    stops instead of spending the rest of the budget on the same defect.
    """
    first_error = ""
    last_report = None
    repeats = 0
    for attempt in range(1, max_attempts + 1):
        current = artifacts.write_current(folder, code)
        issue = precheck_issue if attempt == 1 else ""
        if not issue:
            issue = cheating_guard.check(code) or ""
        failed_stage = "anti_cheat" if issue else "contract"
        try:
            if issue:
                error = CompileError(issue)
                error.reason = "anti_cheat"
                raise error
            narrow = narrow_float_tokens(code, driver_code)
            if narrow:
                dtype = harness_float_dtype(driver_code) or "wider-float"
                raise ContractError(
                    f"The harness dtype is {dtype}, but the kernel uses "
                    "narrower floating-point constructs: "
                    + ", ".join(narrow)
                    + f". A {dtype} operator must be correct for every "
                    "finite input; fp16/fp8 have a narrower exponent range, "
                    "bf16 keeps fp32's exponent but only 7 mantissa bits, "
                    "and all of them are exponent-unsafe for fp64. Keep the "
                    "harness dtype; a TF32-based fp32 path is allowed only "
                    "if it meets the harness tolerance over the full value "
                    "range."
                    )
            failed_stage = "lint"
            lint_start = time.monotonic()
            try:
                lint_outcome = await lint_with_mechanical_fixes(
                    driver_path=driver_path,
                    path=current,
                    code=code,
                    gpu_sm=gpu_sm,
                    job_name=f"{current} (lint)",
                    folder=folder,
                    lint=lint_cu,
                    )
            except Exception as exc:
                artifacts.log_check(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="lint",
                    success=False,
                    elapsed_s=time.monotonic() - lint_start,
                    error_type=classify_failure(exc).value,
                    )
                raise
            # /lint is advisory (front-end only, no ptxas): mechanical fixes
            # are deterministic and a still-failing lint is passed through to
            # /compile, whose diagnostics are authoritative. It never triggers
            # an LLM repair.
            code = lint_outcome.code
            current = lint_outcome.path
            artifacts.log_check(
                folder,
                step=step,
                attempt=attempt,
                stage="lint",
                success=True,
                elapsed_s=time.monotonic() - lint_start,
                error_type=None if lint_outcome.passed else "lint-advisory",
                )
            if lint_outcome.fixes:
                logger.info(
                    f"Step {step}: applied deterministic lint fixes: "
                    + ", ".join(lint_outcome.fixes)
                    )
            if not lint_outcome.passed:
                logger.warning(
                    f"Step {step}: lint still rejects the candidate after "
                    f"{len(lint_outcome.fixes)} mechanical fix(es); passing "
                    "it through to /compile for the authoritative error: "
                    f"{lint_outcome.report[:300]}"
                    )
            failed_stage = "evaluate"
            evaluate_start = time.monotonic()
            try:
                binary_path = await evaluator.compile_and_validate(current)
            except Exception as exc:
                artifacts.log_check(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="evaluate",
                    success=False,
                    elapsed_s=time.monotonic() - evaluate_start,
                    error_type=classify_failure(exc).value,
                    )
                raise
            artifacts.log_check(
                folder,
                step=step,
                attempt=attempt,
                stage="evaluate",
                success=True,
                elapsed_s=time.monotonic() - evaluate_start,
                )
            return Validation(
                code=code,
                binary_path=Path(binary_path),
                e2e_ms=getattr(evaluator, "last_e2e_ms", 0.0),
                attempt=attempt,
                first_error=first_error,
                )
        except Exception as exc:
            report = extract_error_report(exc)
            error_type = classify_error(exc)
            failure_kind = classify_failure(exc)
            first_error = first_error or f"{failure_kind.value}: {report[:300]}"
            repeats = repeats + 1 if report == last_report else 0
            last_report = report
            # Per-attempt detail goes to error_events.jsonl only. The step
            # writes one row of its own once it knows how it ended, so a
            # repair that takes six attempts still leaves one line.
            artifacts.log_error(
                folder,
                step=step,
                attempt=attempt,
                stage=failed_stage,
                error_kind=failure_kind.value,
                error_type=error_type,
                raw_error=str(exc),
                report=report,
                code=code,
                reason=getattr(exc, "reason", None),
                full_error=getattr(exc, "full_message", None),
                )
            if failure_kind == FailureKind.LINT:
                # Safety net: /lint is handled before evaluation and is
                # advisory only. A LintError reaching the repair loop is a
                # bug; it must never buy an LLM call.
                logger.error(
                    f"Step {step}: unexpected LintError escaped the advisory "
                    "lint stage; not requesting a repair."
                    )
                tag_repair_stop(exc, attempt, "lint-advisory")
                raise
            if isinstance(exc, NetworkError) or getattr(
                exc, "kb_stop", ""
                ) == "network-error":
                # The service was never reached: no code was judged, so this
                # must not consume a repair attempt or ask the model to fix a
                # syntax error that was never reported.
                logger.warning(
                    f"Step {step}: lint/compile service failed before judging "
                    f"the candidate (reason={getattr(exc, 'reason', 'connection')}); "
                    "abandoning this step without a repair request."
                    )
                tag_repair_stop(exc, attempt, "network-error")
                raise
            if attempt >= max_attempts:
                tag_repair_stop(exc, attempt, "budget")
                raise
            if repeats >= REPEAT_ERROR_LIMIT:
                logger.warning(
                    f"Step {step}: the same error repeated {repeats + 1} "
                    "times; abandoning this candidate."
                    )
                tag_repair_stop(exc, attempt, "repeated-error")
                raise
            logger.warning(
                f"Step {step}: "
                + (
                "anti-cheat: "
                if failed_stage == "anti_cheat"
                else ""
                )
                + f"validation failed ({error_type}); "
                f"requesting repair: {report}"
                )
            pitfalls = kb.match_pitfall(report, kind=failure_kind)
            guidance = repair_guidance(
                error_type, attempt, code, report
                )
            # One repair request per failed attempt, for every failure
            # kind: the rule pass has already classified the error, cut a
            # bounded report and matched pitfalls into the prompt, so no
            # separate no-code diagnosis round is spent. A compile error
            # names its own lines; the numerics diagnostics already
            # localize the first mismatch.
            prompt = build_repair_prompt(
                error_type=error_type,
                error_report=report,
                code=code,
                driver_code=driver_code,
                gpu_info=gpu_info,
                attempt=attempt,
                defect_guidance=guidance,
                error_kind=failure_kind.value,
                pitfalls=pitfalls,
                max_attempts=max(1, max_attempts - 1),
                route=route,
                target_kernel=target_kernel,
                )
            try:
                text = await chat.complete(
                    prompt.text,
                    step=step,
                    purpose="repair",
                    attempt=attempt,
                    )
            except Exception as repair_exc:
                artifacts.log_error(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="repair_llm",
                    error_kind="llm",
                    error_type="LLM repair request failed",
                    raw_error=str(repair_exc),
                    report=extract_error_report(repair_exc),
                    code=code,
                    full_error=getattr(repair_exc, "full_message", None),
                    )
                tag_repair_stop(repair_exc, attempt, "llm-error")
                raise
            try:
                # A repair may legitimately return only the changed region;
                # the harness rejects a missing entry point at compile time.
                code = parse_code_fence(text, require_entry=False)
            except ParseError as parse_exc:
                artifacts.log_error(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="repair_parse",
                    error_kind="llm",
                    error_type="LLM repair response missing code block",
                    raw_error=text,
                    report=str(parse_exc),
                    code=code,
                    )
                reformat = build_reformat_prompt(
                    code=code,
                    previous_response=text,
                    technique_name=technique,
                    target_kernel=target_kernel,
                    driver_code=driver_code,
                    format_issue=str(parse_exc),
                    )
                text = await chat.complete(
                    reformat.text,
                    step=step,
                    purpose="reformat",
                    attempt=attempt,
                    format_issue=str(parse_exc),
                    )
                try:
                    code = parse_code_fence(text, require_entry=False)
                except ParseError as retry_exc:
                    artifacts.log_error(
                        folder,
                        step=step,
                        attempt=attempt,
                        stage="repair_parse_retry",
                        error_kind="llm",
                        error_type=(
                        "LLM repair response missing code block after "
                        "one format retry"
                        ),
                        raw_error=text,
                        report=str(retry_exc),
                        code=code,
                        )
                    error = FeedbackError(str(retry_exc))
                    tag_repair_stop(error, attempt, "parse-error")
                    raise error from retry_exc
    raise RuntimeError("unreachable")
