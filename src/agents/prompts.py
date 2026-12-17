"""Prompt construction for the five single-shape requests.

Every builder returns a ``Prompt`` with named sections. The injection table
below is the structural contract: generation never receives pitfalls;
repair never receives strategy text, diagnosis, NCU, history, or anti-cheat
constraints. Menus are rendered here, not in the knowledge layer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

from .code_block import CODE_BLOCK_MARKER, code_block_rule
from .knowledge import (
    Bottleneck,
    KnowledgeBase,
    Route,
)

__all__ = [
    "PromptSection",
    "Prompt",
    "InjectionPolicy",
    "POLICIES",
    "build_bottleneck_prompt",
    "build_launcher_prompt",
    "build_technique_prompt",
    "build_generation_prompt",
    "build_repair_prompt",
    "build_reformat_prompt",
    "build_continuation_prompt",
    "build_commit_audit_prompt",
    "build_mechanism_review_prompt",
    "_clip_code",
    "_profile_without_advice",
    "render_bottleneck_menu",
    "render_strategy_menu",
    "render_combination_menu",
    "render_strong_signatures",
    "render_not_offered",
    "extract_harness_contract",
    "extract_host_launch_function",
]

# Shared by the generation, repair and reformat prompts. Keep all three
# copies identical so the model sees one contract.
FORBIDDEN_LIBRARIES = (
    "- CUTLASS and CuTe are forbidden: using them counts as cheating.\n"
    "- Do NOT call cuBLAS, cuDNN, cuSPARSE, cuFFT, CUTLASS/CuTe, CUB, "
    "Thrust, NCCL.\n"
    "- Write plain CUDA C++ (or PTX) yourself."
)


@dataclass(frozen=True)
class PromptSection:
    name: str
    text: str


@dataclass(frozen=True)
class Prompt:
    name: str
    sections: tuple[PromptSection, ...]
    text: str
    char_count: int


@dataclass(frozen=True)
class InjectionPolicy:
    strategy: Literal["none", "selection", "generation"]
    include_ncu: bool
    include_cheating: bool
    include_pitfalls: bool
    include_repair_contract: bool


POLICIES = {
    "bottleneck_kernel": InjectionPolicy(
        "none", True, False, False, False
    ),
    "bottleneck_launcher": InjectionPolicy(
        "none", False, False, False, False
    ),
    "technique": InjectionPolicy("selection", True, False, False, False),
    "generation": InjectionPolicy("generation", True, True, False, False),
    "repair": InjectionPolicy("none", False, False, True, True),
    "reformat": InjectionPolicy("none", False, False, False, False),
    # A performance edit sees the measured evidence and the strategy's
    # anti-cheat record, but no strategy text: the kernel already applies it.
    "perf_repair": InjectionPolicy("none", True, True, False, True),
}


def _section(name: str, text: str) -> PromptSection | None:
    text = (text or "").strip()
    return PromptSection(name, text) if text else None


def _make_prompt(name: str, sections) -> Prompt:
    kept = tuple(section for section in sections if section is not None)
    text = "\n\n".join(f"{section.name}:\n{section.text}" for section in kept)
    return Prompt(name=name, sections=kept, text=text, char_count=len(text))


def _indent(text: str, spaces: int = 6) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line.strip() else line for line in text.splitlines())


# ---------------------------------------------------------------------------
# Menu and measured-stat rendering
# ---------------------------------------------------------------------------
_DIAGNOSIS_HEADINGS = {
    "code": (
        "CODE-REVIEW CATEGORIES (decide from the source; NCU is not required):"
    ),
    "code+ncu": (
        "CODE + NCU CATEGORIES (cite the source pattern and the specific NCU "
        "metric):"
    ),
    "ncu": (
        "NCU-REQUIRED CATEGORIES (quote the specific metrics; do not select "
        "these when the NCU profile is empty or does not show them):"
    ),
}


def _render_bottleneck_lines(bottlenecks) -> list[str]:
    lines = []
    for bottleneck in bottlenecks:
        lines.append(f"- {bottleneck.name}: {bottleneck.definition}")
        if bottleneck.profiler_signals:
            lines.append(
                "  profiler signals / code evidence: "
                f"{bottleneck.profiler_signals}"
            )
    return lines


def render_bottleneck_menu(
    kb: KnowledgeBase, route: Route | str, exclude=()
) -> str:
    route = Route(route)
    bottlenecks = list(kb.bottlenecks_for_route(route))
    excluded = set(exclude or ())
    if excluded:
        filtered = [b for b in bottlenecks if b.name not in excluded]
        if filtered:
            bottlenecks = filtered
    if route == Route.LAUNCHER:
        lines = ["LAUNCHER-SIDE CATEGORIES (host-side call path):"]
        lines.extend(_render_bottleneck_lines(bottlenecks))
        return "\n".join(lines)

    groups: dict[str, list[Bottleneck]] = {}
    for bottleneck in bottlenecks:
        groups.setdefault(bottleneck.diagnosis_method, []).append(bottleneck)
    order = [m for m in ("code", "code+ncu", "ncu") if m in groups]
    order += sorted(m for m in groups if m not in _DIAGNOSIS_HEADINGS)
    sections = []
    for method in order:
        heading = _DIAGNOSIS_HEADINGS.get(
            method, f"{method.upper()} CATEGORIES (method: {method}):"
        )
        sections.append(
            heading + "\n" + "\n".join(_render_bottleneck_lines(groups[method]))
        )
    return "\n\n".join(sections)


def _short_strategy_excerpt(doc) -> str:
    """Selection-stage summary: Overview + full Applicable Scenarios."""
    if doc is None:
        return ""
    parts = []
    overview = (doc.sections.get("Overview") or "").strip()
    applicable = (doc.sections.get("Applicable Scenarios") or "").strip()
    if overview:
        parts.append(overview)
    if applicable:
        parts.append("Applicable Scenarios:\n" + applicable)
    return "\n".join(parts).strip()


def _short_combination_excerpt(doc) -> str:
    """Selection-stage summary: Overview without its members line, plus scenarios."""
    if doc is None:
        return ""
    overview_lines = [
        line
        for line in (doc.sections.get("Overview") or "").splitlines()
        if "members (in application order)" not in line.lower()
    ]
    overview = "\n".join(overview_lines).strip()
    applicable = (doc.sections.get("Applicable Scenarios") or "").strip()
    parts = []
    if overview:
        parts.append(overview)
    if applicable:
        parts.append("Applicable Scenarios:\n" + applicable)
    return "\n".join(parts).strip()


def _version_status(name: str, tried_on_version) -> str:
    if name in set(tried_on_version or ()):
        return "tried on this code version"
    return "not tried on this code version"


def render_history_line(history, name: str, tried_on_version=()) -> str:
    """One cross-version record line for one menu entry.

    ``history`` maps a technique name to its attempt record: attempts,
    commits, best/last speedup and step. A technique with no measured
    success renders "no measurement yet"; the version marker still says
    whether it was tried on the CURRENT code.
    """
    record = (history or {}).get(name)
    if not isinstance(record, dict):
        record = {}
    best = record.get("best_speedup")
    if best is None:
        base = f"{name}: no measurement yet"
    else:
        last = record.get("last_speedup")
        last_text = f"{last:.3f}x" if last is not None else "n/a"
        base = (
            f"{name}: best {best:.3f}x (step {record.get('best_step')}) "
            f"over {record.get('attempts', 0)} attempts, "
            f"{record.get('commits', 0)} commits, last {last_text}"
        )
    return f"{base}; {_version_status(name, tried_on_version)}"


def render_not_offered(exhausted, history) -> str:
    """Entries left out because they keep failing without a commit."""
    lines = []
    for name, attempts in sorted(exhausted.items()):
        record = (history or {}).get(name) or {}
        best = record.get("best_speedup")
        result = f", best {best:.3f}x" if best is not None else ""
        lines.append(
            f"- {name}: {attempts} validated attempts without a commit{result}"
        )
    return "\n".join(lines)


def render_history(history, candidates, tried_on_version=()) -> str:
    """One line per current-menu technique, capped at 12 rows."""
    if not history and not tried_on_version:
        return ""
    names = list(candidates)
    lines = [
        render_history_line(history, name, tried_on_version)
        for name in names[:12]
    ]
    if len(names) > 12:
        lines.append(f"+{len(names) - 12} more")
    return "\n".join(lines)


def render_strategy_menu(kb: KnowledgeBase, techniques) -> str:
    """Render the given technique entries (already screened by the caller)."""
    lines = []
    for technique in techniques:
        lines.append(f"  - {technique.name}: {technique.description}")
        doc = kb.strategy_doc(technique.name)
        short = _short_strategy_excerpt(doc)
        if short:
            lines.append("    Applicability:")
            lines.append(_indent(short))
    return "\n".join(lines)


def render_combination_menu(combinations) -> str:
    """Render the given combination recipes (already screened by the caller)."""
    lines = []
    for combination in combinations:
        lines.append(
            f"  - {combination.name}: "
            f"{' -> '.join(combination.members)}"
        )
        short = _short_combination_excerpt(combination)
        if short:
            lines.append("    Applicability:")
            lines.append(_indent(short))
    return "\n".join(lines)


def render_strong_signatures(kb: KnowledgeBase) -> str:
    """Compact historical NCU signatures with the mechanism/threshold note."""
    rules = kb.bind_rules()
    if not rules:
        return ""
    lines = [
        "STRONG SIGNATURES (check before the category menu):",
        "  source: historical company experiments on H100/sm_90a. Use these "
        "rules as priors, weighing their two parts differently:",
        "  - The mechanism behind a rule follows from the memory hierarchy "
        "and transfers across GPUs. For example, a kernel already saturating "
        "DRAM cannot gain much from more compute, whatever the card; treat "
        "the mechanism as strong.",
        "  - The numeric threshold was calibrated on H100. The "
        "direction usually carries over, but near the boundary re-verify "
        "against this target's own measured ratios before treating the "
        "signature as decisive.",
    ]
    for rule in rules:
        lines.append(
            f"- {rule.rule}: IF {rule.threshold} THEN {rule.verdict}."
        )
    return "\n".join(lines)


_LAUNCH_DECL_RE = re.compile(
    r"void\s+launch_gpu_implementation\s*\([^;]*?\)\s*;", re.S
)
_DTYPE_RE = re.compile(r"\b(?:torch|at)::(k[A-Za-z0-9_]+)")
_CONST_STMT_RE = re.compile(
    r"(?m)^\s*(?:const\s+)?(?:constexpr\s+)?"
    r"(?:int|int64_t|size_t|unsigned|std::size_t)\s+(?P<name>\w+)\s*="
    r"\s*[^;]+;"
)
_REFERENCE_RE = re.compile(
    r"\b(?:torch|at)::(?:matmul|mm|bmm|add|sub|mul|div|softmax|"
    r"log_softmax|relu|sigmoid|tanh|norm|sum|mean|transpose|permute|"
    r"conv1d|conv2d|conv3d|conv_transpose\w*|conv\w*_transpose\w*|"
    r"max_pool\w*|avg_pool\w*|layer_norm)\b"
)
_REFERENCE_LHS_RE = re.compile(
    r"^\s*(?:auto\s+)?(?:torch::Tensor\s+|at::Tensor\s+)?"
    r"(?:ref|expected)\s*="
)
_CONSTRUCTION_RE = re.compile(r"^\s*auto\s+(?P<name>\w+)\s*=\s*(?P<rhs>.*);\s*$")
_CONSTRUCTION_RHS_RE = re.compile(
    r"\b(?:input\s*\(|kb_randn\s*\(|kb_rand\s*\(|"
    r"torch::randn\s*\(|torch::rand\s*\(|"
    r"torch::empty\w*|torch::zeros\w*|torch::ones\w*)"
)
_TOLERANCE_NUMERIC_RE = re.compile(
    r"^\s*constexpr\s+(?:float|double)\s+(?:kTol|tol)\s*=\s*[^;]+;"
)
_TOLERANCE_RE = re.compile(r"\b(?:allclose|rtol|atol|maxdiff|tolerance)\b", re.I)
_OUTPUT_ALLOC_RE = re.compile(r"\b(?:zeros_like|empty_like|torch::zeros|torch::empty)\b")
_LAUNCH_CALL_RE = re.compile(r"\blaunch_gpu_implementation\s*\(")


def _contract_lines(lines, limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        line = line.strip()
        if not line or line in seen:
            continue
        if line.startswith(("#include", "using namespace", "//")):
            continue
        seen.add(line)
        out.append(line[:300])
        if len(out) >= limit:
            break
    return out


def _bullet_block(lines: list[str]) -> str:
    return "\n".join(f"  - {line}" for line in lines)


def _function_body(text: str, name: str) -> str:
    """Body of the first definition of ``name(...) { ... }`` in *text*.

    Prefer a return type before the name so ``verify(...)`` calls in
    ``main``/``if`` conditions are not mistaken for the definition.
    """
    pattern = re.compile(
        rf"(?<![\w.])(?:bool|void|double|float|int|auto|[\w:<>]+)\s+"
        rf"{re.escape(name)}\s*\("
    )
    for match in pattern.finditer(text):
        if re.match(
            r"\s*(?:return|if|while|for|switch|else|do|case)\b",
            match.group(0),
        ):
            continue
        close = _scan_balanced(text, match.end() - 1, "(", ")")
        if close < 0:
            continue
        brace = text.find("{", close)
        if brace < 0:
            continue
        between = text[close + 1 : brace].strip()
        if between and not re.fullmatch(
            r"(?:const|noexcept|override|final|\s)*", between
        ):
            continue
        end = _scan_balanced(text, brace, "{", "}")
        if end > 0:
            return text[brace + 1 : end]
    return ""


def _distinct_launch_calls(text: str) -> set:
    """Distinct launch statements in *text* (whitespace-normalized)."""
    calls = set()
    for match in _LAUNCH_CALL_RE.finditer(text):
        start = match.start()
        close = _scan_balanced(text, match.end() - 1, "(", ")")
        if close < 0:
            continue
        statement = re.sub(r"\s+", " ", text[start : close + 1]).strip()
        calls.add(statement)
    return calls


def extract_harness_contract(driver_code: str) -> str:
    """Extract the kernel-relevant contract from driver.cpp.

    The full driver is deliberately not embedded in prompts: it contains
    random input generation, reference scaffolding, validation printing, and
    benchmark code that are not part of the kernel contract.
    """
    text = driver_code or ""
    lines = [line.strip() for line in text.splitlines()]

    entry_match = _LAUNCH_DECL_RE.search(text)
    entry = (
        re.sub(r"\s+", " ", entry_match.group(0)).strip()
        if entry_match
        else "not found"
    )

    dtypes = []
    for name in _DTYPE_RE.findall(text):
        if (
            name.startswith(("kFloat", "kBFloat", "kHalf", "kDouble"))
            or name in ("kInt", "kLong", "kInt8", "kUInt8", "kBool")
        ) and name not in dtypes:
            dtypes.append(name)

    verify_body = _function_body(text, "verify")
    bench_body = _function_body(text, "bench")

    def constructions(*bodies) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for body in bodies:
            for line in body.splitlines():
                match = _CONSTRUCTION_RE.match(line)
                if not match or not _CONSTRUCTION_RHS_RE.search(
                    match.group("rhs")
                ):
                    continue
                statement = re.sub(r"\s+", " ", line).strip()
                if statement not in seen:
                    seen.add(statement)
                    found.append(statement)
        return found

    raw_inputs = constructions(verify_body, bench_body)
    output_alloc = [line for line in lines if _OUTPUT_ALLOC_RE.search(line)]
    output_names = set()
    for line in output_alloc:
        match = re.match(r"\s*auto\s+(\w+)\s*=", line)
        if match:
            output_names.add(match.group(1))
    inputs = [
        statement
        for statement in raw_inputs
        if not (
            (match := re.match(r"\s*auto\s+(\w+)\s*=", statement))
            and match.group(1) in output_names
        )
    ]
    all_constants: list[tuple[str, str]] = []
    for match in _CONST_STMT_RE.finditer(text):
        statement = re.sub(r"\s+", " ", match.group(0)).strip()
        if re.search(r"\bmid\b|\btimes\b|\bpassed\b", statement):
            continue
        all_constants.append((match.group("name"), statement))
    shape_text = " ".join(inputs) + " " + entry
    constants = [
        statement
        for name, statement in all_constants
        if re.search(rf"\b{re.escape(name)}\b", shape_text)
    ]
    reference_lhs = [
        re.sub(r"\s+", " ", line).strip()
        for line in lines
        if _REFERENCE_LHS_RE.match(line)
    ]
    reference = reference_lhs or [
        re.sub(r"\s+", " ", line).strip()
        for line in lines
        if _REFERENCE_RE.search(line)
    ]
    tolerance_numeric = [
        re.sub(r"\s+", " ", line).strip()
        for line in lines
        if _TOLERANCE_NUMERIC_RE.match(line)
    ]
    tolerance = tolerance_numeric + [
        re.sub(r"\s+", " ", line).strip()
        for line in lines
        if _TOLERANCE_RE.search(line)
    ]
    if not tolerance:
        tolerance = [
            statement for _, statement in all_constants if "kTol" in statement
        ]
    timing = [
        statement
        for _, statement in all_constants
        if re.search(r"\b(kWarmup|kTrials)\b", statement)
    ]
    timed_launches = len(_distinct_launch_calls(bench_body))
    launch_count = timed_launches or max(
        0, len(_LAUNCH_CALL_RE.findall(text)) - (1 if entry_match else 0)
    )

    parts = [
        "HARNESS CONTRACT (extracted from driver.cpp; the driver is fixed):",
        f"- Entry: {entry}",
    ]
    if dtypes:
        parts.append("- Dtypes: " + ", ".join(dtypes))
    inputs = _contract_lines(inputs, limit=6)
    if inputs:
        parts.append(
            "- Input construction (verify()/bench(); shapes and dtypes, not a "
            "value-range promise):\n" + _bullet_block(inputs)
        )
    constants = _contract_lines(constants)
    if constants:
        parts.append("- Shape/constant setup:\n" + _bullet_block(constants))
    output_alloc = _contract_lines(output_alloc)
    if output_alloc:
        parts.append("- Output allocation:\n" + _bullet_block(output_alloc))
    reference = _contract_lines(reference, limit=5)
    if reference:
        parts.append("- Reference semantics:\n" + _bullet_block(reference))
    tolerance = _contract_lines(tolerance, limit=3)
    if tolerance:
        parts.append(
            "- Tolerance / validation:\n" + _bullet_block(tolerance)
        )
    parts.append(f"- Kernel launches per timed call: {launch_count}")
    timing = _contract_lines(timing, limit=3)
    if timing:
        parts.append("- Benchmark protocol:\n" + _bullet_block(timing))
    return "\n".join(parts)


def _harness_contract_text(driver_code: str) -> str:
    return extract_harness_contract(driver_code)


def _kernel_text(code: str, title: str = "CURRENT KERNEL (complete file)") -> str:
    return f"{title}:\n```cuda\n{code}\n```"


_NCU_SIGNAL_KEY = (
    "- lg_throttle high: LSU/L1 queue pressure. Use lsu_wavefront_bound when "
    "L1TEX global/local wavefronts or sectors-per-request show transaction "
    "inefficiency; otherwise consider memory_latency_bound.\n"
    "- mio_throttle high: shared-memory, special-math, or branch queue "
    "pressure; check bank conflicts and the shared-memory path "
    "(memory_bank_conflicts or shared_memory_bandwidth_saturated).\n"
    "- math_pipe_throttle high: a math pipe is saturated; "
    "compute_throughput_saturated.\n"
    "- no_instruction high: instruction fetch / I-cache; use "
    "instruction_cache_bound unless the grid is smaller than one wave "
    "(then insufficient_parallelism is also plausible).\n"
    "- imc_miss high: constant-cache misses; use instruction_cache_bound when "
    "the hot path reads __constant__, otherwise memory_latency_bound.\n"
    "- membar high: device-scope memory fences / cache invalidation; use "
    "memory_fence_bound, not synchronization_bound (which is a CTA barrier).\n"
    "- drain high: stores pending at kernel exit; memory_bandwidth_saturated "
    "or a tail/wave effect.\n"
    "- branch_resolving high: branch/PC overhead; thread_divergence_high.\n"
    "- L2 atomic sectors high: atomic contention; use atomic_contention.\n"
    "- Local memory load/store sectors or instructions high: register spills; "
    "use local_memory_spill."
)


def _profile_without_advice(profile: str) -> str:
    """Drop the NCU advice block; advice is not part of the measured evidence."""
    if not profile:
        return ""
    return re.split(
        r"\n?\s*NCU ADVICE:.*", profile, maxsplit=1, flags=re.S
    )[0].rstrip()


def _clip_code(code: str, max_chars: int = 14000) -> str:
    """Keep the head and tail of a long source file for prompt budget."""
    text = code or ""
    if len(text) <= max_chars:
        return text
    marker = "\n// ... [code clipped] ...\n"
    keep = max(100, (max_chars - len(marker)) // 2)
    return text[:keep] + marker + text[-keep:]


def _precision_contract(driver_code: str) -> str:
    """Source-level fp32/fp64 contract; TF32 stays allowed on fp32."""
    match = re.search(
        r"TensorOptions\(\)\s*\.dtype\(\s*(?:torch|at)::(\w+)\s*\)",
        driver_code or "",
    )
    if not match:
        return ""
    token = match.group(1)
    if token in ("kFloat32", "kFloat"):
        dtype = "fp32"
        banned = "fp16, bf16 or fp8"
    elif token in ("kFloat64", "kDouble"):
        dtype = "fp64"
        banned = "fp16, bf16, fp8 (and do not downcast to fp32)"
    else:
        return ""
    return (
        f"- The harness dtype is {dtype}. Do NOT use {banned} types, "
        "headers or intrinsics in the kernel. Keep every computation correct "
        "over the dtype's full value range. TF32 (e.g. wmma::precision::tf32 "
        "or mma.sync .tf32) is allowed on fp32 when the result meets the "
        "harness tolerance."
    )


def build_bottleneck_prompt(
    kb: KnowledgeBase,
    *,
    code: str,
    driver_code: str,
    gpu_info: str,
    ncu_summary: str = "",
    evidence: str = "",
    ncu_kernels: tuple[str, ...] = (),
    history: str = "",
    profiler_digest: str = "",
    shortlist: bool = False,
    stale_bottlenecks=(),
) -> Prompt:
    """Kernel-route bottleneck diagnosis (STEP 1 code, STEP 2 NCU).

    ``profiler_digest`` is the deterministic profile digest; an empty string
    drops the section. ``shortlist`` additionally asks for a confidence and
    up to two ranked alternatives.
    """
    ncu_summary = _profile_without_advice(ncu_summary)
    if len(ncu_kernels) > 1:
        target_text = (
            "The NCU profiles above are separate and belong to different "
            f"kernels: {', '.join(ncu_kernels)}.\n"
            "Do NOT merge or average their metrics. First choose TARGET_KERNEL "
            "from this list. Then diagnose SELECTED_BOTTLENECK using only that "
            "kernel's profile. Use the other profile only to justify the "
            "target choice."
        )
    elif ncu_kernels:
        target_text = f"The target kernel is {ncu_kernels[0]}."
    else:
        target_text = ""
    if ncu_summary:
        role_detail = (
            "a detailed NCU profile of the most time-consuming kernel is "
            "always provided."
        )
    else:
        role_detail = (
            "no detailed profile is attached; diagnose from the duration "
            "split and the code."
        )
    sections = [
        _section(
            "ROLE",
            "You are a GPU performance analyst diagnosing a KERNEL bottleneck. "
            "The kernel dominates end-to-end time; " + role_detail,
        ),
        _section(
            "STEP 1 — READ THE CODE FIRST",
            "Before trusting any metric, look for high-level inefficiency, "
            "instruction-mix problems, and thread divergence in the source. "
            "If the code itself explains the cost (work that need not exist, "
            "an obviously wrong instruction mix, a divergent hot path), "
            "diagnose from the code and cite the exact pattern.",
        ),
        _section(
            "STEP 2 — IF THE CODE IS CLEAN, DIAGNOSE WITH NCU",
            "If the source is clean, use the NCU metrics below. Identify the "
            "dominant stall or throughput signal that explains the measured "
            "kernel time. Do not choose an NCU-required category if its "
            "requested metrics were not collected.",
        ),
        _section(
            "OPERATOR TYPE",
            "Classify the operator as exactly one of: gemm, conv, elementwise, "
            "reduction, scan, transpose, other. State it in OPERATOR_TYPE; it "
            "is used when selecting an optimization strategy.",
        ),
        _section(
            "OPERATOR-TYPE DIRECTION",
            "The type is a guide, not a filter - every category stays "
            "selectable.\n"
            "- gemm / conv: when the profile is memory- or issue-busy without "
            "tensor cores in use, compute_throughput_saturated is the usual "
            "primary direction; busy memory is often just the not-yet-tensor-"
            "core state.\n"
            "- elementwise / data movement: DRAM / L2 / L1 bandwidth "
            "categories are the primary direction.\n"
            "- reduction: look at the second stage - too few blocks for the "
            "final combine, atomics or synchronization, the second pass of a "
            "two-pass implementation.\n"
            "- scan: the challenge is exposing parallelism (a serial "
            "per-thread recurrence), not bandwidth or compute throughput.\n"
            "- transpose: memory_latency_bound and layout/coalescing "
            "categories dominate.\n"
            "- other: diagnose from the code and the NCU numbers alone.",
        ),
        _section("DIAGNOSIS HISTORY", history),
        _section("MEASURED EVIDENCE", evidence),
        _section("NCU PROFILE", f"```\n{ncu_summary}\n```"),
        _section("NCU SIGNAL KEY", _NCU_SIGNAL_KEY),
        _section("PROFILER DIGEST", profiler_digest),
        _section("TARGET SELECTION", target_text),
        _section("STRONG SIGNATURES", render_strong_signatures(kb)),
        _section(
            "DIAGNOSIS SHORTLIST",
            (
                "Rank the diagnosis. CONFIDENCE says how directly the "
                "evidence supports SELECTED_BOTTLENECK: high when a metric or "
                "code pattern implicates it, medium when the support is "
                "plausible but indirect, low when the evidence is ambiguous. "
                "If another menu category is also plausible, name up to two "
                "in ALTERNATIVE_BOTTLENECK_1/2 with their confidence and a "
                "one-line reason. Each alternative must be an existing menu "
                "category, distinct from the selected one. Leave an "
                "alternative empty rather than inventing one; do not hedge "
                "without evidence."
            )
            if shortlist
            else "",
        ),
        _section(
            "PROPOSAL",
            "If no menu category fits, you may propose a new bottleneck in "
            "PROPOSED_BOTTLENECK with PROPOSAL_REASON. The proposal is recorded "
            "for knowledge-base review only and is NOT used in this run; "
            "SELECTED_BOTTLENECK must still be the closest existing menu "
            "category.",
        ),
        _section("CURRENT KERNEL CODE", _kernel_text(code)),
        _section("TEST HARNESS CONTRACT", _harness_contract_text(driver_code)),
        _section(
            "TARGET GPU",
            f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        _section(
            "STALE BOTTLENECKS",
            (
                "These bottlenecks have many validated attempts without a "
                "commit on this operator and are filtered out of the menu "
                "below; prefer a different diagnosis unless the evidence "
                "changed materially:\n"
                + "\n".join(f"- {name}" for name in stale_bottlenecks)
            )
            if stale_bottlenecks
            and len(stale_bottlenecks)
            < len(kb.bottlenecks_for_route(Route.KERNEL))
            else "",
        ),
        _section(
            "AVAILABLE BOTTLENECK CATEGORIES",
            render_bottleneck_menu(
                kb, Route.KERNEL, exclude=stale_bottlenecks
            ),
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "TARGET_KERNEL: <kernel name from the NCU profiles>\n"
            "OPERATOR_TYPE: <gemm|conv|elementwise|reduction|scan|transpose|other>\n"
            "SELECTED_BOTTLENECK: <existing menu category>\n"
            + (
                "CONFIDENCE: <high|medium|low>\n"
                "ALTERNATIVE_BOTTLENECK_1: <existing menu category or empty>\n"
                "ALTERNATIVE_CONFIDENCE_1: <high|medium|low or empty>\n"
                "ALTERNATIVE_REASON_1: <required if an alternative is given>\n"
                "ALTERNATIVE_BOTTLENECK_2: <existing menu category or empty>\n"
                "ALTERNATIVE_CONFIDENCE_2: <high|medium|low or empty>\n"
                "ALTERNATIVE_REASON_2: <required if an alternative is given>\n"
                if shortlist
                else ""
            )
            + "PROPOSED_BOTTLENECK: <optional new name or empty>\n"
            "PROPOSAL_REASON: <required if a proposal is given>\n"
            "REASON: <2-4 sentences citing the code pattern and/or NCU metric>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary. This is a selection task: weigh the evidence "
            "briefly and answer with one name; do not simulate kernels or "
            "enumerate designs.",
        ),
    ]
    return _make_prompt("bottleneck_kernel", sections)


_LAUNCHER_GPU_SECTIONS = ("Overview", "Key Specifications", "Hardware Notes")
_REPAIR_GPU_SECTIONS = (
    "Overview",
    "Architecture Limits",
    "SM Architecture Details",
    "Hardware Notes",
)
def _select_markdown_sections(text: str, names) -> str:
    """Keep only the requested ``##`` sections, preserving document order."""
    if not text:
        return ""
    wanted = set(names)
    selected: list[str] = []
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
        if current in wanted:
            selected.append(line)
    result = "\n".join(selected).strip()
    return result or text


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _scan_balanced(text: str, start: int, opener: str, closer: str) -> int:
    """Return the matching closer index, skipping comments and strings."""
    depth = 0
    i = start
    state = "code"
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "line":
            if ch == "\n":
                state = "code"
            i += 1
            continue
        if state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
            else:
                i += 1
            continue
        if state == "string":
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                state = "code"
            i += 1
            continue
        if state == "char":
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                state = "code"
            i += 1
            continue
        if ch == "/" and nxt == "/":
            state = "line"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "block"
            i += 2
            continue
        if ch == '"':
            state = "string"
            i += 1
            continue
        if ch == "'":
            state = "char"
            i += 1
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_host_launch_function(code: str) -> str:
    """Extract the ``launch_gpu_implementation`` definition from init.cu."""
    if not code:
        return ""
    token = "launch_gpu_implementation"
    search = 0
    while True:
        idx = code.find(token, search)
        if idx < 0:
            return ""
        after_idx = idx + len(token)
        before = code[idx - 1] if idx else ""
        after = code[after_idx] if after_idx < len(code) else ""
        if _is_ident_char(before) or _is_ident_char(after):
            search = after_idx
            continue

        paren = after_idx
        while paren < len(code) and code[paren].isspace():
            paren += 1
        if paren >= len(code) or code[paren] != "(":
            search = after_idx
            continue
        close_paren = _scan_balanced(code, paren, "(", ")")
        if close_paren < 0:
            return ""

        brace = close_paren + 1
        while brace < len(code) and code[brace].isspace():
            brace += 1
        if brace >= len(code) or code[brace] != "{":
            search = close_paren + 1
            continue
        close_brace = _scan_balanced(code, brace, "{", "}")
        if close_brace < 0:
            return ""

        start = code.rfind("\n", 0, idx) + 1
        return code[start : close_brace + 1].strip()


def build_launcher_prompt(
    kb: KnowledgeBase,
    *,
    code: str,
    driver_code: str,
    gpu_info: str,
    evidence: str = "",
    history: str = "",
) -> Prompt:
    """Launcher-route diagnosis: measured split + host launch path."""
    launcher = {
        b.name: b for b in kb.bottlenecks_for_route(Route.LAUNCHER)
    }
    category_a = launcher.get("transfer_bandwidth_limited")
    category_b = launcher.get("api_overhead_dominant")
    available = sorted(launcher)
    choices = "|".join(available + ["no_launcher_bottleneck"])

    split = evidence or "- (measured split not provided)"
    split = split.replace("kernel (NCU)", "kernel")
    split = split.replace(
        "- Route: launcher",
        "- Route: launcher (non-kernel share > 20%)",
    )
    if "- Route:" not in split:
        split = "- Route: launcher (non-kernel share > 20%)\n" + split

    host_code = extract_host_launch_function(code)
    if host_code:
        host_text = (
            "Host-side launch path extracted from init.cu; kernel bodies and "
            "helper definitions are omitted. Inspect setup, allocations, "
            "copies, synchronization, and launch calls:\n"
            f"```cuda\n{host_code}\n```"
        )
    else:
        host_text = (
            "Could not isolate launch_gpu_implementation; inspect the full "
            f"file:\n```cuda\n{code}\n```"
        )

    gpu_text = _select_markdown_sections(gpu_info, _LAUNCHER_GPU_SECTIONS)
    sections = [
        _section(
            "ROLE",
            "You are a GPU performance analyst diagnosing HOST-SIDE overhead. "
            "The kernel accounts for a small share of end-to-end time, so the "
            "optimization target is the launcher / host call path, not the "
            "kernel.",
        ),
        _section("MEASURED TIME SPLIT", split),
        _section("DIAGNOSIS HISTORY", history),
        _section(
            "CATEGORY A — TRANSFER_BANDWIDTH_LIMITED",
            "\n".join(_render_bottleneck_lines([category_a]))
            if category_a
            else (
                "- transfer_bandwidth_limited: host/device transfer is the "
                "dominant non-kernel cost."
            ),
        ),
        _section(
            "CATEGORY B — API_OVERHEAD_DOMINANT",
            "\n".join(_render_bottleneck_lines([category_b]))
            if category_b
            else (
                "- api_overhead_dominant: launch/API/setup overhead is the "
                "dominant non-kernel cost."
            ),
        ),
        _section(
            "NO LAUNCHER BOTTLENECK",
            "If neither category fits - for example, the non-kernel time is "
            "fixed harness/benchmark overhead, or the host wrapper only "
            "performs one bare kernel launch with no setup, transfers, "
            "allocations, or synchronization - respond with "
            "BOTTLENECK: no_launcher_bottleneck. The system will then "
            "diagnose the kernel instead.",
        ),
        _section(
            "LAUNCHER-SIDE NOTE",
            "Launcher-side fixes are riskier than kernel-side fixes. After "
            "two failed launcher attempts, prefer a one-shot structural fix "
            "(CUDA Graph capture, static launch config, cached tensor maps) "
            "over further small edits.",
        ),
        _section(
            "PROPOSAL",
            "If neither category fits and no_launcher_bottleneck is not "
            "appropriate, you may propose a new launcher bottleneck in "
            "PROPOSED_BOTTLENECK with PROPOSAL_REASON. The proposal is "
            "recorded for knowledge-base review only and is NOT used in this "
            "run; BOTTLENECK must still be an existing category or "
            "no_launcher_bottleneck.",
        ),
        _section("HOST LAUNCH PATH", host_text),
        _section(
            "TEST HARNESS CONTRACT",
            _harness_contract_text(driver_code),
        ),
        _section(
            "TARGET GPU",
            f"```\n{gpu_text}\n```" if gpu_text else "",
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            f"BOTTLENECK: <{choices}>\n"
            "PROPOSED_BOTTLENECK: <optional new name or empty>\n"
            "PROPOSAL_REASON: <required if a proposal is given>\n"
            "OPERATOR: <gemm|conv|elementwise|reduction|scan|transpose|other>\n"
            "REASON: <2-4 sentences citing the measured split and host code>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary.",
        ),
    ]
    return _make_prompt("bottleneck_launcher", sections)


def build_technique_prompt(
    kb: KnowledgeBase,
    *,
    bottleneck: str,
    operator_type: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    ncu_summary: str = "",
    evidence: str = "",
    target_kernel: str = "",
    previous_technique: str = "",
    history=None,
    tried_on_version=(),
    techniques=None,
    combinations=None,
    failure_notes: str = "",
    not_offered: str = "",
    diagnosis_reason: str = "",
    confidence: str = "",
    alternatives=(),
    remaining_room: str = "",
) -> Prompt:
    """Strategy selection within one diagnosed bottleneck.

    ``techniques`` / ``combinations`` are the selectable entries; the caller
    screens them only by architecture. ``history`` and ``tried_on_version``
    are rendered as usage statistics, never as filters. Left as None, every
    entry mounted under the bottleneck is shown. ``diagnosis_reason`` and
    ``alternatives`` explain why this bottleneck ranked first; the menu stays
    the selected bottleneck's menu.
    """
    info = kb.bottleneck(bottleneck)
    if techniques is None:
        techniques = list(kb.techniques_for(bottleneck))
    if combinations is None:
        combinations = list(kb.combinations_for(bottleneck))
    strategy_text = render_strategy_menu(kb, techniques)
    combination_text = render_combination_menu(combinations)
    menu_names = [t.name for t in techniques] + [c.name for c in combinations]
    sections = [
        _section(
            "ROLE",
            "You are choosing ONE optimization strategy for a CUDA operator. "
            "The diagnosis has already been made; pick the single most "
            "promising entry from the strategy menu.",
        ),
        _section(
            "BOTTLENECK",
            f"- Bottleneck: {info.name}\n"
            f"- Definition: {info.definition}\n"
            f"- Route: {info.route.value}\n"
            f"- Target kernel: {target_kernel or 'unknown'}\n"
            f"- Operator type: {operator_type or 'unknown'}"
            + (f"\n- Diagnosis confidence: {confidence}" if confidence else ""),
        ),
        _section("DIAGNOSIS REASON", diagnosis_reason),
        _section(
            "ALTERNATIVE DIAGNOSES",
            (
                "The diagnosis ranked these below the selected bottleneck:\n"
                + "\n".join(
                    f"- {alternative.bottleneck}"
                    + (
                        f" ({alternative.confidence})"
                        if alternative.confidence
                        else ""
                    )
                    + (f": {alternative.reason}" if alternative.reason else "")
                    for alternative in alternatives
                )
                + "\nThey are context for the ranking, not extra menus: the "
                "strategies below belong to the selected bottleneck, and a "
                "strategy that belongs only to an alternative is not "
                "selectable here."
            )
            if alternatives
            else "",
        ),
        _section("REMAINING ROOM", remaining_room),
        _section("MEASURED EVIDENCE", evidence),
        _section(
            "NCU PROFILE",
            f"```\n{ncu_summary}\n```" if ncu_summary else "",
        ),
        _section("CURRENT KERNEL CODE", _kernel_text(code)),
        _section("TEST HARNESS CONTRACT", _harness_contract_text(driver_code)),
        _section(
            "TARGET GPU",
            f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        _section(
            "PREVIOUS STRATEGY",
            (
                f"The previous step selected `{previous_technique}`. That is "
                "information, not a prohibition: prefer a different entry if "
                "one looks at least as promising, but re-selecting "
                f"`{previous_technique}` is allowed when the evidence says "
                "its implementation (not its idea) was the problem."
                if previous_technique
                else ""
            ),
        ),
        _section(
            "NOT OFFERED ON THIS OPERATOR",
            (
                "These entries have too many validated attempts without a "
                "commit on this operator, so they are left out of the menu:\n"
                + not_offered
            )
            if not_offered
            else "",
        ),
        _section(
            "PER-OPERATOR HISTORY",
            render_history(history, menu_names, tried_on_version),
        ),
        _section(
            "SELECTION POLICY",
            (
                "- The menu below is already filtered to what this GPU can "
                "execute and to the entries in NOT OFFERED ON THIS OPERATOR. "
                "Every listed entry is selectable, including ones already "
                "tried.\n"
                if not_offered
                else "- The menu below is already filtered to what this GPU "
                "can execute. Nothing else is filtered: every listed entry "
                "is selectable, including ones already tried.\n"
            )
            + "- Prefer an entry this operator has not implemented yet. The "
            "PER-OPERATOR HISTORY block says how many times each was "
            "attempted and committed, with its best and last speedup.\n"
            "- An entry that was already implemented on the CURRENT code "
            "version is still selectable. Re-selecting it means writing a "
            "DIFFERENT implementation, so treat it as a fresh experiment -- "
            "especially when the previous attempt failed for implementation "
            "reasons rather than because the idea cannot help.\n"
            "- When every entry has been tried, pick the one whose previous "
            "failure reason is cheapest to fix, not the first one in the "
            "list.",
        ),
        _section(
            "AVAILABLE OPTIMIZATIONS",
            (
                "Strategies that target this bottleneck:\n" + strategy_text
            )
            if strategy_text
            else "",
        ),
        _section(
            "COMBINED OPTIMIZATIONS",
            (
                "Multi-technique recipes, equal candidates:\n"
                + combination_text
            )
            if combination_text
            else "",
        ),
        _section(
            "PAST ATTEMPT FAILURES ON THIS OPERATOR",
            (
                "These attempts did not produce a runnable kernel. That is a "
                "fact about an implementation, not a verdict on the idea, so "
                "the entries remain selectable -- but do not repeat the same "
                "mistake:\n" + failure_notes
            )
            if failure_notes
            else "",
        ),
        _section(
            "PICK ONLY FROM MENUS",
            "You MUST select exactly ONE entry listed in AVAILABLE "
            "OPTIMIZATIONS or COMBINED OPTIMIZATIONS. Unlisted strategies are "
            "not selectable in this run. Return the name exactly as listed.\n\n"
            "Selection priority:\n"
            "1. Applicability conditions match the current code and NCU "
            "evidence. A technique whose scenarios do not match loses to one "
            "whose scenarios match.\n"
            "2. PREFER A NEVER-IMPLEMENTED ENTRY when applicability is equal. "
            "An entry listed as implemented already produced a measurement on "
            "this operator; repeating it on unchanged code reproduces the "
            "same number.\n"
            "3. An attempt that failed to compile or failed numerics is NOT a "
            "reason to avoid an entry. That failure was in an implementation, "
            "not in the idea, and the entry stays a normal candidate.\n"
            "4. Otherwise prefer a single technique over a combination.\n\n"
            "If no listed entry is ideal, select the closest existing entry. "
            "You may also propose a new strategy in PROPOSED_STRATEGY with "
            "PROPOSED_STRATEGY_DESCRIPTION; the proposal is recorded for "
            "knowledge-base review only and is NOT used in this run.",
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "SELECTED_OPTIMIZATION: <existing menu entry>\n"
            "PROPOSED_STRATEGY: <optional new strategy name or empty>\n"
            "PROPOSED_STRATEGY_DESCRIPTION: <required if a proposal is given>\n"
            "REASON: <2-4 sentences tying the choice to the evidence>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary. This is a selection task: weigh the evidence "
            "briefly and answer with one name; do not simulate kernels or "
            "enumerate designs.",
        ),
    ]
    return _make_prompt("technique", sections)


def _previous_attempt_intro(close: Optional[bool]) -> str:
    """How to treat the last attempt with this technique.

    An attempt that came close is worth refining. One that measured much
    slower is the record of a change that failed, and the model is told to
    start from the current kernel instead of building on it.
    """
    if close is False:
        return (
            "The last attempt with this technique on this operator made "
            "the kernel much slower than the version it had to beat. It is "
            "recorded here so that the same change is not made again: do "
            "not build on it; start from the current kernel and make a "
            "different change.\n"
            "If you produce byte-identical code to that attempt, you have "
            "wasted the step.\n\n"
        )
    return (
        "This is the change you made last time you applied this "
        "technique on this operator, and what it measured. That is "
        "information, not a prohibition - if the change was close, "
        "refine it; do not rewrite the whole kernel.\n"
        "If you produce byte-identical code to that attempt, you "
        "have wasted the step: change at least one thing that the "
        "measurement can detect.\n\n"
    )


def _modification_scope(route: str, target_kernel: str) -> str:
    """State exactly where the generated change is allowed to land."""
    if route == "launcher":
        return (
            "Scope: launcher / host-side call path.\n"
            "Modify the host launch/setup code inside "
            "launch_gpu_implementation.\n"
            "Do NOT optimize kernel internals unless the selected strategy "
            "explicitly requires kernel changes."
        )
    if target_kernel:
        return (
            f"Scope: kernel `{target_kernel}`.\n"
            f"Modify kernel `{target_kernel}` and its device helpers.\n"
            "Keep other kernels and the host launch path unchanged unless the "
            "selected strategy explicitly requires it."
        )
    if route == "kernel":
        return (
            "Scope: kernel body.\n"
            "Modify the kernel implementation; do not modify the driver or "
            "test harness."
        )
    return (
        "Scope: current init.cu.\n"
        "Fix the current kernel file; do not modify the driver or test "
        "harness."
    )


def commit_rule_text() -> str:
    """The measured gate the candidate must clear (fixed config value)."""
    from ..config import config

    threshold = getattr(config, "COMMIT_SPEEDUP_THRESHOLD", 1.05)
    return (
        f"The harness benchmarks the whole launch_gpu_implementation() call "
        f"and commits this candidate only if it is more than {threshold:g}x "
        f"FASTER than the current version. A change that is neutral or slower "
        f"is discarded. Spend the change where it can produce a measurable "
        f"win on the timed call (including the launcher path when the timed "
        f"call includes copies or extra launches)."
    )


def build_generation_prompt(
    kb: KnowledgeBase,
    *,
    bottleneck: str,
    route: str,
    evidence: str,
    technique_name: str,
    generation_excerpt: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    ncu_summary: str = "",
    target_kernel: str = "",
    diagnosis_reason: str = "",
    selection_reason: str = "",
    commit_rule: str = "",
    attempt_context: str = "",
    attempt_diff: str = "",
    attempt_close: Optional[bool] = None,
    continuation_analysis: str = "",
    failure_notes: str = "",
) -> Prompt:
    """Generate one candidate. Strategy-matched anti-cheat is injected."""
    ncu_summary = _profile_without_advice(ncu_summary)
    cheating = kb.match_cheating(technique_name)
    example_warning = (
        "Any code example inside the technique document is a "
        "WHOLE-KERNEL illustration for context only — adapt only the "
        "technique's idea to this file; do not copy example "
        "scaffolding (entry functions, harness setup) into the file."
        if "## Code Example" in generation_excerpt
        else ""
    )
    sections = [
        _section(
            "ROLE",
            "You are an expert CUDA optimization engineer. Apply exactly the "
            "following optimization strategy to the current kernel. The "
            "diagnosis and measured evidence tell you what to optimize; the "
            "strategy document tells you how.",
        ),
        _section(
            "DIAGNOSIS",
            f"- Bottleneck: {bottleneck}\n"
            f"- Route: {route}\n"
            + (f"- Target kernel: {target_kernel}\n" if target_kernel else "")
            + (f"- Why this bottleneck: {diagnosis_reason}\n" if diagnosis_reason else "")
            + (f"- Why this technique: {selection_reason}\n" if selection_reason else "")
            + f"\nMEASURED EVIDENCE:\n{evidence or '- (not provided)'}",
        ),
        _section("COMMIT RULE", commit_rule),
        _section(
            "MODIFICATION SCOPE",
            _modification_scope(route, target_kernel),
        ),
        _section(
            "APPLY THIS TECHNIQUE",
            f"OPTIMIZATION STRATEGY: {technique_name}\n\n{generation_excerpt}",
        ),
        _section(
            "STRATEGY FAITHFULNESS CONTRACT",
            "Implement EXACTLY the named strategy above. Do not substitute a "
            "different strategy or silently drop its central mechanism. If the "
            "strategy cannot be applied to this kernel, return the closest "
            "faithful implementation and explain the limitation in one "
            "comment; do not switch to another idea.",
        ),
        _section("PRECISION CONTRACT", _precision_contract(driver_code)),
        _section(
            "PREVIOUS ATTEMPT ON THIS TECHNIQUE",
            (_previous_attempt_intro(attempt_close) + attempt_diff)
            if attempt_diff
            else "",
        ),
        _section(
            "PREVIOUS ATTEMPTS WITH THIS TECHNIQUE",
            attempt_context,
        ),
        _section(
            "CONTINUATION FIX",
            (
                "The previous candidate with this strategy did not clear the "
                "commit gate. The deep analysis named the defect and the "
                "concrete fix below; apply it in this attempt:\n"
                + continuation_analysis
            )
            if continuation_analysis
            else "",
        ),
        _section(
            "RECENT FAILURES ON THIS OPERATOR",
            (
                "Recent attempts on this operator fell short or failed. These "
                "are facts about implementations, not a verdict on this "
                "technique; do not repeat the same mistake:\n" + failure_notes
            )
            if failure_notes
            else "",
        ),
        _section("EXAMPLE WARNING", example_warning),
        _section(
            "PARAMETERIZE FOR THIS OPERATOR",
            "Choose block size, tile depth, unroll factor and launch geometry "
            "for THIS operator's dimensions and precision, not for a generic "
            "example.",
        ),
        _section(
            "MEASURED-EXAMPLE SCOPE",
            "Speedup numbers quoted inside the technique document were "
            "measured on the hardware and run named there, often a different "
            "GPU. Their magnitude does not transfer; the mechanism and "
            "direction usually do. Use them to pick the mechanism and avoid "
            "correctness pitfalls, not to predict this target's speedup, and "
            "do not discard a technique only because its quoted number came "
            "from other hardware; the harness measurement on this GPU "
            "decides.",
        ),
        _section(
            "NCU PROFILE",
            f"```\n{ncu_summary}\n```" if ncu_summary else "",
        ),
        _section("CURRENT KERNEL", _kernel_text(code)),
        _section("TEST HARNESS", _harness_contract_text(driver_code)),
        _section(
            "TARGET GPU",
            f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        _section(
            "CODE CONTRACT",
            "HARD CONSTRAINTS:\n"
            "- Keep the exact launch_gpu_implementation signature and "
            "parameter types.\n"
            "- Return the COMPLETE kernel file; no extra text.\n"
            "- Do not modify the driver or the test harness.\n"
            "- Preserve the exact input/output dtype, accumulation precision, "
            "and tolerance defined by driver.cpp; do not assume fp32 or a "
            "fixed tolerance.\n"
            "- The kernel must stay correct over the dtype's FULL value range, "
            "not just the values this driver happens to generate. Do not infer "
            "an input range or distribution from the test inputs.\n"
            "- Do not take shortcuts that pass the tolerance without computing "
            "the function for arbitrary values: expected-value constants, "
            "sampling/subsampling of reduction inputs, size-threshold "
            "zero-fill, fabricated inf/NaN, and moving work to a private "
            "stream outside the timed window.\n"
            "- fp32 harness: fp16/fp8 have a narrower exponent range and "
            "overflow/underflow outside fp32's range; bf16 keeps fp32's "
            "exponent but has only 7 mantissa bits, so it cannot guarantee the "
            "harness tolerance for every finite input. This agent rejects "
            "fp16/bf16/fp8 operands here. Keep the harness dtype.\n"
            "- fp64 harness: fp16/bf16/fp8/tf32 all have a narrower exponent "
            "range than fp64; keep fp64.\n"
            "- fp32 tensor-core path: TF32 keeps fp32's exponent but loses "
            "mantissa bits, so it is allowed only if it meets the harness "
            "tolerance over the full value range. A compensated hi/lo TF32 "
            "split (the '3xTF32' big/small form: hi=TF32(x), "
            "lo=TF32(x-hi), three MMAs) is one valid way to recover precision; "
            "use the TF32 tensor-core ISA available on the target GPU "
            "(mma.sync on sm_80+, wgmma on sm_90a, tcgen05 on sm_100+) and "
            "verify tolerance.\n"
            "- Apply only changes motivated by the strategy and measured "
            "evidence; keep unrelated code intact.\n"
            "- Put kernel, __device__ and template definitions at file scope, "
            "outside launch_gpu_implementation.",
        ),
        _section(
            "LIBRARY BAN",
            "HARD CONSTRAINTS:\n"
            "- Implement the operator in CUDA. Do NOT include torch/ATen "
            "headers or call torch::/at:: APIs.\n"
            + FORBIDDEN_LIBRARIES + "\n"
            "- Do NOT wrap the driver's reference implementation.\n"
            "- Only the CUDA runtime, the C++ standard library, compiler "
            "intrinsics, and inline PTX are allowed.",
        ),
        _section("ANTI-CHEAT", cheating),
        _section(
            "COMMENT QUALITY",
            "- Explain why, not what: a comment that restates the next line "
            '("// increment i") is noise; delete it.\n'
            "- Every non-obvious decision needs one line: memory layout and "
            "stride assumptions, the index math that maps threads to "
            "tiles/elements, why a barrier or fence sits exactly there, why "
            "these tile/stage/vector sizes were chosen, and how boundaries "
            "are handled.\n"
            "- No history, no dates, no author tags, no commented-out code, "
            "no banner art.\n"
            "- Match the existing file's comment style and language; do not "
            "re-comment lines you did not change.\n"
            "- Aim for a few comments per meaningful block: enough that a "
            "CUDA engineer can follow the design without reading every line, "
            "and no more.\n"
            "- If a line is obvious to a CUDA reader (plain loop bounds, a "
            "memset, a launch), leave it uncommented.",
        ),
        _section(
            "RESPONSE FORMAT",
            code_block_rule()
            + " No explanations. Budget your analysis: settle on one "
            "implementation, write it, and answer. Do NOT hand-simulate every "
            "thread/block interleaving or enumerate alternative designs; keep "
            "the thinking short so the complete kernel fits the output limit.",
        ),
    ]
    return _make_prompt("generation", sections)


def _repair_scope(route: str, target_kernel: str) -> str:
    """State where the defect may be fixed; repair must not optimize."""
    if route == "launcher":
        return (
            "Scope: launcher / host-side call path.\n"
            "Fix the defect in the host launch/setup code inside "
            "launch_gpu_implementation.\n"
            "Do NOT optimize kernel internals unless the defect requires it."
        )
    if target_kernel:
        return (
            f"Scope: kernel `{target_kernel}`.\n"
            f"Fix the defect in kernel `{target_kernel}` and its device "
            "helpers.\n"
            "Do NOT rewrite or optimize unrelated code; keep other kernels "
            "and the host launch path unchanged unless the defect requires it."
        )
    if route == "kernel":
        return (
            "Scope: kernel body.\n"
            "Fix the defect in the kernel; do not modify the driver or test "
            "harness."
        )
    return (
        "Scope: current init.cu.\n"
        "Fix the defect in the seed; do not modify the driver or test harness."
    )


def build_repair_prompt(
    *,
    error_type: str,
    error_report: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    attempt: int,
    defect_guidance: str,
    error_kind: str = "",
    pitfalls: str = "",
    max_attempts: int = 10,
    route: str = "",
    target_kernel: str = "",
    stage: str = "repair",
) -> Prompt:
    """Repair one failing candidate, or diagnose it first.

    The signature deliberately has no strategy, bottleneck, NCU, history, or
    anti-cheat parameter: those cannot leak into either stage. Route and
    target kernel only define the allowed modification scope.  ``stage`` is
    ``"diagnose"`` for the no-code diagnosis round and ``"repair"`` for the
    patch round.
    """
    if stage not in ("diagnose", "repair"):
        raise ValueError(f"unknown repair stage: {stage!r}")
    if stage == "diagnose":
        diagnosis_sections = [
            _section(
                "ROLE",
                "You are an expert CUDA debugging engineer. Diagnose the "
                "reported failure only; do not write or rewrite code.",
            ),
            _section(
                "ERROR TYPE",
                f"{error_type} — diagnostic pass for attempt "
                f"{attempt}/{max_attempts}",
            ),
            _section("ERROR KIND", error_kind),
            _section("ERROR REPORT", f"```\n{error_report}\n```"),
            _section(
                "REPAIR SCOPE",
                _repair_scope(route, target_kernel),
            ),
            _section(
                "CURRENT KERNEL IMPLEMENTATION",
                f"```cuda\n{code}\n```",
            ),
            _section(
                "RESPONSE FORMAT",
                "Return exactly three short lines and nothing else:\n"
                "STEP: the failing step, function or line\n"
                "CAUSE: why it failed\n"
                "LINE: the single line you will change\n"
                "Do not return code, a patch, or an explanation.",
            ),
        ]
        return _make_prompt("diagnose", diagnosis_sections)
    repair_contract = (
        "Your job is to fix the defect ONLY:\n"
        "- Do NOT rewrite, restructure, or 'improve' the implementation.\n"
        "- Do NOT revert optimizations to a simpler, unoptimized version just "
        "to make it compile or pass.\n"
        "- Do NOT change WHAT the kernel computes to clear a numerics error: "
        "the output must stay the exact function of the input values for "
        "arbitrary values. Banned shortcuts that can still pass the accuracy "
        "check: expected-value constants, sampling/subsampling of reduction "
        "inputs, size-threshold zero-fill, fabricated inf/NaN, and moving work "
        "to a private stream outside the timed window. Fix the real defect "
        "instead.\n"
        "- Do NOT include torch/ATen headers or call torch::/at:: APIs.\n"
        + FORBIDDEN_LIBRARIES + "\n"
        "- Use only the CUDA runtime, the C++ standard library, compiler "
        "intrinsics, and inline PTX.\n"
        "- Change the minimum necessary to clear the error and pass "
        "validation. The rest of the code is presumed correct — leave it "
        "byte-for-byte identical where it is not implicated in the error.\n"
        "- Budget your analysis: reason about the code directly, settle on the "
        "most probable defect, fix it, and answer. Do NOT hand-simulate every "
        "thread/block interleaving or enumerate every alternative hypothesis. "
        "Keep the thinking short so the full corrected code fits the output "
        "limit."
    )
    sections = [
        _section(
            "ROLE",
            "You are an expert CUDA kernel optimization engineer. A kernel you "
            "are working on needs a correction — this is a normal part of the "
            "iterative optimization process. Everything you need to produce "
            "the corrected version is provided below.",
        ),
        _section(
            "ERROR TYPE",
            f"{error_type} — repair attempt {attempt}/{max_attempts}",
        ),
        _section("ERROR KIND", error_kind),
        _section("ERROR REPORT", f"```\n{error_report}\n```"),
        _section(
            "REPAIR SCOPE",
            _repair_scope(route, target_kernel),
        ),
    ]
    if "NUMERICS" in (error_type or "").upper():
        sections.append(
            _section(
                "DRIVER OUTPUT FORMAT",
                "The driver reports numerical failures as:\n"
                "FAIL <case> maxdiff=<x>\n"
                "failed: <passed>/<total> checks\n"
                "`case` identifies the shape and check that failed and "
                "`maxdiff` is its maximum absolute difference. In the "
                "summary line the first number is the count of checks that "
                "PASSED, so `failed: 1/4` means three checks failed.",
            )
        )
    sections.extend(
        [
            _section(
                "EXECUTION HARNESS / CONTRACT",
                "This is the fixed test side; DO NOT modify it. It provides "
                "the extracted kernel-relevant contract; fields not present "
                "in driver.cpp are omitted:\n"
                f"{_harness_contract_text(driver_code)}",
            ),
            _section(
                "CURRENT KERNEL IMPLEMENTATION",
                f"```cuda\n{code}\n```",
            ),
            _section(
                "TARGET GPU",
                (
                    f"```\n{_select_markdown_sections(gpu_info, _REPAIR_GPU_SECTIONS)}\n```"
                    if gpu_info
                    else ""
                ),
            ),
            _section("REPAIR CONTRACT", repair_contract),
            _section("DEFECT GUIDANCE", defect_guidance),
            _section(
                "CANDIDATE CODE PITFALLS",
                (
                    (
                        "Auto-matched from the error text"
                        + (
                            f" for failure kind `{error_kind}`"
                            if error_kind
                            else ""
                        )
                        + "; verify before applying."
                        f"\n\n{pitfalls}"
                    )
                    if pitfalls
                    else ""
                ),
            ),
            _section(
                "RESPONSE FORMAT",
                code_block_rule()
                + " Return the corrected init.cu code and keep comments "
                "minimal: at most one short line per non-obvious algorithm "
                "point; no file headers, no banner lines. If your fix makes "
                "an existing comment wrong or stale, update or delete that "
                "comment - a stale comment is a defect.",
            ),
        ]
    )
    return _make_prompt("repair", sections)

def _clip_text(text: str, max_chars: int = 12000) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    marker = "\n... (truncated) ...\n"
    keep = max_chars - len(marker)
    head = keep * 2 // 3
    tail = keep - head
    return text[:head] + marker + text[-tail:]


_FORMAT_FIXES = (
    (
        "code blocks; exactly one is required",
        "Keep exactly one complete code block and merge the rest into it.",
    ),
    (
        "characters outside the code block",
        "Delete every explanation outside the code block and leave only the "
        "code block.",
    ),
    (
        "instead of",
        f"Change the fence to {CODE_BLOCK_MARKER}.",
    ),
    (
        "code block tagged",
        f"Change the fence tag to {CODE_BLOCK_MARKER}.",
    ),
    (
        "code fence opened but never closed",
        "The previous reply was truncated; rewrite the complete code from "
        "the beginning.",
    ),
    (
        "code block is empty",
        "The code block must contain the complete code.",
    ),
    (
        "launch_gpu_implementation not found",
        "Restore the launch_gpu_implementation signature exactly as the "
        "harness contract declares it.",
    ),
    (
        "no fenced code block",
        f"Put the complete code inside a {CODE_BLOCK_MARKER} code block.",
    ),
)


def _format_problem(issue: str) -> str:
    """Return the raw parse error plus one targeted repair instruction."""
    issue = (issue or "").strip()
    if not issue:
        return ""
    for pattern, fix in _FORMAT_FIXES:
        if pattern in issue:
            return f"{issue}\n{fix}"
    return issue


def build_continuation_prompt(
    kb: KnowledgeBase | None = None,
    *,
    technique_name: str,
    bottleneck: str,
    attribution_text: str = "",
    mechanism_text: str = "",
    metric_table: str = "",
    attempt_summary: str = "",
    attempt_diff: str = "",
    strategy_text: str = "",
    candidate_evidence: str = "",
    candidate_code: str = "",
    failure_notes: str = "",
    diagnosis_reason: str = "",
    generation_excerpt: str = "",
    code: str = "",
    base_code: str = "",
    diff: str = "",
    evidence: str = "",
    driver_code: str = "",
    gpu_info: str = "",
    ncu_summary: str = "",
    commit_rule: str = "",
    reference_text: str = "",
    attempt_number: int = 1,
    budget: int = 1,
) -> Prompt:
    """Deep analysis of a correct candidate that did not clear the gate.

    The answer decides whether the same strategy gets another generation
    round (CONTINUE yes) and carries the concrete FIX into that round.
    """
    strategy_body = strategy_text or generation_excerpt
    shown_diff = attempt_diff or diff
    shown_candidate = candidate_code or code
    sections = [
        _section(
            "ROLE",
            "You are a GPU performance analyst. A candidate applied the named "
            "strategy, compiled and produced correct results, but did not "
            "clear the commit gate. Diagnose why and decide whether one more "
            "attempt with the same strategy is worthwhile.",
        ),
        _section(
            "DIAGNOSIS AND STRATEGY",
            f"- Bottleneck: {bottleneck}\n"
            f"- Why this bottleneck: {diagnosis_reason or 'unknown'}\n"
            f"- Strategy: {technique_name}\n"
            f"- Strategy document:\n{strategy_body}\n"
            f"- Continuation attempt {attempt_number} of {budget}.",
        ),
        _section("ATTRIBUTION", attribution_text),
        _section("MECHANISM CHECK", mechanism_text),
        _section("METRIC TABLE", metric_table),
        _section("ATTEMPT SUMMARY", attempt_summary),
        _section("COMMIT RULE", commit_rule),
        _section(
            "MEASURED EVIDENCE",
            "\n".join(
                part
                for part in (evidence, candidate_evidence, reference_text)
                if part
            )
            or "- (not provided)",
        ),
        _section("FAILURE NOTES", failure_notes),
        _section(
            "NCU PROFILE",
            f"```\n{_profile_without_advice(ncu_summary)}\n```"
            if ncu_summary
            else "",
        ),
        _section(
            "DIFF OF THIS ATTEMPT", shown_diff or "(no diff available)"
        ),
        _section("BASE KERNEL", _clip_code(base_code) if base_code else ""),
        _section(
            "CANDIDATE KERNEL",
            _clip_code(shown_candidate) if shown_candidate else "",
        ),
        _section(
            "TEST HARNESS CONTRACT",
            _harness_contract_text(driver_code) if driver_code else "",
        ),
        _section("TARGET GPU", f"```\n{gpu_info}\n```" if gpu_info else ""),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "CAUSE: <2-4 sentences on why the candidate did not beat the gate>\n"
            "DECISION: CONTINUE: yes|no\n"
            "FIX: <concrete edit instructions for the next attempt; empty when DECISION is no>\n"
            "Use exactly these keys, one per line; no markdown fences.",
        ),
    ]
    return _make_prompt("continuation", sections)


def build_commit_audit_prompt(
    kb: KnowledgeBase | None = None,
    *,
    technique_name: str = "",
    bottleneck: str = "",
    speedup: float | None = None,
    rule_audit: str = "",
    candidate_features=None,
    base_features=None,
    newcomers=(),
    relabel_candidates=(),
    strategy_text: str = "",
    attempt_diff: str = "",
    candidate_evidence: str = "",
    metric_table: str = "",
    strategy_name: str = "",
    reported_strategy: str = "",
    witness_text: str = "",
    sass_features: str = "",
    evidence: str = "",
    code: str = "",
    driver_code: str = "",
    gpu_info: str = "",
    rule_verdict: str = "",
) -> Prompt:
    """Deep audit when the deterministic commit-audit channels disagree."""
    claimed = technique_name or reported_strategy or strategy_name
    candidates = list(relabel_candidates or ())
    newcomer_text = ", ".join(str(name) for name in (newcomers or ())) or "(none)"

    def _feature_text(mapping) -> str:
        if not isinstance(mapping, dict) or not mapping:
            return "(none)"
        return "\n".join(
            f"- {name}: {'yes' if value else 'no'}"
            for name, value in sorted(mapping.items())
        )

    claim_lines = [
        f"- Reported strategy: {claimed or '(unknown)'}",
        f"- Bottleneck: {bottleneck or '(unknown)'}",
        f"- Rule verdict: {rule_verdict or 'MISMATCH'}",
    ]
    if speedup is not None:
        claim_lines.append(f"- Measured speedup: {speedup:.3f}x")
    sections = [
        _section(
            "ROLE",
            "You are auditing an optimization claim. The deterministic "
            "commit-audit rules did not confirm the reported strategy. "
            "Decide whether the claimed strategy stands or which known "
            "strategy the code actually implements.",
        ),
        _section("CLAIM", "\n".join(claim_lines)),
        _section("RULE AUDIT", rule_audit),
        _section("STRATEGY REFERENCE", strategy_text),
        _section(
            "RELABEL CANDIDATES",
            ", ".join(str(name) for name in candidates)
            if candidates
            else "(none)",
        ),
        _section(
            "FEATURE DIFF",
            f"Candidate features:\n{_feature_text(candidate_features)}\n\n"
            f"Base features:\n{_feature_text(base_features)}\n\n"
            f"Newcomers not in the claimed witness: {newcomer_text}",
        ),
        _section("MECHANISM WITNESS", witness_text),
        _section("SASS FEATURES", sass_features),
        _section("ATTEMPT DIFF", attempt_diff),
        _section("CANDIDATE EVIDENCE", candidate_evidence),
        _section("PROFILE DELTAS", metric_table or "(no comparable metrics)"),
        _section("MEASURED EVIDENCE", evidence or "- (not provided)"),
        _section("KERNEL CODE", _clip_code(code) if code else ""),
        _section(
            "TEST HARNESS CONTRACT",
            _harness_contract_text(driver_code) if driver_code else "",
        ),
        _section("TARGET GPU", f"```\n{gpu_info}\n```" if gpu_info else ""),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "KEEP: <claimed strategy name>   (when the claim stands)\n"
            "or\n"
            "STRATEGY: <one candidate strategy name from RELABEL CANDIDATES>\n"
            "EVIDENCE: <2-4 sentences citing the features, diff and metrics>\n"
            "Put the chosen header on the first line and EVIDENCE on the next "
            "line; no markdown fences.",
        ),
    ]
    return _make_prompt("commit_audit", sections)


def build_mechanism_review_prompt(
    kb: KnowledgeBase | None = None,
    *,
    technique_name: str = "",
    strategy_text: str = "",
    diff_text: str = "",
    diff_stat: str = "",
    strategy_name: str = "",
    witness_text: str = "",
    sass_features: str = "",
    source_code: str = "",
    evidence: str = "",
    gpu_info: str = "",
) -> Prompt:
    """Review whether a strategy's mechanism is implemented.

    Supports the source-diff review shape (technique_name/strategy_text/
    diff_text) and the earlier witness/SASS shape (strategy_name/...).
    """
    if technique_name or diff_text:
        sections = [
            _section(
                "ROLE",
                "You are reviewing whether a CUDA kernel implements the named "
                "optimization strategy. Judge only the mechanism the unified "
                "diff applies, not speed.",
            ),
            _section(
                "STRATEGY",
                f"- Strategy: {technique_name}\n"
                f"- Strategy document:\n{strategy_text or '(not available)'}",
            ),
            _section("DIFF STAT", diff_stat),
            _section(
                "DIFF AGAINST BASE",
                _clip_text(diff_text) if diff_text else "(no diff available)",
            ),
            _section(
                "RESPONSE FORMAT",
                "Respond STRICTLY with the verdict word on the first line, "
                "followed by the reason on the next lines (no other text):\n"
                "IMPLEMENTED\n"
                "<one or two sentences citing the diff>\n"
                "or\n"
                "NOT_IMPLEMENTED\n"
                "<one or two sentences citing what is missing>\n"
                "or\n"
                "UNCLEAR\n"
                "<one or two sentences on why it cannot be judged>\n"
                "Do not put a key or prefix before the verdict word.",
            ),
        ]
        return _make_prompt("mechanism_review", sections)
    sections = [
        _section(
            "ROLE",
            "You are reviewing whether a CUDA kernel implements the named "
            "optimization strategy. Judge only the mechanism, not speed.",
        ),
        _section(
            "STRATEGY AND WITNESS",
            f"- Strategy: {strategy_name}\n"
            f"- Expected mechanism witness: {witness_text or '(none)'}",
        ),
        _section("SASS FEATURES", sass_features or "(no SASS dump available)"),
        _section("MEASURED EVIDENCE", evidence or "- (not provided)"),
        _section("KERNEL SOURCE", _clip_code(source_code)),
        _section("TARGET GPU", f"```\n{gpu_info}\n```" if gpu_info else ""),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "VERDICT: IMPLEMENTED|NOT_IMPLEMENTED|UNCLEAR\n"
            "REASON: <one or two sentences>\n"
            "Use exactly these keys, one per line; no markdown fences.",
        ),
    ]
    return _make_prompt("mechanism_review", sections)


def build_reformat_prompt(
    *,
    code: str,
    previous_response: str = "",
    technique_name: str = "",
    target_kernel: str = "",
    driver_code: str = "",
    format_issue: str = "",
) -> Prompt:
    """Ask for one complete code block; this is not a repair attempt."""
    intro = (
        "RESPONSE FORMAT RETRY: Your previous reply did not contain one "
        f"complete {CODE_BLOCK_MARKER} code block. Nothing was compiled or "
        "validated; there is no new error to fix. Preserve the optimization "
        "you already applied."
    )
    sections = [
        _section("ROLE", intro),
        _section(
            "PREVIOUS RESPONSE",
            _clip_text(previous_response) if previous_response else "",
        ),
        _section(
            "TECHNIQUE",
            f"Technique: {technique_name}" if technique_name else "",
        ),
        _section(
            "TARGET KERNEL",
            target_kernel,
        ),
        _section(
            "HARNESS CONTRACT",
            _harness_contract_text(driver_code) if driver_code else "",
        ),
        _section("CURRENT KERNEL", _kernel_text(code)),
        _section(
            "LIBRARY BAN",
            "Preserve the kernel-only constraint: do NOT use torch/ATen or "
            "any vendor library. Use plain CUDA, the C++ standard library, "
            "intrinsics, and inline PTX.\n"
            + FORBIDDEN_LIBRARIES,
        ),
        _section("FORMAT PROBLEM", _format_problem(format_issue)),
        _section(
            "RESPONSE FORMAT",
            code_block_rule()
            + " No explanations. Use the previous response as the intended "
            "code when possible; do not discard the optimization you already "
            "applied. Keep the launch_gpu_implementation signature "
            "byte-for-byte identical to the harness contract.",
        ),
    ]
    return _make_prompt("reformat", sections)



