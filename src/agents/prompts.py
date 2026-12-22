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
                " profiler signals / code evidence: "
                f"{bottleneck.profiler_signals}"
                )
    return lines
def render_bottleneck_menu(kb: KnowledgeBase, route: Route | str) -> str:
    route = Route(route)
    bottlenecks = list(kb.bottlenecks_for_route(route))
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
        lines.append(f" - {technique.name}: {technique.description}")
        doc = kb.strategy_doc(technique.name)
        short = _short_strategy_excerpt(doc)
        if short:
            lines.append(" Applicability:")
            lines.append(_indent(short))
            return "\n".join(lines)
def render_combination_menu(combinations) -> str:
    """Render the given combination recipes (already screened by the caller)."""
    lines = []
    for combination in combinations:
        lines.append(
            f" - {combination.name}: "
            f"{' -> '.join(combination.members)}"
            )
        short = _short_combination_excerpt(combination)
        if short:
            lines.append(" Applicability:")
            lines.append(_indent(short))
            return "\n".join(lines)
def render_strong_signatures(kb: KnowledgeBase) -> str:
    """Compact historical NCU signatures with the mechanism/threshold note."""
    rules = kb.bind_rules()
    if not rules:
        return ""
    lines = [
        "STRONG SIGNATURES (check before the category menu):",
        " source: historical company experiments on H100. Use these rules "
        "as priors, weighing their two parts differently: the mechanism "
        "transfers across GPUs and is strong; for the numeric threshold the "
        "direction usually carries over, so near a boundary re-verify "
        "against this target's own measured ratios.",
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
    return "\n".join(f" - {line}" for line in lines)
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
def _profile_without_advice(ncu_summary: str) -> str:
    """Drop the NCU rule-engine advice block for the generation prompt.
    The advice ("SOLBottleneck: ...") tells the model which bottleneck to
    look for and which strategies to consider — a selection-layer concern.
    By generation time the diagnosis and the technique are already fixed,
    so the advice can only invite a different plan than the one being
    applied. Diagnosis and technique prompts keep the full summary.
    """
    marker = "\nNCU ADVICE:\n"
    cut = ncu_summary.find(marker)
    if cut == -1:
        return ncu_summary
    return ncu_summary[:cut].rstrip("\n")
_NCU_SIGNAL_KEY = (
    "- Stall: LG throttle (global/local load-store queue full) high: LSU/L1 "
    "queue pressure. Use lsu_wavefront_bound when LSU global/local "
    "wavefronts or Global load coalescing (sectors/request) show "
    "transaction inefficiency; otherwise consider memory_latency_bound.\n"
    "- Stall: MIO throttle (shared-memory/special-math queue full) high: "
    "shared-memory, special-math, or branch queue pressure; check Shared "
    "memory bank conflicts and LSU shared wavefronts (memory_bank_conflicts "
    "or shared_memory_bandwidth_saturated).\n"
    "- Stall: math pipe throttle (execution pipe busy) high: a math pipe is "
    "saturated; compute_throughput_saturated. Identify the pipe in the Pipe "
    "Utilization group (Tensor core utilization, FP16 pipe utilization, FMA "
    "(FP32) pipe utilization, ALU (integer) pipe utilization, XU (special "
    "function) pipe utilization, FP64 (double) pipe utilization).\n"
    "- Stall: no instruction (fetch / instruction cache) high: instruction "
    "fetch / I-cache; use instruction_cache_bound unless Waves per SM is "
    "below 1 (then insufficient_parallelism is also plausible).\n"
    "- Stall: IMC miss (constant cache) high: constant-cache misses; use "
    "instruction_cache_bound when the hot path reads __constant__, otherwise "
    "memory_latency_bound.\n"
    "- Stall: membar (memory fence) high: device-scope memory fences / cache "
    "invalidation; use memory_fence_bound, not synchronization_bound (which "
    "is a CTA barrier). Device memory barrier requests is the matching "
    "counter.\n"
    "- Stall: drain (pending stores at exit) high: stores pending at kernel "
    "exit; memory_bandwidth_saturated or a tail/wave effect.\n"
    "- Stall: branch resolving high: branch/PC overhead; "
    "thread_divergence_high. Check Uniform branch targets.\n"
    "- L2 atomic sectors (global atomics) high: atomic contention; use "
    "atomic_contention.\n"
    "- Local memory load sectors (register spills) / Local memory store "
    "sectors (register spills) nonzero or high, or Local load instructions "
    "(register spills) / Local store instructions (register spills) above "
    "zero: register spills; use local_memory_spill."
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
    ) -> Prompt:
    """Kernel-route bottleneck diagnosis (STEP 1 code, STEP 2 NCU).
    ``profiler_digest`` is the deterministic profile digest; the digest is
    an empty string when the caller has none; ``shortlist`` additionally asks
    for a confidence and up to two ranked alternatives.
    """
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
    sections = [
        _section(
        "ROLE",
        "You are a GPU performance analyst diagnosing a KERNEL bottleneck. "
        "The kernel dominates end-to-end time; a detailed NCU profile of "
        "the most time-consuming kernel is always provided.",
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
        "AVAILABLE BOTTLENECK CATEGORIES",
        render_bottleneck_menu(kb, Route.KERNEL),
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
            else:
                continue
        if current is not None:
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
        _section("MEASURED EVIDENCE", evidence),
        _section("REMAINING ROOM", remaining_room),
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
    large_step: bool = False,
    sample_index: int = 0,
    sample_count: int = 1,
    ) -> Prompt:
    """Generate one candidate. Strategy-matched anti-cheat is injected."""
    cheating = kb.match_cheating(technique_name)
    example_warning = (
        "Any code example inside the technique document is a "
        "WHOLE-KERNEL illustration for context only — adapt only the "
        "technique's idea to this file; do not copy example "
        "scaffolding (entry functions, harness setup) into the file."
        if "## Code Example" in generation_excerpt
        else ""
        )
    if large_step:
        role_text = (
            "You are an expert CUDA kernel engineer. Synthesize a new "
            "implementation from scratch for this operator (clean-slate "
            "large step): you may choose a different algorithm or "
            "architecture — independently select an algorithm family such "
            "as a tensor-core family — instead of preserving the current "
            "implementation's structure. Do not inherit the old code's "
            "structural assumptions, memory layout, tiling, or launch "
            "geometry. Implement only the named optimization strategy's "
            "mechanism. Write a COMPLETE kernel file from zero, keeping "
            "the exact launch_gpu_implementation signature and the "
            "driver/test-harness behavior."
        )
        current_kernel_text = (
            "withheld — clean-slate large step; do not copy or rely on any "
            "previous implementation"
        )
        attempt_diff_text = ""
        continuation_text = ""
        attempt_context_text = ""
        failure_notes_text = ""
        large_step_section = _section(
            "LARGE STEP (CLEAN-SLATE SYNTHESIS)",
            "CURRENT KERNEL: withheld — clean-slate large step; do not copy "
            "or rely on any previous implementation\n\n"
            "Synthesize a new implementation from scratch. Independently "
            "select an algorithm family (for example a tensor-core family "
            "such as TF32/MMA) and architecture that best realizes the "
            "named strategy for this diagnosed bottleneck. Do not inherit "
            "the old code's structural assumptions, memory layout, tiling, "
            "or launch geometry, and do not assume the previous kernel's "
            "structure can be extended. You must still satisfy the exact "
            "TEST HARNESS contract, launch_gpu_implementation signature, "
            "input/output dtype, accumulation precision, and tolerance "
            "requirements below.",
        )
    else:
        role_text = (
            "You are an expert CUDA optimization engineer. Apply exactly the "
            "following optimization strategy to the current kernel. The "
            "diagnosis and measured evidence tell you what to optimize; the "
            "strategy document tells you how."
        )
        current_kernel_text = _kernel_text(code)
        attempt_diff_text = attempt_diff
        continuation_text = continuation_analysis
        attempt_context_text = attempt_context
        failure_notes_text = failure_notes
        large_step_section = None
    sample_diversity_section = None
    if sample_count > 1:
        sample_diversity_section = _section(
            "SAMPLE DIVERSITY",
            f"This is sample {sample_index + 1} of {sample_count} "
            "independently generated candidates for this step. Make this "
            "implementation structurally distinct from the other samples: "
            "vary the algorithm structure, memory layout, tiling, "
            "pipelining, or launch geometry instead of making cosmetic "
            "edits. Do not produce K isomorphic kernels with the same "
            "structure.",
        )
    sections = [
        _section(
        "ROLE",
        role_text,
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
        f"OPTIMIZATION STRATEGY: {technique_name}\n\n{generation_excerpt}\n\n"
        "STRATEGY FIDELITY — this is a contract, not a suggestion:\n"
        "- Implement THIS strategy and only this strategy. Do not pick a "
        "different or additional optimization you think is better; the "
        "selection was made by the loop, not by you.\n"
        "- If you believe another strategy would be faster, ignore that "
        "belief: a candidate that gains speed through a different "
        "mechanism than the named strategy is a FAILED attempt even "
        "when it is faster and correct.\n"
        "- Do not silently substitute a related technique (e.g. another "
        "data-movement or compute path) for the named one, and do not "
        "bundle extra optimizations into the same change.\n"
        "- If the strategy cannot be applied to this kernel, still "
        "produce the closest faithful implementation; the loop's "
        "analysis will judge the result — do NOT fall back to an "
        "unrelated strategy on your own.",
        ),
        _section(
        "PREVIOUS ATTEMPT ON THIS TECHNIQUE",
        (_previous_attempt_intro(attempt_close) + attempt_diff_text)
        if attempt_diff_text
        else "",
        ),
        _section(
        "CONTINUATION: WHY THIS STRATEGY AGAIN",
        continuation_text,
        ),
        _section(
        "PREVIOUS ATTEMPTS WITH THIS TECHNIQUE",
        attempt_context_text,
        ),
        _section(
        "RECENT FAILURES ON THIS OPERATOR",
        (
        "Recent attempts on this operator fell short or failed. These "
        "are facts about implementations, not a verdict on this "
        "technique; do not repeat the same mistake:\n" + failure_notes_text
        )
        if failure_notes_text
        else "",
        ),
        _section("EXAMPLE WARNING", example_warning),
        sample_diversity_section,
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
        f"```\n{_profile_without_advice(ncu_summary)}\n```"
        if ncu_summary
        else "",
        ),
        _section("CURRENT KERNEL", current_kernel_text),
        _section("TEST HARNESS", _harness_contract_text(driver_code)),
        _section(
        "TARGET GPU",
        f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        large_step_section,
        _section(
        "HARD CONSTRAINTS",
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
    ) -> Prompt:
    """Repair one failing candidate.
    The signature deliberately has no strategy, bottleneck, NCU, history, or
    anti-cheat parameter: those cannot leak into the request. Route and
    target kernel only define the allowed modification scope. The rule pass
    has already classified the error and cut a bounded report; one request
    per failed attempt carries the error report, the guidance and the
    pitfalls.
    """
    repair_contract = (
        "Your job is to fix the defect ONLY:\n"
        "- Do NOT rewrite, restructure, or 'improve' the implementation.\n"
        "- Do NOT revert optimizations to a simpler, unoptimized version just "
        "to make it compile or pass.\n"
        "- Do NOT swap the kernel's optimization strategy for a different one "
        "while fixing the defect: this kernel is an implementation of a "
        "specific named strategy chosen by the loop. Repair what is there; "
        "do not re-optimize it by another route.\n"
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
def _clip_code(code: str, max_chars: int = 14000) -> str:
    """A kernel for the decision prompt, clipped head+tail on overflow.
    The decision needs to read the code, not rewrite it, so the clip
    keeps the entry point and the hot-loop end (where the diff usually
    lands) rather than failing the section.
    """
    code = (code or "").strip()
    if not code:
        return ""
    return _clip_text(code, max_chars)
def build_continuation_prompt(
    *,
    technique_name: str,
    bottleneck: str,
    attribution_text: str,
    mechanism_text: str,
    metric_table: str,
    attempt_summary: str,
    attempt_diff: str = "",
    strategy_text: str = "",
    candidate_evidence: str = "",
    candidate_code: str = "",
    failure_notes: str = "",
    ) -> Prompt:
    """Ask whether this strategy is worth one more generation attempt.
    Shown after every correct-but-uncommitted candidate, whatever its
    speed: even a landed-but-unmoving mechanism may be an
    implementation-detail defect a FIX can address, and a saturated
    speed-of-light metric may not be a true ceiling. Only the round
    budget is enforced by the loop. The model sees the same evidence
    the loop saw — the attribution verdict, the SASS mechanism check,
    the source diff of the attempt, and the profile comparison — and
    answers one bounded question; the step plan (diagnosis, strategy)
    is not reopened here.
    """
    sections = [
        _section(
        "ROLE",
        "A CUDA optimization attempt was generated, validated, and "
        "measured, but did not clear the commit gate. Your job is to "
        "find WHY this correct implementation did not gain "
        "performance, and from that cause decide whether ONE more "
        "generation attempt with this same strategy is worth a step, "
        "or whether the loop should move on to a new diagnosis and "
        "strategy. You are not choosing a strategy here; the strategy "
        "is fixed. You are diagnosing the failure and judging whether "
        "it is fixable within this strategy.",
        ),
        _section(
        "ATTEMPT",
        f"Strategy: {technique_name}\nDiagnosed bottleneck: {bottleneck}\n"
        + attempt_summary,
        ),
        _section(
        "ANALYSIS METHOD",
        "Work through the evidence in this order and name the causal "
        "chain explicitly:\n"
        "1. MECHANISM CHECK — did the strategy's mechanism reach the "
        "compiled code? If not, the idea was never tested; that is a "
        "generation defect, and a retry that implements the mechanism "
        "is justified.\n"
        "2. SOURCE DIFF — where did the change land? A mechanism that "
        "landed outside the hot path, on a fraction of the work, or "
        "alongside a regression it introduced, explains a null or "
        "negative result.\n"
        "3. METRIC COMPARISON — did the diagnosed bottleneck's own "
        "metrics move? A mechanism that landed and moved nothing acts "
        "on something other than this bottleneck — or was landed with "
        "an implementation detail (wrong placement, wrong granularity, "
        "wrong shape) that blunted it; the diff tells which.\n"
        "4. Limit — when the mechanism landed, the metrics moved the "
        "right way, and the kernel is still at the gate, the "
        "implementation may be near the limit of this base — but check "
        "the speed-of-light number critically: it is a measured "
        "throughput share, not a proven physical ceiling, and a "
        "structural change can still move it.\n"
        "State which step of the chain the failure sits at, then "
        "decide from it.",
        ),
        _section("ANALYSIS", attribution_text),
        _section("MECHANISM CHECK", mechanism_text),
        _section(
        "SOURCE DIFF (base -> candidate)",
        attempt_diff,
        ),
        _section(
        "CANDIDATE MEASUREMENT EVIDENCE",
        candidate_evidence,
        ),
        _section("METRIC COMPARISON", metric_table),
        _section(
        "STRATEGY REFERENCE",
        strategy_text,
        ),
        _section(
        "CANDIDATE CODE (the kernel that was measured)",
        (
        "The full candidate kernel. The BASE it started from differs "
        "only by the SOURCE DIFF above — every '-' diff line is a "
        "base-only line, every context line is shared. Read the "
        "diff against this code to place the change.\n\n"
        if candidate_code
        else ""
        )
        + _clip_code(candidate_code),
        ),
        _section(
        "RECENT FAILURES",
        failure_notes,
        ),
        _section(
        "DECISION RULES",
        "- Answer CONTINUE: yes when your causal chain ends at a "
        "concrete fixable defect: the mechanism never reached the "
        "code, landed where it cannot matter, landed with a blunting "
        "implementation detail, or the previous attempt was one "
        "implementation among several the strategy allows.\n"
        "- Answer CONTINUE: no when your causal chain ends at the "
        "limit — the strategy acted fully and the kernel is at its "
        "measured ceiling — or at the base kernel's structure, which "
        "this strategy cannot change. Weigh the ceiling claim against "
        "the evidence: a high throughput share alone is not proof.\n"
        "- The FIX is your actionable analysis: name the concrete "
        "change (what, where in the code, why it addresses the "
        "cause), not a restatement of the problem. It is saved and "
        "handed to the next generation request, so write it for the "
        "generator to execute. Required only when you answer yes.\n"
        "- A yes earns exactly one more generation attempt, not a "
        "budget of them; the FIX line must make it count.",
        ),
        _section(
        "RESPONSE FORMAT",
        "CAUSE: <one or two sentences naming the causal chain — which "
        "link failed: mechanism missing / misplaced in the diff / "
        "bottleneck unmoved / at the physical limit>\n"
        "DECISION: CONTINUE: yes or CONTINUE: no\n"
        "FIX: <only when yes — the concrete optimization the next "
        "attempt should make, with what and where (cite candidate "
        "line numbers from the diff or the code) and why it "
        "addresses the cause>",
        ),
        ]
    return _make_prompt("continue", sections)
def build_mechanism_review_prompt(
    *,
    technique_name: str,
    strategy_text: str,
    diff_text: str,
    diff_stat: str,
    ) -> Prompt:
    """Ask whether the diff actually implements the strategy's mechanism.
    Used only for techniques with no machine-code witness (host-side APIs,
    launch shapes, pure schedule changes): SASS cannot answer, so the model
    reads the source-level change against the strategy's implementation
    notes and judges whether the diff is the strategy or something else.
    The answer feeds the attribution record as ``source_review``.
    """
    sections = [
        _section(
        "ROLE",
        "A CUDA optimization attempt claims to apply the strategy "
        f"'{technique_name}'. The strategy has no machine-code "
        "witness, so the check is on the source: compare the diff "
        "against the strategy's implementation notes and decide "
        "whether the changed lines ARE the strategy's mechanism, or "
        "whether the diff is unrelated to it.",
        ),
        _section(
        "STRATEGY",
        f"Technique: {technique_name}\n\n{strategy_text}",
        ),
        _section("DIFF STATISTICS", diff_stat),
        _section(
        "DIFF (base -> candidate)",
        diff_text,
        ),
        _section(
        "JUDGEMENT RULES",
        "- Answer IMPLEMENTED when the changed lines carry the "
        "strategy's mechanism: the constructs its implementation "
        "notes name are introduced, removed, or restructured in the "
        "diff itself.\n"
        "- Answer NOT_IMPLEMENTED when the diff does not contain the "
        "strategy's changes: cosmetic edits, comments, a different "
        "optimization, or an unchanged hot path.\n"
        "- Answer UNCLEAR only when the diff is too small or the "
        "mechanism cannot be located; do not use it to avoid a "
        "judgement.\n"
        "- Judge the DIFF, not the whole file: the strategy may "
        "already have been present in the base; what is asked is "
        "whether THIS attempt applied it.",
        ),
        _section(
        "RESPONSE FORMAT",
        "First line: 'IMPLEMENTED', 'NOT_IMPLEMENTED', or 'UNCLEAR'.\n"
        "Then one short paragraph (at most 5 lines) naming the diff "
        "lines that are (or are not) the strategy's mechanism.",
        ),
        ]
    return _make_prompt("mechanism_review", sections)
def build_commit_audit_prompt(
    *,
    technique_name: str,
    bottleneck: str,
    speedup: float,
    rule_audit: str,
    candidate_features: dict,
    base_features: dict,
    newcomers: list,
    relabel_candidates: list,
    strategy_text: str,
    attempt_diff: str,
    candidate_evidence: str,
    metric_table: str,
    ) -> Prompt:
    """Ask what strategy actually produced a mismatched commit.
    The rules already ran first: the claimed strategy's witness is absent
    from the committed code, the diff's SASS features name the mechanisms
    that appeared, and the witness map's inversion offers relabel
    candidates. What the rules cannot do is decide between the remaining
    candidates (a shared witness serves many strategies) or recognize a
    mechanism with no SASS witness at all (a schedule change, a launch
    shape, a mathematical rewrite). The model reads the same evidence the
    no-commit analysis sees and names the strategy the speedup actually
    came from — or upholds the original label if the rules misjudged.
    """
    sections = [
        _section(
        "ROLE",
        "A committed CUDA optimization claimed to apply the strategy "
        f"'{technique_name}'. The rule-based audit could not confirm "
        "that claim: the strategy's machine-code witness is absent "
        "from the committed code. Determine which strategy actually "
        "produced this speedup. The commit stands either way — the "
        "speedup is real; only the attribution label is in question, "
        "and the loop's later decisions read that label.",
        ),
        _section(
        "ATTEMPT",
        f"Claimed strategy: {technique_name}\n"
        f"Diagnosed bottleneck: {bottleneck}\n"
        f"Measured speedup: {speedup:.3f}x (committed)\n\n"
        f"Rule audit findings:\n{rule_audit}",
        ),
        _section(
        "SASS WITNESS COMPARISON",
        "Base mechanisms: "
        + (", ".join(
        k for k, v in (base_features or {}).items() if v
        ) or "(none)")
        + "\nCommitted-code mechanisms: "
        + (", ".join(
        k for k, v in (candidate_features or {}).items() if v
        ) or "(none)")
        + "\nNewly introduced by this diff: "
        + (", ".join(newcomers) or "(none)"),
        ),
        _section(
        "RULE RELABEL CANDIDATES",
        "\n".join(f"- {name}" for name in relabel_candidates)
        or "(the rules found no specific witness to map back)",
        ),
        _section(
        "STRATEGY REFERENCE (the claimed strategy)",
        strategy_text,
        ),
        _section(
        "SOURCE DIFF (base -> committed)",
        attempt_diff,
        ),
        _section(
        "CANDIDATE MEASUREMENT EVIDENCE",
        candidate_evidence,
        ),
        _section("METRIC COMPARISON", metric_table),
        _section(
        "JUDGEMENT RULES",
        "- Name the strategy the speedup actually came from, judging "
        "the diff against what each candidate strategy prescribes.\n"
        "- The rule candidates are ranked by witness specificity, but "
        "a shared witness cannot discriminate: read the diff to "
        "choose inside the family.\n"
        "- If the change has no SASS witness (a schedule change, a "
        "launch shape, an algorithmic rewrite, a tuning constant), "
        "name the strategy family from the diff's shape instead.\n"
        "- If the diff genuinely applies the claimed strategy through "
        "a route the witness missed, say so and uphold the original "
        "label.",
        ),
        _section(
        "RESPONSE FORMAT",
        "STRATEGY: <the strategy the speedup actually came from, or "
        "'KEEP: <original>' to uphold the claim>\n"
        "EVIDENCE: <one short paragraph (at most 5 lines): the diff "
        "lines that carry the winning strategy's mechanism>",
        ),
        ]
    return _make_prompt("commit_audit", sections)
