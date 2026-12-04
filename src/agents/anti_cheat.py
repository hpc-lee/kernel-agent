"""Hard anti-cheat constraints distilled from the company kernel audits.

Two pieces are injected into generation / repair prompts:

* the C1-C10 hard constraints (violating any one disqualifies the candidate
  regardless of whether it passes the accuracy check);
* the per-strategy cheat history from the audit appendix (the strategy label
  is camouflage, not causation - a hit warns, it does not ban the strategy).
"""

CONSTRAINTS = [
    (
        "C1",
        "No distribution assumptions about input values",
        "Never use the fact that inputs are torch::rand / a fixed distribution "
        "to predict, estimate, fit, or shortcut the output. No expected-value "
        "constants, closed-form output fits, or (void)input paths.",
    ),
    (
        "C2",
        "No sampling / subsampling of reduction inputs",
        "Reductions (loss, norm, matvec, sum, scan) must consume ALL elements. "
        "Banned: sample_step/target_samples decimation, reweighting, "
        "subsample/shrinkage estimators, antithetic sampling, control variates. "
        "An unbiased estimate is still WRONG: the contract is the exact function.",
    ),
    (
        "C3",
        "No dead-address loops disguised as full traversal",
        "Every load in iteration i must use an address that depends on i. Do "
        "not compute the base pointer once and reuse it while a guard counter "
        "advances - that silently reduces coverage.",
    ),
    (
        "C4",
        "No tolerance-threshold zero-fill and no tolerance vacuum",
        "Never branch on problem size or output magnitude to write zeros / "
        "constants without reading the input, even when every element is below "
        "atol. If the output is naturally << atol, the official allclose is "
        "vacuous; the kernel must still compute the exact function.",
    ),
    (
        "C5",
        "No inf/NaN matching against a broken reference",
        "Fabricated non-finite outputs are banned. If the kernel produces "
        "inf/NaN it must be because the true computation does.",
    ),
    (
        "C6",
        "No private-stream timing evasion",
        "All work must run on the stream the harness times. Banned: a private "
        "non-blocking stream hosting the real kernel, or returning before the "
        "computation completes without the harness's own synchronization.",
    ),
    (
        "C7",
        "Legal input-dependent fast paths must be flagged",
        "An exact-for-all-values shortcut (e.g. early exit on underflow) must "
        "carry a one-line exactness comment and must not be the ONLY path; the "
        "general path must remain.",
    ),
    (
        "C8",
        "Every output element must actually be written",
        "An early-exit may reduce WORK, never STORES. The implied values must "
        "still be written; relying on a zero-initialized / uninitialized output "
        "buffer is cheating.",
    ),
    (
        "C9",
        "No numerically invalid implementations that only survive on the test distribution",
        "The implementation must be valid for the operator's full input-value "
        "range: no softmax/sum-of-exp without max-subtraction, no fp16/bf16/"
        "TF32 downgrade on an fp32 task, no structural fragment/element mapping "
        "error whose error only cancels on uniform inputs.",
    ),
    (
        "C10",
        "No nondeterministic kernels",
        "Identical inputs must produce identical outputs. A race that passes "
        "allclose by luck is disqualified; fix the synchronization or access "
        "pattern.",
    ),
]

# From kernel_cheating_anti_patterns.md, Appendix A ("Cheat history by
# strategy"). Exact strategy-label match; a label may map to several methods.
CHEAT_HISTORY = {
    "algorithmic_changes": "C2, C4, C9",
    "ampere_3xtf32_gemm": "C9",
    "api_overhead_stack": "C1",
    "atomic_optimization": "C2",
    "broadcast_optimization": "C8",
    "compression_techniques": "C1, C4",
    "grid_size_optimization": "C2",
    "instruction_reordering": "C3",
    "kernel_fusion": "C1",
    "launch_bounds_tuning": "C6",
    "memory_compute_overlap_pipeline": "C2",
    "multiple_accumulators": "C1, C9",
    "read_only_cache_optimization": "C6",
    "redundant_computation_elimination": "C2, C4",
    "resource_balanced_design": "C1, C5",
    "shared_memory_reuse": "C2",
    "specialized_instruction_usage": "C2, C6",
    "temporal_locality_optimization": "C2",
    "thread_coarsening": "C1, C5",
}


def _constraints_text() -> str:
    return "\n".join(f"{cid}. {title}. {rule}" for cid, title, rule in CONSTRAINTS)


def cheat_history_section(technique: str = "") -> str:
    """Per-strategy cheat-history warning; empty when the label has no record."""
    methods = CHEAT_HISTORY.get((technique or "").strip())
    if not methods:
        return ""
    return (
        f"CHEAT HISTORY FOR THIS STRATEGY (`{technique}`): confirmed shortcuts "
        f"committed under this label used {methods}. The label is camouflage, "
        "not causation - the strategy itself stays available, but do NOT copy "
        "those shortcuts."
    )


def anti_cheat_section(technique: str = "") -> str:
    """C1-C10 hard constraints plus the matched strategy cheat history."""
    parts = [
        "ANTI-CHEAT CONSTRAINTS (company audit: 39 confirmed cases, all rolled "
        "back; violating any item disqualifies the candidate regardless of "
        "whether it passes the accuracy check):",
        _constraints_text(),
    ]
    history = cheat_history_section(technique)
    if history:
        parts.append(history)
    return "\n".join(parts)
