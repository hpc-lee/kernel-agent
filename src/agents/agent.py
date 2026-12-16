"""Single-shape KernelAgent: initialize / run / commit state machine."""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..config import config
from . import (
    artifacts,
    cheating_guard,
    mechanism,
    reference,
    selection,
)
from .adapters import load_gpu_info
from .errors import NetworkError, NcuError, ServiceUnavailableAbort
from .execution import (
    KernelEvaluator,
    classify_error,
    classify_failure,
    extract_error_report,
)
from .knowledge import KnowledgeBase
from .llm import ChatModel, OpenAIChatModel
from .profiling import KernelProfiler
from .resume import (
    ResumeError,
    RunState,
    load_state,
    replay_history,
    save_state,
    verify_identity,
)

__all__ = ["KernelAgent", "COMMIT_SPEEDUP_THRESHOLD"]

COMMIT_SPEEDUP_THRESHOLD = config.COMMIT_SPEEDUP_THRESHOLD
# The diff of a technique's previous attempt is shown to the model only when
# that attempt reached at least this share of its base version's speed. An
# experience taken from a much weaker attempt is more likely to mislead than
# to help (MetaKernelBench measures 54% harm against 11% help for skills whose
# source attempt ranked below the target's own attempt).
PREVIOUS_DIFF_MIN_SPEEDUP = 0.9


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class NameStats:
    attempts: dict = field(default_factory=dict)
    commits: dict = field(default_factory=dict)
    fails: dict = field(default_factory=dict)
    uncommitted: dict = field(default_factory=dict)


@dataclass
class FaultState:
    direction: int = 0
    ncu: int = 0
    ncu_deterministic: int = 0


@dataclass
class OutageState:
    step: int | None = None
    count: int = 0


@dataclass
class StaleRoundsState:
    rounds: int = 0
    diagnoses: list = field(default_factory=list)
    bottlenecks: list = field(default_factory=list)


@dataclass
class ContinuationState:
    strategy: str = ""
    kind: str = "single"
    choice_reason: str = ""
    excerpt: str = ""
    bottleneck: str = ""
    route: str = "kernel"
    operator_type: object = None
    diagnosis_reason: str = ""
    target_kernel: object = None
    fix: str = ""
    cause: str = ""
    used: int = 0
    budget: int = 0

    def as_dict(self) -> dict:
        if not self.strategy:
            return {}
        return {
            "strategy": self.strategy,
            "kind": self.kind,
            "choice_reason": self.choice_reason,
            "excerpt": self.excerpt,
            "bottleneck": self.bottleneck,
            "route": self.route,
            "operator_type": self.operator_type,
            "diagnosis_reason": self.diagnosis_reason,
            "target_kernel": self.target_kernel,
            "fix": self.fix,
            "cause": self.cause,
            "used": self.used,
            "budget": self.budget,
        }

    @classmethod
    def from_dict(cls, raw) -> "ContinuationState":
        if not isinstance(raw, dict):
            return cls()
        known = {
            name: raw[name]
            for name in (
                "strategy",
                "kind",
                "choice_reason",
                "excerpt",
                "bottleneck",
                "route",
                "operator_type",
                "diagnosis_reason",
                "target_kernel",
                "fix",
                "cause",
                "used",
                "budget",
            )
            if name in raw
        }
        try:
            return cls(**known)
        except TypeError:
            return cls()


@dataclass
class _LoopContext:
    current_code: str = ""
    current_e2e: float = 0.0
    measurement_cache: dict = field(default_factory=dict)


class KernelAgent:
    """Iterative knowledge-base-guided CUDA optimization agent (single shape)."""

    def __init__(
        self,
        agent_name: str,
        base_folder: Path,
        logger,
        model: str,
        gpu_model: str,
        gpu_sm: str,
        test_code_path: Path,
        init_code_path: Path,
        gpu_form_factor: str = "",
        *,
        knowledge: KnowledgeBase | None = None,
        chat: ChatModel | None = None,
        profiler: KernelProfiler | None = None,
        evaluator: KernelEvaluator | None = None,
    ):
        self.agent_name = agent_name
        self.base_folder = Path(base_folder)
        self.folder = self.base_folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.agent_logger = logger.bind(
            agent_name=self.agent_name, folder=str(self.folder)
        )
        self.model = model
        self.gpu_model = gpu_model
        self.gpu_sm = gpu_sm
        self.gpu_form_factor = gpu_form_factor

        self.test_code_path = Path(test_code_path)
        # Operator task directory name; identifies this run for resume and family lookup.
        self.operator_dir = self.test_code_path.parent.name
        candidate = self.test_code_path.parent / "ncu_driver.cpp"
        self.ncu_driver_path = candidate if candidate.exists() else None
        self._freeze_harness()
        self.test_code = self.test_code_path.read_text()
        self.init_code_path = Path(init_code_path)
        self.init_code = self.init_code_path.read_text()

        self.gpu_info = load_gpu_info(gpu_model, gpu_form_factor)
        # Measured time of an existing implementation of this operator, when
        # a reference table is configured; shown to the model as evidence.
        self.reference_ms = reference.load_reference_time(
            config.REFERENCE_TIMES_PATH, self.operator_dir
        )
        self.knowledge = knowledge or KnowledgeBase.load()
        self.chat = chat or OpenAIChatModel(
            model, self.agent_logger, trace_dir=self.folder
        )
        self.profiler = profiler or KernelProfiler(self.agent_logger)
        self.evaluator = evaluator or KernelEvaluator(
            self.test_code_path, gpu_sm, self.agent_logger
        )

        self.num_iterations = config.NUM_ITERATIONS
        self.initial_e2e = None
        self.current_e2e = None
        self.version_count = 0
        self.step_count = 0
        self.last_technique = None
        # Per-operator counters shown to the model; they never filter the menu.
        self.technique_stats = NameStats()
        self.bottleneck_stats = NameStats()
        self.last_bottleneck = None
        self.fault = FaultState()
        # Consecutive shared-service failures on one step. Unlike a code
        # defect, a dead service means every operator would fail, so a
        # sustained outage aborts the whole run.
        self.outage = OutageState()
        # State of the CURRENT code version; cleared on every commit, because
        # a new version is a new kernel with a new profile.
        self.tried_on_version: set[str] = set()
        # How often each entry produced a validated candidate on the current
        # version; an entry that keeps failing there is not offered again.
        self.version_attempts: dict[str, int] = {}
        self.lessons: list[str] = []
        # Cross-version per-technique attempt history. Survives commits:
        # a new code version does not erase what a strategy has measured.
        self.attempts: dict[str, dict] = {}
        # Correct, uncommitted candidates kept as alternative starting points.
        self.backups: list[dict] = []
        self.stale_state = StaleRoundsState()
        self._continuation = ContinuationState()
        self._continuation_fix_now: str = ""
        self._step_phase: str = "generate"
        # True when the driver cannot tell a correct kernel from an empty one.
        self.vacuous = False
        # Fixed for every GPU: 1.05x by default (config/env override for
        # experiments). No per-GPU calibration may change the commit gate.
        self.commit_gate = float(config.COMMIT_SPEEDUP_THRESHOLD)
        self._harness_changed_warned = False

    @property
    def technique_attempts(self):
        return self.technique_stats.attempts

    @technique_attempts.setter
    def technique_attempts(self, value):
        self.technique_stats.attempts = dict(value or {})

    @property
    def technique_commits(self):
        return self.technique_stats.commits

    @technique_commits.setter
    def technique_commits(self, value):
        self.technique_stats.commits = dict(value or {})

    @property
    def technique_fails(self):
        return self.technique_stats.fails

    @technique_fails.setter
    def technique_fails(self, value):
        self.technique_stats.fails = dict(value or {})

    @property
    def technique_uncommitted(self):
        return self.technique_stats.uncommitted

    @technique_uncommitted.setter
    def technique_uncommitted(self, value):
        self.technique_stats.uncommitted = dict(value or {})

    @property
    def bottleneck_attempts(self):
        return self.bottleneck_stats.attempts

    @bottleneck_attempts.setter
    def bottleneck_attempts(self, value):
        self.bottleneck_stats.attempts = dict(value or {})

    @property
    def bottleneck_commits(self):
        return self.bottleneck_stats.commits

    @bottleneck_commits.setter
    def bottleneck_commits(self, value):
        self.bottleneck_stats.commits = dict(value or {})

    @property
    def bottleneck_uncommitted(self):
        return self.bottleneck_stats.uncommitted

    @bottleneck_uncommitted.setter
    def bottleneck_uncommitted(self, value):
        self.bottleneck_stats.uncommitted = dict(value or {})

    @property
    def direction_failures(self):
        return self.fault.direction

    @direction_failures.setter
    def direction_failures(self, value):
        self.fault.direction = int(value or 0)

    @property
    def ncu_failures(self):
        return self.fault.ncu

    @ncu_failures.setter
    def ncu_failures(self, value):
        self.fault.ncu = int(value or 0)

    @property
    def ncu_deterministic_failures(self):
        return self.fault.ncu_deterministic

    @ncu_deterministic_failures.setter
    def ncu_deterministic_failures(self, value):
        self.fault.ncu_deterministic = int(value or 0)

    @property
    def _outage_step(self):
        return self.outage.step

    @_outage_step.setter
    def _outage_step(self, value):
        self.outage.step = value

    @property
    def _outage_count(self):
        return self.outage.count

    @_outage_count.setter
    def _outage_count(self, value):
        self.outage.count = int(value or 0)

    @property
    def stale_rounds(self):
        return self.stale_state.rounds

    @stale_rounds.setter
    def stale_rounds(self, value):
        self.stale_state.rounds = int(value or 0)

    @property
    def stale_round_diagnoses(self):
        return self.stale_state.diagnoses

    @stale_round_diagnoses.setter
    def stale_round_diagnoses(self, value):
        self.stale_state.diagnoses = list(value or [])

    @property
    def stale_bottlenecks(self):
        return self.stale_state.bottlenecks

    @stale_bottlenecks.setter
    def stale_bottlenecks(self, value):
        self.stale_state.bottlenecks = list(value or [])

    @property
    def continuation(self):
        return self._continuation.as_dict()

    @continuation.setter
    def continuation(self, value):
        self._continuation = ContinuationState.from_dict(value)

    def _freeze_harness(self) -> None:
        """Freeze the driver copy so every compile uses one harness version."""
        harness_dir = self.folder / "harness"
        harness_dir.mkdir(parents=True, exist_ok=True)
        source_driver = self.test_code_path
        frozen_driver = harness_dir / source_driver.name
        if source_driver.resolve() != frozen_driver.resolve():
            shutil.copyfile(source_driver, frozen_driver)
        source_ncu = self.ncu_driver_path
        frozen_ncu = None
        if source_ncu is not None:
            frozen_ncu = harness_dir / source_ncu.name
            if source_ncu.resolve() != frozen_ncu.resolve():
                shutil.copyfile(source_ncu, frozen_ncu)
        self.driver_source_path = source_driver
        self.ncu_driver_source_path = source_ncu
        self.test_code_path = frozen_driver
        self.ncu_driver_path = frozen_ncu
        self.driver_sha = _sha256_file(frozen_driver)
        self.ncu_driver_sha = (
            _sha256_file(frozen_ncu) if frozen_ncu is not None else None
        )
        (self.folder / "harness.json").write_text(
            json.dumps(
                {
                    "frozen_at": artifacts.now_str(),
                    "driver_source": str(source_driver),
                    "ncu_driver_source": (
                        str(source_ncu) if source_ncu is not None else None
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _refresh_commit_gate(self) -> None:
        """Re-read the fixed config gate (default 1.05x).

        Tests and wrappers may change the config after construction; no GPU
        property enters this value.
        """
        self.commit_gate = float(config.COMMIT_SPEEDUP_THRESHOLD)

    def _warn_if_harness_changed(self) -> None:
        """Warn once when the source harness changes during the run."""
        if self._harness_changed_warned:
            return
        changed = []
        sources = (
            ("driver.cpp", self.driver_source_path, self.driver_sha),
            ("ncu_driver.cpp", self.ncu_driver_source_path, self.ncu_driver_sha),
        )
        for label, source, frozen_sha in sources:
            if source is None:
                continue
            try:
                current_sha = _sha256_file(source)
            except OSError:
                changed.append(f"{label} is unreadable")
                continue
            if current_sha != frozen_sha:
                changed.append(label)
        if changed:
            self._harness_changed_warned = True
            self.agent_logger.warning(
                f"{', '.join(changed)} changed after the run started; the "
                "frozen copy under harness/ is still used for every compile."
            )

    # ------------------------------------------------------------------
    def _current_code_path(self) -> Path:
        if self.version_count <= 0:
            return self.init_code_path
        return self.folder / f"V{self.version_count - 1}" / "init.cu"

    def _best_committed(self) -> tuple[int, float]:
        """The fastest committed version, not necessarily the last commit."""
        path = self.folder / "versions.jsonl"
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, ValueError):
            rows = []
        best = None
        for row in rows:
            e2e = row.get("e2e_ms")
            if e2e is None:
                continue
            if best is None or float(e2e) < best[1]:
                best = (int(row.get("version", 0)), float(e2e))
        if best is None:
            return (
                self.version_count - 1,
                self.current_e2e or self.initial_e2e,
            )
        return best

    def _snapshot(self, next_step: int) -> RunState:
        current_e2e = (
            self.current_e2e
            if self.current_e2e is not None
            else self.initial_e2e
        )
        return RunState(
            schema=1,
            operator_dir=self.operator_dir,
            gpu_sm=self.gpu_sm,
            driver_sha=self.driver_sha,
            ncu_driver_sha=self.ncu_driver_sha,
            seed_sha=_sha256_file(self.init_code_path),
            num_iterations=self.num_iterations,
            commit_gate=float(self.commit_gate),
            next_step=next_step,
            version_count=self.version_count,
            current_code_sha=_sha256_file(self._current_code_path()),
            current_e2e=float(current_e2e),
            initial_e2e=float(self.initial_e2e),
            vacuous=bool(self.vacuous),
            ncu_failures=self.ncu_failures,
            ncu_deterministic_failures=self.ncu_deterministic_failures,
            attempts=dict(self.attempts),
            backups=list(self.backups),
            stale_bottlenecks=list(self.stale_bottlenecks),
            continuation=dict(self.continuation),
            stale_rounds=int(self.stale_rounds),
            stale_round_diagnoses=list(self.stale_round_diagnoses),
        )

    def _attempt_record(self, name: str) -> dict:
        return self.attempts.setdefault(
            name,
            {
                "attempts": 0,
                "commits": 0,
                "best_speedup": None,
                "best_step": None,
                "best_version": None,
                "last_speedup": None,
                "last_step": None,
                "last_kind": None,
                "last_code_path": None,
                "last_base_path": None,
                "last_code_step": None,
                "last_code_speedup": None,
                "last_code_kind": None,
            },
        )

    def _record_attempt(
        self,
        name: str,
        *,
        kind: str,
        speedup: float | None = None,
        committed: bool = False,
        version: int | None = None,
    ) -> None:
        """Update the cross-version record for one judged attempt."""
        record = self._attempt_record(name)
        record["attempts"] += 1
        record["last_speedup"] = speedup
        record["last_step"] = self.step_count
        record["last_kind"] = kind
        # best is the best MEASURED result, independent of the commit gate.
        # An uncommitted attempt has no version, so best_version stays None.
        if speedup is not None and (
            record["best_speedup"] is None
            or speedup > record["best_speedup"]
        ):
            record["best_speedup"] = speedup
            record["best_step"] = self.step_count
            record["best_version"] = version if committed else None
        if not committed:
            return
        record["commits"] += 1

    def _attempt_context(self, name: str) -> str:
        """Up to four lines of cross-version history for the generator."""
        record = self.attempts.get(name)
        if not record:
            return ""
        best = record.get("best_speedup")
        last = record.get("last_speedup")
        attempts = record.get("attempts", 0)
        commits = record.get("commits", 0)
        lines: list[str] = []
        if best is not None:
            version = record.get("best_version")
            version_text = (
                f" (version V{version})" if version is not None else ""
            )
            lines.append(
                f"best so far: {best:.3f}x at step "
                f"{record.get('best_step')}{version_text}"
            )
        if record.get("last_kind") is not None:
            step = record.get("last_step")
            if last is not None:
                lines.append(
                    f"last attempt: {last:.3f}x at step {step}, "
                    f"outcome {record['last_kind']}"
                )
            else:
                lines.append(
                    f"last attempt: at step {step}, "
                    f"outcome {record['last_kind']}"
                )
        lines.append(f"attempts: {attempts}, commits: {commits}")
        if best is not None and last is not None and best > 0:
            diff = abs(best - last) / best * 100
            if diff > 10:
                lines.append(
                    "hint: the best attempt differs from the last one by "
                    f"{diff:.0f}% - prefer building on the best direction "
                    "rather than rewriting"
                )
        return "\n".join(lines[:4])

    def _exhausted_entries(self) -> dict:
        """Entries not worth offering on this operator any more.

        ``MAX_ATTEMPTS_PER_VERSION`` counts validated candidates on the
        current code version and resets on every commit.
        ``MAX_ATTEMPTS_WITHOUT_COMMIT`` counts validated candidates since the
        entry's last commit (or since the operator started when it never
        committed), so it keeps working across version changes.
        """
        exhausted: dict[str, int] = {}
        version_limit = config.MAX_ATTEMPTS_PER_VERSION
        if version_limit > 0:
            for name, count in self.version_attempts.items():
                if count >= version_limit:
                    exhausted[name] = count
        operator_limit = config.MAX_ATTEMPTS_WITHOUT_COMMIT
        if operator_limit > 0:
            for name, count in self.technique_uncommitted.items():
                if count >= operator_limit:
                    exhausted[name] = max(exhausted.get(name, 0), count)
        return dict(sorted(exhausted.items()))

    def _refresh_stale_bottlenecks(self) -> None:
        limit = int(getattr(config, "MAX_ATTEMPTS_PER_BOTTLENECK", 0) or 0)
        if limit <= 0:
            self.stale_bottlenecks = []
            return
        self.stale_bottlenecks = sorted(
            name
            for name, count in self.bottleneck_uncommitted.items()
            if count >= limit
        )

    def _sass_counts_path(self) -> Path:
        return self.folder / "sass_counts.json"

    def _load_baseline_sass_counts(self):
        path = self._sass_counts_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data:
                return None, 0
            key = max(data, key=lambda item: int(item))
            entry = data[key]
            return dict(entry.get("counts") or {}), int(entry.get("total") or 0)
        except (OSError, ValueError, TypeError):
            return None, 0

    def _save_sass_counts(self, version: int, report) -> None:
        if (
            report is None
            or not getattr(report, "sass_ok", False)
            or not getattr(report, "total", 0)
        ):
            return
        path = self._sass_counts_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[str(version)] = {
            "counts": dict(report.counts),
            "total": int(report.total),
        }
        try:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            self.agent_logger.warning(
                f"could not persist SASS counts: {exc}"
            )

    def _backup_profile_summary(self, backup: dict) -> str:
        stored = backup.get("profile_path")
        if not stored:
            return ""
        try:
            payload = json.loads(
                (self.folder / stored).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return ""
        return payload.get("ncu_summary", "")

    def _step_base(self, choice, current_code: str, current_e2e: float) -> dict:
        """The code this attempt starts from: the incumbent or a backup."""
        incumbent_path = self._incumbent_path()
        base = {
            "code": current_code,
            "e2e_ms": current_e2e,
            "id": (
                f"V{self.version_count - 1}"
                if self.version_count > 0
                else "seed"
            ),
            "path": incumbent_path,
            "profile_summary": "",
            "backup": None,
        }
        if not getattr(config, "BACKUP_BASE", False) or not self.backups:
            return base
        expected = mechanism.witness_feature_names(
            mechanism.expected_features(choice.name)
        )
        if not expected:
            return base
        incumbent_features = mechanism.source_features(current_code)
        missing = [
            feature
            for feature in expected
            if not incumbent_features.get(feature)
        ]
        if not missing:
            return base
        for backup in sorted(self.backups, key=lambda item: item["e2e_ms"]):
            features = backup.get("features") or {}
            if not all(features.get(feature) for feature in expected):
                continue
            stored = backup.get("code_path")
            if not stored:
                continue
            path = self._attempt_path(stored)
            if not path.exists():
                continue
            self.agent_logger.info(
                f"Step {self.step_count}: starting from backup "
                f"{backup.get('source')} ({backup['e2e_ms']:.6f} ms) "
                f"because the incumbent lacks {', '.join(missing)}"
            )
            return {
                "code": path.read_text(encoding="utf-8"),
                "e2e_ms": float(backup["e2e_ms"]),
                "id": backup.get("source") or "backup",
                "path": path,
                "profile_summary": self._backup_profile_summary(backup),
                "backup": backup,
            }
        return base

    def _keep_backup(
        self, choice, validation, current_code: str, current_e2e: float, record
    ) -> None:
        """Keep a close, structurally different correct candidate as a base."""
        if not getattr(config, "BACKUP_BASE", False) or current_e2e <= 0:
            return
        if validation.e2e_ms > current_e2e / config.BACKUP_MIN_SHARE:
            return
        candidate_features = mechanism.source_features(validation.code)
        incumbent_features = mechanism.source_features(current_code)
        if not any(
            candidate_features[feature] and not incumbent_features[feature]
            for feature in mechanism.FEATURES
        ):
            return
        code_path = artifacts.save_attempt_code(
            self.folder,
            self.step_count,
            f"backup_{choice.name}",
            validation.code,
        )
        self.backups.append(
            {
                "code_path": code_path,
                "e2e_ms": validation.e2e_ms,
                "features": candidate_features,
                "source": f"step{self.step_count}_{choice.name}",
                "step": self.step_count,
                "profile_path": (record or {}).get("profile_path"),
            }
        )
        self.backups.sort(key=lambda item: item["e2e_ms"])
        del self.backups[config.BACKUP_LIMIT:]
        self.agent_logger.info(
            f"Step {self.step_count}: kept backup {self.backups[0]['source']} "
            f"({validation.e2e_ms:.6f} ms, "
            f"{config.BACKUP_LIMIT} max)"
        )

    def _prune_backups(self, incumbent_code: str, incumbent_e2e: float) -> None:
        """Keep backups that still add a mechanism and are close enough.

        A commit replaces the starting point. A backup from the old version
        remains usable only if the new incumbent still lacks one of its
        features and its time is within BACKUP_KEEP_SHARE of the new
        incumbent. Otherwise the old backups are discarded.
        """
        if (
            not getattr(config, "BACKUP_BASE", False)
            or incumbent_e2e <= 0
        ):
            self.backups.clear()
            return
        incumbent_features = mechanism.source_features(incumbent_code)
        keep_share = getattr(config, "BACKUP_KEEP_SHARE", 1.2)
        kept = []
        for backup in self.backups:
            features = backup.get("features") or {}
            adds_feature = any(
                features.get(feature) and not incumbent_features[feature]
                for feature in mechanism.FEATURES
            )
            if not adds_feature:
                continue
            if float(backup.get("e2e_ms", 0)) > incumbent_e2e * keep_share:
                continue
            kept.append(backup)
        kept.sort(key=lambda item: item["e2e_ms"])
        self.backups = kept[: config.BACKUP_LIMIT]
        if self.backups:
            self.agent_logger.info(
                f"Step {self.step_count}: kept {len(self.backups)} "
                "backup(s) across the commit"
            )

    def _incumbent_path(self) -> Path:
        """The versioned file holding the code the next attempt starts from."""
        if self.version_count > 0:
            return self.folder / f"V{self.version_count - 1}" / "init.cu"
        return self.init_code_path

    def _attempt_path(self, stored: str) -> Path:
        path = Path(stored)
        return path if path.is_absolute() else self.folder / path

    def _relative_attempt_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.folder))
        except ValueError:
            return str(path)

    def _save_attempt_snapshot(
        self, name: str, code: str, base_path: Path
    ) -> None:
        record = self._attempt_record(name)
        record["last_code_path"] = artifacts.save_attempt_code(
            self.folder, self.step_count, name, code
        )
        record["last_base_path"] = self._relative_attempt_path(base_path)
        record["last_code_step"] = record.get("last_step")
        record["last_code_speedup"] = record.get("last_speedup")
        record["last_code_kind"] = record.get("last_kind")

    def _attempt_was_close(self, name: str):
        """Whether the last attempt with a technique came near to beating its base.

        None when no attempt of that technique has a measurement.
        """
        record = self.attempts.get(name) or {}
        speedup = record.get("last_code_speedup")
        if speedup is None:
            return None
        return speedup >= PREVIOUS_DIFF_MIN_SPEEDUP

    def _attempt_diff(self, name: str) -> str:
        """The last validated attempt with this technique, against its base.

        The diff is shown only when that attempt came close to the version
        it had to beat. A change that measured much slower is reported as a
        number without its diff: showing it would invite the model to build
        on a change that already failed.
        """
        record = self.attempts.get(name) or {}
        speedup = record.get("last_code_speedup")
        speedup_text = f"{speedup:.3f}" if speedup is not None else "n/a"
        text = (
            f"last attempt: step {record.get('last_code_step')}, "
            f"{speedup_text}x, {record.get('last_code_kind')}"
        )
        if speedup is not None and speedup < PREVIOUS_DIFF_MIN_SPEEDUP:
            return text + ". That change made the kernel much slower."
        code_path = record.get("last_code_path")
        base_path = record.get("last_base_path")
        if not code_path or not base_path:
            return ""
        code_file = self._attempt_path(code_path)
        base_file = self._attempt_path(base_path)
        if not code_file.exists() or not base_file.exists():
            return ""
        base_lines = base_file.read_text(encoding="utf-8").splitlines()
        code_lines = code_file.read_text(encoding="utf-8").splitlines()
        diff = [
            line
            for line in difflib.unified_diff(
                base_lines, code_lines, n=2, lineterm=""
            )
            if not line.startswith(("--- ", "+++ "))
        ]
        shown: list[str] = []
        chars = 0
        for line in diff:
            if len(shown) >= 60 or chars + len(line) + 1 > 3000:
                break
            shown.append(line)
            chars += len(line) + 1
        if shown:
            text += "\n" + "\n".join(shown)
        hidden = len(diff) - len(shown)
        if hidden > 0:
            text += f"\n... (+{hidden} more changed lines)"
        return text

    def _identical_generation_note(self, name: str, code: str) -> str:
        """Flag a byte-identical regeneration of the last attempt."""
        record = self.attempts.get(name) or {}
        stored = record.get("last_code_path")
        if not stored:
            return ""
        path = self._attempt_path(stored)
        try:
            same = (
                path.exists()
                and path.read_text(encoding="utf-8") == code
            )
        except OSError:
            same = False
        if not same:
            return ""
        self.agent_logger.warning(
            f"Step {self.step_count}: generation for '{name}' is "
            "byte-identical to its last attempt"
        )
        return "; identical regeneration"

    def _note_service_outage(self, step: int) -> None:
        """Count consecutive service failures on one step; abort when dead."""
        if self._outage_step == step:
            self._outage_count += 1
        else:
            self._outage_step = step
            self._outage_count = 1
        if self._outage_count >= config.INFRA_MAX_CONSECUTIVE_FAILURES:
            raise ServiceUnavailableAbort(
                f"shared service unavailable for {self._outage_count} "
                f"consecutive attempts at step {step}"
            )

    def _save_state(self, next_step: int) -> None:
        """Write the checkpoint; a disk problem must not kill the run."""
        if self.initial_e2e is None:
            return
        try:
            save_state(self.folder, self._snapshot(next_step))
        except Exception as exc:
            self.agent_logger.warning(
                f"Could not write resume state: {exc}"
            )

    async def _restore(self) -> None:
        state = load_state(self.folder)
        verify_identity(
            state,
            operator_dir=self.operator_dir,
            gpu_sm=self.gpu_sm,
            driver_sha=self.driver_sha,
            ncu_driver_sha=self.ncu_driver_sha,
            seed_sha=_sha256_file(self.init_code_path),
            num_iterations=self.num_iterations,
            commit_gate=self.commit_gate,
        )
        if state.next_step < 1:
            raise ResumeError(
                f"invalid resume step {state.next_step} in state.json"
            )
        if state.version_count > 0:
            code_path = (
                self.folder / f"V{state.version_count - 1}" / "init.cu"
            )
        else:
            code_path = self.init_code_path
        if not code_path.exists():
            raise ResumeError(
                f"committed version {state.version_count - 1} is missing: "
                f"{code_path}"
            )
        if _sha256_file(code_path) != state.current_code_sha:
            raise ResumeError(
                f"committed version {state.version_count - 1} changed on "
                "disk (sha mismatch)"
            )

        self.init_code = code_path.read_text(encoding="utf-8")
        self.initial_e2e = state.initial_e2e
        self.current_e2e = state.current_e2e
        self.version_count = state.version_count
        self.step_count = state.next_step - 1
        # The learning history is not duplicated in state.json: replay it from
        # the step log so the prompt sees the same soft statistics.
        history = replay_history(self.folder)
        self.technique_attempts = dict(history["technique_attempts"])
        self.technique_commits = dict(history["technique_commits"])
        self.technique_uncommitted = dict(
            history.get("technique_uncommitted") or {}
        )
        self.technique_fails = dict(history["technique_fails"])
        self.bottleneck_attempts = dict(history["bottleneck_attempts"])
        self.bottleneck_commits = dict(history["bottleneck_commits"])
        self.bottleneck_uncommitted = dict(
            history.get("bottleneck_uncommitted") or {}
        )
        self.tried_on_version = set(history["tried_on_version"])
        self.version_attempts = dict(history.get("version_attempts") or {})
        self.lessons = list(history["lessons"])
        # Older state files predate the code-snapshot fields.
        self.backups = []
        for entry in state.backups or []:
            if not isinstance(entry, dict) or not entry.get("code_path"):
                continue
            if self._attempt_path(entry["code_path"]).exists():
                self.backups.append(dict(entry))
            else:
                self.agent_logger.warning(
                    f"resume state names a missing backup: "
                    f"{entry.get('code_path')}"
                )
        self.stale_bottlenecks = list(
            getattr(state, "stale_bottlenecks", None)
            or history.get("stale_bottlenecks")
            or []
        )
        self.continuation = dict(getattr(state, "continuation", None) or {})
        self.stale_rounds = int(getattr(state, "stale_rounds", 0) or 0)
        self.stale_round_diagnoses = list(
            getattr(state, "stale_round_diagnoses", None) or []
        )
        self.attempts = {}
        for name, record in (state.attempts or {}).items():
            normalized = dict(record)
            for key in (
                "last_code_path",
                "last_base_path",
                "last_code_step",
                "last_code_speedup",
                "last_code_kind",
            ):
                normalized.setdefault(key, None)
            self.attempts[name] = normalized
        self.last_technique = history["last_technique"]
        self.last_bottleneck = history["last_bottleneck"]
        self.direction_failures = history["direction_failures"]
        self.ncu_failures = state.ncu_failures
        self.ncu_deterministic_failures = state.ncu_deterministic_failures
        self.vacuous = state.vacuous

        self._resumed = True
        self.agent_logger.info(
            f"resumed at step {state.next_step} from state saved after step "
            f"{state.next_step - 1} (V{state.version_count - 1}, "
            f"e2e={state.current_e2e:.6f} ms)"
        )

    # ------------------------------------------------------------------
    async def initialize(self, resume: bool = False):
        """Validate the seed, repair if needed, write it back, commit V0."""
        if resume:
            await self._restore()
            self._save_state(self.step_count + 1)
            return
        original = self.init_code
        try:
            validation = await selection.repair_until_valid(
                evaluator=self.evaluator,
                chat=self.chat,
                kb=self.knowledge,
                driver_path=self.test_code_path,
                gpu_sm=self.gpu_sm,
                code=self.init_code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                folder=self.folder,
                step=0,
                bottleneck=None,
                technique=None,
                logger=self.agent_logger,
            )
        except Exception as exc:
            report = extract_error_report(exc)
            artifacts.log_step(
                self.folder,
                step=0,
                bottleneck=None,
                technique=None,
                success=False,
                outcome=artifacts.STEP_NO_CANDIDATE,
                failure_kind="initialization",
                message=f"step 0: initialization failed: {report}",
            )
            raise RuntimeError(
                "Initial kernel could not be made correct: "
                f"{selection.repair_stop_text(exc)}. "
                f"Last error: {report}"
            ) from exc

        self.init_code = validation.code
        if validation.code != original:
            # The erroneous seed is fixed for future runs too: replace the
            # operator task's init.cu with the validated implementation.
            self.init_code_path.write_text(validation.code, encoding="utf-8")
            self.agent_logger.info(
                f"Seed repaired; replaced {self.init_code_path} with the "
                "corrected implementation"
            )
        artifacts.write_current(self.folder, validation.code)
        self.initial_e2e = validation.e2e_ms

        # Probe before V0 so the version record carries the verdict.
        await self._probe_vacuous_verification()

        try:
            if Path(validation.binary_path).exists():
                seed_report = mechanism.detect(
                    validation.binary_path, None, source_code=validation.code
                )
                self._save_sass_counts(0, seed_report)
        except Exception as exc:
            self.agent_logger.warning(
                f"could not detect seed SASS counts: {exc}"
            )
        artifacts.commit_version(
            self.folder,
            step=0,
            version=0,
            code=validation.code,
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
        )
        self.version_count = 1
        artifacts.log_step(
            self.folder,
            step=0,
            bottleneck=None,
            technique=None,
            success=True,
            outcome=artifacts.STEP_COMMITTED,
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
        )
        self.current_e2e = validation.e2e_ms
        self.agent_logger.info(
            f"Initial e2e: {validation.e2e_ms:.6f} ms"
        )
        self._save_state(1)

    async def _probe_vacuous_verification(self) -> None:
        """Flag operators whose driver accepts a kernel that writes nothing."""
        try:
            self.vacuous = await self.evaluator.verification_is_vacuous(
                self.folder
            )
        except Exception as exc:
            self.agent_logger.warning(
                f"Vacuity probe could not run ({exc}); verification strength "
                "is unknown for this operator."
            )
            return
        if not self.vacuous:
            return
        message = (
            "VACUOUS VERIFICATION: driver.cpp reports 'passed' for a "
            "launch_gpu_implementation that writes no output (the outputs are "
            "below the driver's absolute tolerance). Numerics checks cannot "
            "reject a wrong kernel on this operator, so every speedup "
            "measured here is UNVERIFIED and must not be reported as a real "
            "gain. Fix the driver (structured inputs or a relative-only "
            "tolerance) to get trustworthy results."
        )
        self.agent_logger.error(message)
        (self.folder / "UNVERIFIED.txt").write_text(
            message + "\n", encoding="utf-8"
        )
        artifacts.log_step(
            self.folder,
            step=0,
            bottleneck=None,
            technique=None,
            success=False,
            outcome=artifacts.STEP_NO_CANDIDATE,
            failure_kind="probe",
            message=message,
        )

    def _verification_warning(self) -> str:
        """Warning prepended to model evidence on a vacuous operator."""
        return selection.VERIFICATION_WARNING if self.vacuous else ""

    # ------------------------------------------------------------------
    def _technique_history(self) -> dict:
        """Cross-version per-technique attempt records for the selection prompt.

        Keys are names, not (bottleneck, name): a technique name is the
        implementation idea, so the same code change failed regardless of
        which diagnosis proposed it. A name shared by several bottlenecks
        shares one record; these records are shown to the model and never
        filter the menu.
        """
        return self.attempts

    def _failure_notes(self, limit: int = 8) -> str:
        """Why recent attempts on this operator did not produce a commit.

        These notes are shown in the selection prompt so a technique is not
        picked again without sight of what stopped it last time. Correct but
        too-slow attempts were previously filtered out 100%; surface the best
        three by speedup, then the compile/numerics/timeout failures.
        """
        # Anchored to the fixed no_commit lesson wording ("measured Xx ...")
        # so digits in a technique name (ampere_3xtf32_gemm) cannot win.
        speedup_re = re.compile(
            r"measured\s+([0-9]+(?:\.[0-9]+)?)x"
        )
        slow: list[tuple[float, str]] = []
        failures: list[str] = []
        for lesson in self.lessons[-limit:]:
            match = speedup_re.search(lesson)
            if "correct" in lesson.lower() and match:
                slow.append((float(match.group(1)), lesson))
            elif (
                "COMPILATION ERROR" in lesson
                or "numerics" in lesson.lower()
                or "TIMEOUT" in lesson
            ):
                failures.append(lesson)
        slow.sort(key=lambda item: item[0], reverse=True)
        notes = [lesson for _, lesson in slow[:3]] + failures
        return "\n".join(f"- {note}" for note in notes)

    def _repair_failure_notes(self, limit: int = 3) -> str:
        """Recent compile/numerics failures from the repair loop.

        These never reach the step lessons when the repair eventually
        succeeds, but they are exactly the mistakes a later generation should
        not repeat.
        """
        path = self.folder / "error_events.jsonl"
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, ValueError):
            return ""
        notes = []
        for row in reversed(rows):
            if row.get("stage") != "evaluate":
                continue
            if row.get("error_kind") not in ("compile", "numerics", "timeout"):
                continue
            detail = str(row.get("error_type") or row.get("error_kind"))
            report_path = row.get("report_path")
            if report_path:
                try:
                    first = (
                        (self.folder / report_path)
                        .read_text(encoding="utf-8")
                        .strip()
                        .splitlines()[0]
                    )
                    if first:
                        detail = first[:160]
                except (OSError, IndexError):
                    pass
            notes.append(f"- step {row.get('step')}: {detail}")
            if len(notes) >= limit:
                break
        return "\n".join(reversed(notes))

    def _generation_failure_notes(self) -> str:
        """Failure memory for the generation prompt, when the flag is on."""
        if not getattr(config, "GENERATION_FAILURE_MEMORY", False):
            return ""
        return "\n".join(
            note
            for note in (
                self._failure_notes(),
                self._repair_failure_notes(),
            )
            if note
        )

    def _slower_lesson(self, technique: str, speedup: float, record) -> str:
        """Why a correct but slower candidate is not worth repeating as is.

        The candidate's own observation says whether the strategy's
        mechanism ever reached the compiled code and whether the diagnosed
        bottleneck moved. A missing mechanism means the idea was not tested
        yet, which is a different lesson from a change that did nothing.
        """
        prefix = (
            f"step {self.step_count} {technique}: correct, measured "
            f"{speedup:.2f}x, not committed"
        )
        verdict = (record or {}).get("attribution") or {}
        status = verdict.get("status", "")
        mechanism_info = (record or {}).get("mechanism") or {}
        if status == "implementation_weak":
            features = mechanism_info.get("features") or {}
            missing = [
                name
                for name in record.get("expected_mechanism") or []
                if not features.get(name)
            ]
            return (
                f"{prefix} - the strategy's mechanism ({', '.join(missing)}) "
                "is absent from the compiled code, so the idea itself has "
                "not been tested yet; a retry must implement that mechanism"
            )
        if status == "metric_moved_but_slower":
            return (
                f"{prefix} - an expected profile metric improved, but the "
                "kernel got slower: the strategy's cost outweighs its "
                "benefit here as implemented"
            )
        if status == "metric_unchanged":
            return (
                f"{prefix} - no expected profile metric moved, so the "
                "change did not act on the diagnosed bottleneck"
            )
        return prefix + " - slower; do not repeat"

    def _backfill_version_profile(self, code: str, measurement) -> None:
        """Give the last committed version its own profile, once.

        A commit row has no profile of its own; the committed code itself is
        profiled when the next step measures the then-current code.  That
        first measurement fills the version row with its own kernel/non-kernel
        times and the step that took them.
        """
        if measurement.kernel_ms is None or self.version_count <= 0:
            return
        version = self.version_count - 1
        version_path = self.folder / f"V{version}" / "init.cu"
        try:
            if _sha256_file(version_path) != hashlib.sha256(
                code.encode("utf-8")
            ).hexdigest():
                return
            rows = [
                json.loads(line)
                for line in (self.folder / "versions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
        except (OSError, ValueError):
            return
        row = next(
            (item for item in rows if item.get("version") == version), None
        )
        if row is None or row.get("kernel_ms") is not None:
            return
        try:
            artifacts.update_version_profile(
                self.folder,
                version=version,
                kernel_ms=measurement.kernel_ms,
                non_kernel_ms=measurement.non_kernel_ms,
                step=self.step_count,
            )
        except OSError as exc:
            # Logging must never turn a disk problem into a step failure.
            self.agent_logger.warning(
                f"Could not backfill the profile of V{version}: {exc}"
            )

    def _diagnosis_history(self) -> str:
        """What this kernel already diagnosed, and what it produced."""
        lines = []
        for name, attempts in sorted(self.bottleneck_attempts.items()):
            commits = self.bottleneck_commits.get(name, 0)
            lines.append(f"- {name}: diagnosed {attempts} times, committed {commits}")
        if self.stale_bottlenecks:
            lines.append(
                "Stale bottlenecks (many uncommitted attempts; prefer another "
                "diagnosis unless the evidence changed):"
            )
            for name in self.stale_bottlenecks:
                lines.append(
                    f"- {name}: "
                    f"{self.bottleneck_uncommitted.get(name, 0)} validated "
                    "attempts without a commit"
                )
        if self.lessons:
            lines.append(
                "Candidates already tried on this code version without a "
                "commit (each line says why):"
            )
            lines.extend(f"- {lesson}" for lesson in self.lessons[-6:])
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def _note_stale_round(self, diagnosis, choice) -> None:
        self.stale_rounds += 1
        self.stale_round_diagnoses.append(
            f"step {self.step_count}: {diagnosis.bottleneck}/{choice.name}"
        )
        self.stale_round_diagnoses = self.stale_round_diagnoses[-10:]

    def _commit_audit_rules(self, *, choice, record, report) -> dict:
        """Rule channels for the commit audit: SASS, metrics, attribution."""
        witness = mechanism.expected_features(choice.name)
        loaded = getattr(report, "loaded", None) if report is not None else None
        if record and isinstance(record.get("mechanism"), dict):
            value = record["mechanism"].get("loaded")
            if value is not None:
                loaded = value
        moved = {}
        deltas = {}
        if record:
            moved = (record.get("attribution") or {}).get("moved") or {}
            deltas = record.get("metric_deltas") or {}
        moved_any = any(moved.values()) if moved else None
        status = record.get("status") if record else None
        verdict = "UNKNOWN"
        if loaded is True or moved_any is True:
            verdict = "MATCH"
        elif loaded is False or (moved and not moved_any):
            verdict = "MISMATCH"
        elif status in ("implementation_weak", "strategy_misapplied"):
            verdict = "MISMATCH"
        return {
            "witness": witness,
            "loaded": loaded,
            "moved": moved,
            "deltas": deltas,
            "status": status,
            "verdict": verdict,
        }

    def _commit_audit_note(self, rules: dict) -> str:
        parts = []
        if rules.get("loaded") is True:
            parts.append("SASS witness loaded")
        elif rules.get("loaded") is False:
            parts.append("SASS witness absent")
        if rules.get("moved"):
            parts.append(
                "metrics moved" if any(rules["moved"].values()) else "metrics unchanged"
            )
        detail = ", ".join(parts) or "no rule channel available"
        return f"; commit audit: {rules.get('verdict')} ({detail})"

    def _relabel_targets(self, *, old: str, new: str, evidence: str) -> None:
        """Rewrite the stored labels of this step after a deep audit."""
        artifacts.append_jsonl(
            self.folder / "relabels.jsonl",
            {
                "time": artifacts.now_str(),
                "step": self.step_count,
                "from": old,
                "to": new,
                "evidence": evidence[:400],
            },
        )
        if old and new and old != new:
            for mapping in (
                self.technique_attempts,
                self.technique_commits,
                self.technique_fails,
                self.technique_uncommitted,
                self.version_attempts,
            ):
                if old in mapping:
                    mapping[new] = mapping.get(new, 0) + mapping.pop(old)
            if old in self.tried_on_version:
                self.tried_on_version.discard(old)
                self.tried_on_version.add(new)
            if old in self.attempts and new not in self.attempts:
                self.attempts[new] = self.attempts.pop(old)
        try:
            rows = [
                json.loads(line)
                for line in (self.folder / "attempts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
        except (OSError, ValueError):
            rows = []
        for row in reversed(rows):
            if row.get("step") == self.step_count:
                fixed = dict(row)
                fixed["strategy"] = new
                fixed["relabeled_from"] = old
                artifacts.log_attempt(self.folder, fixed)
                break

    async def _maybe_deep_commit_audit(
        self,
        *,
        choice,
        diagnosis,
        measurement,
        validation,
        rules: dict,
        report=None,
    ) -> str:
        from . import prompts

        prompt = prompts.build_commit_audit_prompt(
            self.knowledge,
            strategy_name=choice.name,
            reported_strategy=choice.name,
            witness_text=json.dumps(rules.get("witness"), ensure_ascii=False)
            if rules.get("witness")
            else "",
            sass_features=selection._sass_features(report),
            metric_table=selection.attribution.render_metric_table(
                rules.get("deltas") or {}, rules.get("moved") or {}
            ),
            evidence=measurement.evidence,
            code=validation.code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            rule_verdict="MISMATCH",
        )
        try:
            text = await self.chat.complete(
                prompt.text, step=self.step_count, purpose="commit_audit"
            )
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: deep commit audit failed: {exc}"
            )
            return "; commit audit: MISMATCH (deep audit failed)"
        reported = (selection.parse_field(text, "STRATEGY") or "").strip()
        evidence = selection.parse_field(text, "EVIDENCE") or ""
        known = sorted(
            {
                technique.name
                for bottleneck in self.knowledge.bottlenecks.values()
                for technique in bottleneck.techniques
            }
            | {doc.name for doc in self.knowledge.all_combinations()}
        )
        matched = selection.match_name(known, reported)
        if reported.strip().lower() in ("not_applied", "not applied", "none"):
            self._relabel_targets(
                old=choice.name, new="not_applied", evidence=evidence
            )
            choice.name = "not_applied"
            return (
                "; commit audit: MISMATCH -> deep audit found no strategy "
                f"applied ({evidence[:160]})"
            )
        if matched and matched != choice.name:
            old = choice.name
            self._relabel_targets(old=old, new=matched, evidence=evidence)
            choice.name = matched
            return (
                f"; commit audit: MISMATCH -> relabeled {old} to {matched} "
                f"({evidence[:160]})"
            )
        if matched is None and reported:
            artifacts.save_proposal(
                self.folder,
                "strategies",
                {
                    "name": reported,
                    "description": evidence or "proposed by commit audit",
                    "bottleneck": diagnosis.bottleneck,
                    "route": diagnosis.route.value,
                    "evidence": measurement.evidence,
                    "code_head": validation.code[:4000],
                },
                self.model,
            )
            return (
                f"; commit audit: MISMATCH -> unknown strategy {reported!r} "
                "recorded as proposal only"
            )
        return self._commit_audit_note(rules)

    async def _commit_audit(
        self,
        *,
        choice,
        diagnosis,
        measurement,
        validation,
        record,
        report,
    ) -> str:
        rules = self._commit_audit_rules(
            choice=choice, record=record, report=report
        )
        mechanism_review = None
        if (
            rules["verdict"] == "UNKNOWN"
            and rules.get("witness") is not None
            and report is not None
            and rules.get("loaded") is None
        ):
            mechanism_review = await selection.review_mechanism(
                kb=self.knowledge,
                chat=self.chat,
                strategy=choice.name,
                witness=rules.get("witness"),
                report=report,
                source_code=validation.code,
                evidence=measurement.evidence,
                gpu_info=self.gpu_info,
                folder=self.folder,
                step=self.step_count,
                logger=self.agent_logger,
            )
            if mechanism_review.get("loaded") is not None:
                rules["loaded"] = mechanism_review["loaded"]
                rules["verdict"] = (
                    "MATCH" if mechanism_review["loaded"] else "MISMATCH"
                )
        artifacts.append_jsonl(
            self.folder / "commit_audits.jsonl",
            {
                "time": artifacts.now_str(),
                "step": self.step_count,
                "strategy": choice.name,
                "verdict": rules["verdict"],
                "loaded": rules.get("loaded"),
                "moved": rules.get("moved"),
                "status": rules.get("status"),
                "mechanism_review": mechanism_review,
            },
        )
        if rules["verdict"] == "MISMATCH":
            return await self._maybe_deep_commit_audit(
                choice=choice,
                diagnosis=diagnosis,
                measurement=measurement,
                validation=validation,
                rules=rules,
                report=report,
            )
        return self._commit_audit_note(rules)

    def _parse_continuation_answer(self, text: str) -> dict:
        cause = selection.parse_field(text, "CAUSE") or ""
        decision = (selection.parse_field(text, "DECISION") or "").strip().lower()
        fix = selection.parse_field(text, "FIX") or ""
        cont = "yes" in decision or decision.startswith("continue")
        return {"cause": cause, "continue": cont, "fix": fix}

    async def _maybe_schedule_continuation(
        self,
        *,
        choice,
        diagnosis,
        measurement,
        validation,
        record,
        speedup: float,
        base_code: str,
    ) -> None:
        if speedup > self.commit_gate:
            self.continuation = {}
            return
        total = 1 + max(0, int(getattr(config, "MAX_CONTINUATION_STEPS", 2)))
        previous = dict(self.continuation or {})
        same = previous.get("strategy") == choice.name and previous.get("used")
        if same:
            used = int(previous["used"])
        else:
            used = 1
        consecutive = int(self.technique_uncommitted.get(choice.name, 0))
        if used >= total:
            self.continuation = {}
            artifacts.log_continuation(
                self.folder,
                {
                    "step": self.step_count,
                    "strategy": choice.name,
                    "decision": "budget_exhausted",
                    "used": used,
                    "budget": total,
                },
            )
            return
        if consecutive >= 3:
            self.continuation = {}
            artifacts.log_continuation(
                self.folder,
                {
                    "step": self.step_count,
                    "strategy": choice.name,
                    "decision": "abandoned_after_3_uncommitted",
                    "used": used,
                    "budget": total,
                },
            )
            return
        from . import prompts

        diff_text = ""
        if record and isinstance(record.get("diff"), dict):
            path = record["diff"].get("path")
            if path and (self.folder / path).exists():
                diff_text = (self.folder / path).read_text(encoding="utf-8")
        if not diff_text:
            diff_text = self._numbered_unified_diff(base_code, validation.code)
        reference_line = reference.reference_text(
            self.reference_ms, self.current_e2e or 0.0
        )
        prompt = prompts.build_continuation_prompt(
            self.knowledge,
            bottleneck=diagnosis.bottleneck,
            technique_name=choice.name,
            diagnosis_reason=diagnosis.reason,
            generation_excerpt=choice.generation_excerpt,
            code=validation.code,
            base_code=base_code,
            diff=diff_text,
            evidence=measurement.evidence,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            ncu_summary=measurement.ncu_summary,
            commit_rule=selection.commit_rule_text(),
            reference_text=reference_line,
            attempt_number=used,
            budget=total,
        )
        try:
            text = await self.chat.complete(
                prompt.text, step=self.step_count, purpose="continuation"
            )
            answer = self._parse_continuation_answer(text)
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: continuation analysis failed: {exc}"
            )
            self.continuation = {}
            return
        artifacts.log_continuation(
            self.folder,
            {
                "step": self.step_count,
                "strategy": choice.name,
                "cause": answer["cause"],
                "continue": answer["continue"],
                "fix": answer["fix"],
                "used": used,
                "budget": total,
                "consecutive_uncommitted": consecutive,
            },
        )
        if answer["continue"]:
            self.continuation = {
                "strategy": choice.name,
                "kind": choice.kind,
                "choice_reason": choice.reason,
                "excerpt": choice.generation_excerpt,
                "bottleneck": diagnosis.bottleneck,
                "route": diagnosis.route.value,
                "operator_type": diagnosis.operator_type,
                "diagnosis_reason": diagnosis.reason,
                "target_kernel": diagnosis.target_kernel,
                "fix": answer["fix"],
                "cause": answer["cause"],
                "used": used,
                "budget": total,
            }
            self.agent_logger.info(
                f"Step {self.step_count}: continuation scheduled for "
                f"{choice.name} (used {used}/{total})"
            )
        else:
            self.continuation = {}

    def _numbered_unified_diff(self, base_code: str, code: str) -> str:
        """Unified diff with hunk headers used in continuation prompts."""
        lines = list(
            difflib.unified_diff(
                (base_code or "").splitlines(),
                (code or "").splitlines(),
                fromfile="base",
                tofile="candidate",
                lineterm="",
                n=2,
            )
        )
        return "\n".join(lines)

    def _strategies_for_features(self, features) -> list[str]:
        """Strategies/combinations whose witness mentions one of these features."""
        wanted = set(features or ())
        names = set()
        if not wanted:
            return []
        for bottleneck in self.knowledge.bottlenecks.values():
            for technique in bottleneck.techniques:
                witness = mechanism.expected_features(technique.name)
                if wanted & set(mechanism.witness_feature_names(witness)):
                    names.add(technique.name)
        for doc in self.knowledge.all_combinations():
            witness = mechanism.expected_features(doc.name)
            if wanted & set(mechanism.witness_feature_names(witness)):
                names.add(doc.name)
        return sorted(names)

    def _strategy_reference(self, name: str) -> str:
        """Short strategy document excerpt for audit/continuation prompts."""
        doc = self.knowledge.strategy_doc(name) or self.knowledge.combination_doc(name)
        if doc is None:
            return ""
        return (doc.generation_excerpt or "")[:600]

    async def _candidate_phase(
        self,
        *,
        diagnosis,
        choice,
        base_code: str,
        measurement,
        reference_line: str,
    ):
        """Generate one candidate and repair it until it validates."""
        self._step_phase = "generate"
        candidate_code = await selection.generate(
            kb=self.knowledge,
            chat=self.chat,
            diagnosis=diagnosis,
            measurement=measurement,
            choice=choice,
            code=base_code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            folder=self.folder,
            step=self.step_count,
            logger=self.agent_logger,
            commit_rule=selection.commit_rule_text(),
            verification_warning=self._verification_warning(),
            attempt_context=(
                self._attempt_context(choice.name)
                + (
                    "\n\nCONTINUATION FIX:\n"
                    + self._continuation_fix_now
                    if self._continuation_fix_now
                    else ""
                )
            ),
            attempt_diff=self._attempt_diff(choice.name),
            attempt_close=self._attempt_was_close(choice.name),
            reference_text=reference_line,
            failure_notes=self._generation_failure_notes(),
        )
        identical_note = self._identical_generation_note(
            choice.name, candidate_code
        )
        guard_issue = cheating_guard.check(candidate_code)
        if guard_issue:
            self.agent_logger.warning(
                f"Step {self.step_count}: anti-cheat: {guard_issue}"
            )
        self._step_phase = "repair"
        validation = await selection.repair_until_valid(
            evaluator=self.evaluator,
            chat=self.chat,
            kb=self.knowledge,
            driver_path=self.test_code_path,
            gpu_sm=self.gpu_sm,
            code=candidate_code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            folder=self.folder,
            step=self.step_count,
            bottleneck=diagnosis.bottleneck,
            technique=choice.name,
            logger=self.agent_logger,
            route=diagnosis.route.value,
            target_kernel=diagnosis.target_kernel or "",
            precheck_issue=guard_issue or "",
        )
        return candidate_code, identical_note, guard_issue, validation

    async def _direction_phase(
        self, measurement, current_code: str, reference_line: str, measure
    ):
        """Diagnose and choose, or reuse an active continuation strategy."""
        self._continuation_fix_now = ""
        cont = dict(self.continuation or {})
        if cont.get("strategy"):
            diagnosis = selection.Diagnosis(
                bottleneck=cont.get("bottleneck", ""),
                route=selection.Route(cont.get("route", "kernel")),
                reason=cont.get("diagnosis_reason", ""),
                operator_type=cont.get("operator_type"),
                evidence=measurement.evidence,
                ncu_summary=measurement.ncu_summary,
                target_kernel=cont.get("target_kernel"),
            )
            choice = selection.TechniqueChoice(
                name=cont["strategy"],
                kind=cont.get("kind", "single"),
                reason=cont.get("choice_reason", ""),
                generation_excerpt=cont.get("excerpt", ""),
            )
            self._continuation.used = int(cont.get("used", 1)) + 1
            self._continuation_fix_now = cont.get("fix", "")
            self.agent_logger.info(
                f"Step {self.step_count}: continuation attempt "
                f"{self._continuation.used}/{cont.get('budget')} "
                f"for {choice.name}"
            )
            return diagnosis, choice, ""
        shortlist_enabled = getattr(
            config, "DIAGNOSIS_SHORTLIST", False
        )
        shortlist_note = ""
        diagnosis = await selection.diagnose(
            kb=self.knowledge,
            chat=self.chat,
            measurement=measurement,
            code=current_code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            folder=self.folder,
            step=self.step_count,
            logger=self.agent_logger,
            model=self.model,
            history=self._diagnosis_history(),
            verification_warning=self._verification_warning(),
            reference_text=reference_line,
            shortlist=shortlist_enabled,
            stale_bottlenecks=self.stale_bottlenecks,
        )
        if diagnosis.bottleneck == selection.NO_LAUNCHER_BOTTLENECK:
            self.agent_logger.info(
                "No launcher bottleneck; collecting kernel NCU detail."
            )
            measurement = await measure(force_kernel=True)
            diagnosis = await selection.diagnose(
                kb=self.knowledge,
                chat=self.chat,
                measurement=measurement,
                code=current_code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                folder=self.folder,
                step=self.step_count,
                logger=self.agent_logger,
                model=self.model,
                history=self._diagnosis_history(),
                verification_warning=self._verification_warning(),
                reference_text=reference_line,
                shortlist=shortlist_enabled,
                stale_bottlenecks=self.stale_bottlenecks,
            )
        choice = await selection.choose_technique(
            kb=self.knowledge,
            chat=self.chat,
            diagnosis=diagnosis,
            measurement=measurement,
            code=current_code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            folder=self.folder,
            step=self.step_count,
            logger=self.agent_logger,
            model=self.model,
            previous_technique=self.last_technique or "",
            gpu_sm=self.gpu_sm,
            history=self._technique_history(),
            tried_on_version=frozenset(self.tried_on_version),
            verification_warning=self._verification_warning(),
            failure_notes=self._failure_notes(),
            reference_text=reference_line,
            exhausted=self._exhausted_entries(),
            diagnosis_reason=(
                diagnosis.reason if shortlist_enabled else ""
            ),
            confidence=(
                diagnosis.confidence if shortlist_enabled else ""
            ),
            alternatives=(
                diagnosis.alternatives if shortlist_enabled else ()
            ),
            exhausted_fallback=bool(diagnosis.alternatives),
        )
        if choice is None and shortlist_enabled:
            # The primary bottleneck's menu is empty. Try the ranked
            # alternatives before spending a whole step re-diagnosing.
            for alternative in diagnosis.alternatives:
                alternative_diagnosis = replace(
                    diagnosis,
                    bottleneck=alternative.bottleneck,
                    confidence=alternative.confidence,
                    reason=alternative.reason,
                    alternatives=(),
                )
                choice = await selection.choose_technique(
                    kb=self.knowledge,
                    chat=self.chat,
                    diagnosis=alternative_diagnosis,
                    measurement=measurement,
                    code=current_code,
                    driver_code=self.test_code,
                    gpu_info=self.gpu_info,
                    folder=self.folder,
                    step=self.step_count,
                    logger=self.agent_logger,
                    model=self.model,
                    previous_technique=self.last_technique or "",
                    gpu_sm=self.gpu_sm,
                    history=self._technique_history(),
                    tried_on_version=frozenset(self.tried_on_version),
                    verification_warning=self._verification_warning(),
                            failure_notes=self._failure_notes(),
                    reference_text=reference_line,
                    exhausted=self._exhausted_entries(),
                    diagnosis_reason=alternative.reason,
                    confidence=alternative.confidence,
                    alternatives=(),
                )
                if choice is not None:
                    shortlist_note = (
                        f"; primary bottleneck {diagnosis.bottleneck} "
                        "has no selectable strategy; used alternative "
                        f"{alternative.bottleneck}"
                    )
                    self.agent_logger.info(
                        f"Step {self.step_count}: "
                        f"{shortlist_note.lstrip('; ')}."
                    )
                    diagnosis = alternative_diagnosis
                    break
        return diagnosis, choice, shortlist_note

    async def run(self) -> None:
        """Run the iterative loop; committed versions are written under V*/."""
        if self.initial_e2e is None:
            raise RuntimeError("initialize() must be called before run()")
        ctx = _LoopContext(
            current_code=self.init_code,
            current_e2e=(
                self.current_e2e
                if self.current_e2e is not None
                else self.initial_e2e
            ),
            measurement_cache={},
        )

        while self.step_count < self.num_iterations:
            self.step_count += 1
            self._refresh_commit_gate()
            self._warn_if_harness_changed()
            reference_line = reference.reference_text(
                self.reference_ms, ctx.current_e2e
            )
            self.agent_logger.info(
                f"=== Step {self.step_count}/{self.num_iterations} "
                f"(current e2e: {ctx.current_e2e} ms) ==="
            )
            async def measure(force_kernel: bool = False):
                # Key on the current code at call time, not on a snapshot from
                # the start of the step: after a commit this closure must
                # profile the committed version and let the next step reuse it.
                key = hashlib.sha256(
                    ctx.current_code.encode("utf-8")
                ).hexdigest() + (":kernel" if force_kernel else "")
                if key not in ctx.measurement_cache:
                    ctx.measurement_cache[key] = await selection.measure_and_route(
                        current_code=ctx.current_code,
                        current_e2e=ctx.current_e2e,
                        folder=self.folder,
                        driver_path=self.test_code_path,
                        ncu_driver_path=self.ncu_driver_path,
                        gpu_sm=self.gpu_sm,
                        profiler=self.profiler,
                        logger=self.agent_logger,
                        force_kernel=force_kernel,
                    )
                    self._backfill_version_profile(
                        ctx.current_code, ctx.measurement_cache[key]
                    )
                return ctx.measurement_cache[key]

            try:
                measurement = await measure()
                if (
                    measurement.route == selection.Route.LAUNCHER
                    and selection.bare_launcher(ctx.current_code)
                ):
                    # One bare launch means no launcher fix exists; diagnose
                    # the kernel instead.
                    self.agent_logger.info(
                        "Launcher route with a bare single launch; "
                        "diagnosing the kernel instead."
                    )
                    measurement = await measure(force_kernel=True)
                if getattr(config, "STOP_AT_REFERENCE_PARITY", False):
                    kernel_share = max(0.0, 1.0 - measurement.share)
                    reason = selection.attribution.stop_reason(
                        ncu_summary=measurement.ncu_summary,
                        kernel_share=kernel_share,
                        current_e2e=ctx.current_e2e,
                        reference_ms=self.reference_ms,
                        stale_rounds=self.stale_rounds,
                    )
                    if reason:
                        self.agent_logger.info(
                            f"Step {self.step_count}: stopping this operator: "
                            f"{reason}."
                        )
                        artifacts.log_step(
                            self.folder,
                            step=self.step_count,
                            bottleneck=None,
                            technique=None,
                            success=True,
                            outcome=artifacts.STEP_NO_CANDIDATE,
                            failure_kind="stopped",
                            message=(
                                f"step {self.step_count}: stopped before any "
                                f"request: {reason}"
                            ),
                        )
                        self._save_state(self.step_count + 1)
                        break
                diagnosis, choice, shortlist_note = await self._direction_phase(
                    measurement, ctx.current_code, reference_line, measure
                )
            except Exception as exc:
                report = extract_error_report(exc)
                if selection.stopped_on_llm_fault(exc):
                    # A budget/empty-reply fault says nothing about whether
                    # the direction itself is workable; end this step only.
                    self.direction_failures = 0
                    stop_text = selection.repair_stop_text(exc, "direction")
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage="direction_llm",
                        error_kind="llm",
                        error_type=selection.direction_error_type(exc),
                        raw_error=str(exc),
                        report=report,
                        code=ctx.current_code,
                    )
                    self.agent_logger.warning(
                        f"Step {self.step_count}: direction LLM fault: "
                        f"{stop_text}"
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=None,
                        technique=None,
                        success=False,
                        outcome=artifacts.STEP_NO_CANDIDATE,
                        failure_kind="llm",
                        message=f"step {self.step_count}: {stop_text}",
                    )
                    self._save_state(self.step_count + 1)
                    continue
                if isinstance(exc, NetworkError):
                    # A service outage is not a direction failure: retry the
                    # same step without spending its budget.
                    self.direction_failures = 0
                    error_type = classify_error(exc)
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage="direction_network",
                        error_kind="network",
                        error_type=error_type,
                        raw_error=str(exc),
                        report=report,
                        code=ctx.current_code,
                        reason=getattr(exc, "reason", None),
                        full_error=getattr(exc, "full_message", None),
                    )
                    self.agent_logger.warning(
                        f"Step {self.step_count}: {error_type}; retrying the "
                        "same step without consuming its budget."
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=None,
                        technique=None,
                        success=False,
                        outcome=artifacts.STEP_NO_CANDIDATE,
                        failure_kind="network",
                        message=f"step {self.step_count}: {error_type}",
                    )
                    self._note_service_outage(self.step_count)
                    self.step_count = max(0, self.step_count - 1)  # retry the same step after a service outage
                    self._save_state(self.step_count + 1)
                    continue
                if isinstance(exc, NcuError):
                    # NCU failing is an instrumentation problem: it says
                    # nothing about whether the direction can help.
                    self.direction_failures = 0
                    self.ncu_failures += 1
                    if selection.is_deterministic_ncu_failure(str(exc)):
                        self.ncu_deterministic_failures += 1
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage="direction_ncu",
                        error_kind="ncu",
                        error_type=selection.direction_error_type(exc),
                        raw_error=str(exc),
                        report=report,
                        code=ctx.current_code,
                    )
                    self.agent_logger.warning(
                        f"Step {self.step_count}: NCU collection failed "
                        f"({self.ncu_failures}/"
                        f"{selection.NCU_FAILURE_LIMIT}, deterministic="
                        f"{self.ncu_deterministic_failures}); instrumentation "
                        "problem, not a direction fault."
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=None,
                        technique=None,
                        success=False,
                        outcome=artifacts.STEP_NO_CANDIDATE,
                        failure_kind="ncu",
                        message=f"step {self.step_count}: {report}",
                    )
                    if self.ncu_failures >= selection.NCU_FAILURE_LIMIT:
                        raise RuntimeError(
                            f"NCU collection failed {self.ncu_failures} "
                            "times in a row (instrumentation unavailable, "
                            f"not a direction fault): {report}"
                        ) from exc
                    self._save_state(self.step_count + 1)
                    continue
                self.direction_failures += 1
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage="direction",
                    error_kind="direction",
                    error_type=selection.direction_error_type(exc),
                    raw_error=str(exc),
                    report=report,
                    code=ctx.current_code,
                )
                self.agent_logger.error(
                    f"Step {self.step_count}: direction selection failed: {report}"
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=None,
                    technique=None,
                    success=False,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    failure_kind="direction",
                    message=f"step {self.step_count}: {report}",
                )
                if self.direction_failures >= selection.DIRECTION_FAILURE_LIMIT:
                    raise RuntimeError(
                        "direction selection failed "
                        f"{self.direction_failures} times in a row: {report}"
                    ) from exc
                self._save_state(self.step_count + 1)
                continue

            self.direction_failures = 0
            self.ncu_failures = 0
            self.ncu_deterministic_failures = 0
            # A deterministic fallback (no usable LLM answer) must be visible
            # on this step's row, not only in error_events.jsonl.
            fallback_note = ""
            fallback_reason = (
                diagnosis.fallback
                or (choice.fallback if choice is not None else "")
            )
            if fallback_reason:
                fallback_note = f"; fallback: {fallback_reason}"
                self.agent_logger.warning(
                    f"Step {self.step_count}: {fallback_reason}; "
                    "continued with the deterministic choice."
                )
            fallback_note += shortlist_note
            # Keep the warning on the commit row itself: a separate row would
            # duplicate the measurement in the per-step statistics.
            vacuity_note = (
                "; WARNING: UNVERIFIED (vacuous driver), "
                "the speedup is not a real gain"
                if self.vacuous
                else ""
            )
            if choice is None:
                # No entry under this bottleneck survives the GPU filter;
                # re-diagnose.
                self.agent_logger.info(
                    f"No selectable strategy under {diagnosis.bottleneck}; "
                    "re-diagnosing."
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=None,
                    success=False,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    failure_kind="no_strategy",
                    message=(
                        f"step {self.step_count}: no selectable strategy "
                        f"under {diagnosis.bottleneck}{fallback_note}"
                    ),
                )
                self._save_state(self.step_count + 1)
                continue

            self.last_technique = choice.name
            self.last_bottleneck = diagnosis.bottleneck
            self.bottleneck_attempts[diagnosis.bottleneck] = (
                self.bottleneck_attempts.get(diagnosis.bottleneck, 0) + 1
            )
            self.agent_logger.info(
                f"Selected bottleneck: {diagnosis.bottleneck}, "
                f"technique: {choice.name}"
            )
            step_base = self._step_base(choice, ctx.current_code, ctx.current_e2e)
            base_code = step_base["code"]
            base_e2e = step_base["e2e_ms"]
            base_id = step_base["id"]
            base_path = step_base["path"]
            base_profile = step_base["profile_summary"]

            step_phase = "generate"
            identical_note = ""
            try:
                (
                    candidate_code,
                    identical_note,
                    guard_issue,
                    validation,
                ) = await self._candidate_phase(
                    diagnosis=diagnosis,
                    choice=choice,
                    base_code=base_code,
                    measurement=measurement,
                    reference_line=reference_line,
                )
            except Exception as exc:
                step_phase = self._step_phase
                report = extract_error_report(exc)
                if isinstance(exc, NetworkError):
                    # The candidate was generated but never judged; retry the
                    # same step without spending its budget.
                    self.tried_on_version.discard(choice.name)
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage=f"{step_phase}_network",
                        error_kind="network",
                        error_type=classify_error(exc),
                        raw_error=str(exc),
                        report=report,
                        code=ctx.current_code,
                        reason=getattr(exc, "reason", None),
                        full_error=getattr(exc, "full_message", None),
                    )
                    stop_text = selection.repair_stop_text(exc, step_phase)
                    self.agent_logger.warning(
                        f"Step {self.step_count}: {classify_error(exc)}; "
                        "retrying the same step without consuming its budget."
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=diagnosis.bottleneck,
                        technique=choice.name,
                        success=False,
                        outcome=artifacts.STEP_NO_CANDIDATE,
                        failure_kind=classify_failure(exc).value,
                        message=(
                            f"step {self.step_count}: {stop_text}: {report}"
                            f"{fallback_note}"
                        ),
                        retry=(
                            max(0, exc.kb_attempts - 1)
                            if getattr(exc, "kb_attempts", None)
                            else None
                        ),
                        retry_max=selection.MAX_REPAIR_CALLS,
                    )
                    self._note_service_outage(self.step_count)
                    self.step_count = max(0, self.step_count - 1)  # retry the same step after a service outage
                    self._save_state(self.step_count + 1)
                    continue
                # A failed or empty reply is a fault of the request, not of
                # the candidate: it must not be counted as a compile failure.
                failure_kind = (
                    "llm"
                    if selection.stopped_on_llm_fault(exc)
                    else classify_failure(exc).value
                )
                self._record_attempt(choice.name, kind=failure_kind)
                if step_phase == "generate":
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage=(
                            "generate_llm"
                            if getattr(exc, "kb_stop", "") == "empty-response"
                            else "generate"
                        ),
                        error_kind=failure_kind,
                        error_type=classify_error(exc),
                        raw_error=str(exc),
                        report=report,
                        code=ctx.current_code,
                    )
                if step_phase != "generate" and not selection.stopped_on_llm_fault(
                    exc
                ):
                    # A generation/format failure is an LLM fault, not a
                    # strike against the technique's validity, and so is a
                    # repair cut short by a failed or code-less reply. A
                    # candidate that used its repairs and still failed
                    # validation counts as an implementation failure for that
                    # technique.
                    self.technique_fails[choice.name] = (
                        self.technique_fails.get(choice.name, 0) + 1
                    )
                stop_text = selection.repair_stop_text(exc, step_phase)
                self.lessons.append(
                    f"step {self.step_count} {choice.name}: "
                    f"{stop_text} ({report[:200]})"
                )
                self.agent_logger.error(
                    f"Step {self.step_count} applying '{choice.name}' failed: "
                    f"{stop_text}. {report}"
                )
                self._note_stale_round(diagnosis, choice)
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=False,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    failure_kind=failure_kind,
                    message=(
                        f"step {self.step_count}: {stop_text}: {report}"
                        f"{fallback_note}{identical_note}"
                    ),
                    # ``retry`` counts repairs, like every other row: n
                    # validations means n - 1 repairs.
                    retry=(
                        max(0, exc.kb_attempts - 1)
                        if getattr(exc, "kb_attempts", None)
                        else None
                    ),
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
                self._save_state(self.step_count + 1)
                continue

            # Observation is written before the candidate binary is removed:
            # the mechanism check needs the compiled SASS.
            perf_note = ""
            record = None
            commit_candidate = (
                ctx.current_e2e / validation.e2e_ms > self.commit_gate
                if validation.e2e_ms > 0
                else False
            )
            near_gate_candidate = (
                getattr(config, "NEAR_GATE_REMEASURE", False)
                and validation.e2e_ms > 0
                and config.NEAR_GATE_LOW
                <= ctx.current_e2e / validation.e2e_ms
                <= config.NEAR_GATE_HIGH
            )
            if (
                getattr(config, "CANDIDATE_PROFILE", False)
                or getattr(config, "PERF_EDIT", False)
                or commit_candidate
                or near_gate_candidate
            ):

                async def observe(code, e2e_ms, binary_path, edit=None):
                    base_counts, base_total = self._load_baseline_sass_counts()
                    return await selection.observe_candidate(
                        folder=self.folder,
                        step=self.step_count,
                        strategy=choice.name,
                        kind=choice.kind,
                        code=code,
                        base_code=base_code,
                        base_id=base_id,
                        base_path=self._relative_attempt_path(base_path),
                        base_e2e=base_e2e,
                        incumbent_e2e=ctx.current_e2e,
                        e2e_ms=e2e_ms,
                        binary_path=binary_path,
                        driver_path=self.test_code_path,
                        ncu_driver_path=self.ncu_driver_path,
                        gpu_sm=self.gpu_sm,
                        profiler=self.profiler,
                        logger=self.agent_logger,
                        edit=edit,
                        bottleneck=diagnosis.bottleneck,
                        base_summary=(
                            base_profile or measurement.ncu_summary
                        ),
                        gate=self.commit_gate,
                        baseline_counts=base_counts,
                        baseline_total=base_total,
                    )

                try:
                    record = await observe(
                        validation.code,
                        validation.e2e_ms,
                        validation.binary_path,
                    )
                    self.agent_logger.info(
                        f"Step {self.step_count}: candidate observed "
                        f"(status={record.get('status')}, "
                        f"profile_ok={record.get('profile_ok')}, "
                        f"mechanism={record.get('mechanism', {}).get('loaded')})"
                    )
                    first_speedup = ctx.current_e2e / validation.e2e_ms
                    saturation = selection.attribution.binding_saturation(
                        measurement.ncu_summary
                    )
                    if (
                        getattr(config, "PERF_EDIT", False)
                        and first_speedup <= self.commit_gate
                        and saturation is not None
                        and saturation >= selection.attribution.SATURATION_LIMIT
                    ):
                        self.agent_logger.info(
                            f"Step {self.step_count}: no performance edit; the "
                            f"version to beat's speed-of-light metric is already "
                            f"at {saturation:.1f}%."
                        )
                    if getattr(config, "PERF_EDIT", False) and selection.should_refine(
                        selection.attribution_of(record),
                        first_speedup,
                        self.commit_gate,
                        config.PERF_EDIT_MIN_SPEEDUP,
                        saturation,
                    ):
                        refinement = await selection.refine_candidate(
                            chat=self.chat,
                            kb=self.knowledge,
                            evaluator=self.evaluator,
                            observe=observe,
                            code=validation.code,
                            e2e_ms=validation.e2e_ms,
                            binary_path=validation.binary_path,
                            record=record,
                            incumbent_e2e=ctx.current_e2e,
                            gate=self.commit_gate,
                            diagnosis=diagnosis,
                            choice=choice,
                            driver_path=self.test_code_path,
                            gpu_sm=self.gpu_sm,
                            gpu_info=self.gpu_info,
                            driver_code=self.test_code,
                            folder=self.folder,
                            step=self.step_count,
                            logger=self.agent_logger,
                            max_edits=config.MAX_PERF_EDITS,
                            correctness_attempts=config.PERF_CORRECTNESS_ATTEMPTS,
                            reference_text=reference_line,
                        )
                        record = refinement.record
                        perf_note = (
                            f"; {len(refinement.edits)} performance edit(s), "
                            f"stopped because {refinement.stop_reason}"
                        )
                        if refinement.e2e_ms < validation.e2e_ms:
                            validation = selection.Validation(
                                code=refinement.code,
                                binary_path=refinement.binary_path,
                                e2e_ms=refinement.e2e_ms,
                                attempt=validation.attempt,
                                first_error=validation.first_error,
                            )
                except Exception as exc:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: candidate observation or "
                        f"performance edit failed ({type(exc).__name__}: "
                        f"{exc}); continuing with the validated candidate."
                    )
            # A single timing near the gate can flip the decision: measure
            # both versions a few times and judge on the medians. The
            # candidate binary is removed below, so this must run first.
            decision_baseline = ctx.current_e2e
            near_gate_note = ""
            if getattr(config, "NEAR_GATE_REMEASURE", False):
                single_speedup = ctx.current_e2e / validation.e2e_ms
                if (
                    config.NEAR_GATE_LOW
                    <= single_speedup
                    <= config.NEAR_GATE_HIGH
                ):
                    try:
                        candidate_median = await self.evaluator.measure_binary(
                            validation.binary_path, config.NEAR_GATE_RUNS
                        )
                        incumbent_median = await self.evaluator.measure_source(
                            self._incumbent_path(), config.NEAR_GATE_RUNS
                        )
                    except Exception as exc:
                        self.agent_logger.warning(
                            f"Step {self.step_count}: near-gate re-measurement "
                            f"failed ({type(exc).__name__}: {exc}); using the "
                            "single validation timing."
                        )
                    else:
                        decision_baseline = incumbent_median
                        validation = replace(
                            validation, e2e_ms=candidate_median
                        )
                        near_gate_note = (
                            f"; near-gate medians over "
                            f"{config.NEAR_GATE_RUNS} runs: candidate "
                            f"{candidate_median:.6f} ms, incumbent "
                            f"{incumbent_median:.6f} ms (single run: "
                            f"{single_speedup:.3f}x)"
                        )
                        self.agent_logger.info(
                            f"Step {self.step_count}{near_gate_note}"
                        )
            will_commit = decision_baseline / validation.e2e_ms > self.commit_gate
            audit_report = None
            if (
                will_commit
                and mechanism.expected_features(choice.name) is not None
                and Path(validation.binary_path).exists()
            ):
                try:
                    base_counts, base_total = self._load_baseline_sass_counts()
                    audit_report = mechanism.detect(
                        validation.binary_path,
                        mechanism.expected_features(choice.name),
                        source_code=validation.code,
                        baseline_counts=base_counts,
                        baseline_total=base_total,
                    )
                except Exception as exc:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: commit audit mechanism "
                        f"check failed: {exc}"
                    )
            # Nothing re-runs the candidate binary after validation.
            Path(validation.binary_path).unlink(missing_ok=True)
            # A validated candidate counts as an implemented try for this
            # technique on this code version; the entry stays selectable.
            # Both records are written only after validation, so a compile or
            # numerics failure leaves the entry selectable on this version.
            self.tried_on_version.add(choice.name)
            self.version_attempts[choice.name] = (
                self.version_attempts.get(choice.name, 0) + 1
            )
            self.technique_attempts[choice.name] = (
                self.technique_attempts.get(choice.name, 0) + 1
            )
            self.technique_uncommitted[choice.name] = (
                self.technique_uncommitted.get(choice.name, 0) + 1
            )
            self.bottleneck_uncommitted[diagnosis.bottleneck] = (
                self.bottleneck_uncommitted.get(diagnosis.bottleneck, 0) + 1
            )
            self._refresh_stale_bottlenecks()
            # Producing a valid candidate clears this technique's failure
            # streak even if the candidate is too slow to commit.
            self.technique_fails.pop(choice.name, None)
            speedup = decision_baseline / validation.e2e_ms
            seed_speedup = self.initial_e2e / validation.e2e_ms
            candidate_e2e = validation.e2e_ms
            if speedup > self.commit_gate and getattr(
                config, "RECOMPUTE_PROBE", False
            ):
                # The driver verifies with fresh tensors but times repeated
                # calls with the same arguments, so a commit-worthy
                # candidate must also be shown to recompute on every call.
                try:
                    recomputes = await self.evaluator.recomputes_on_repeat(
                        validation.code, self.folder
                    )
                except Exception as exc:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: recompute probe could not "
                        f"run ({type(exc).__name__}: {exc}); continuing."
                    )
                    recomputes = None
                if recomputes is False:
                    lesson = (
                        f"step {self.step_count} {choice.name}: REJECTED - "
                        "it passed verification but did not rewrite its "
                        "output when called again with the same arguments. "
                        "The work must be recomputed on every call; do not "
                        "cache or skip results across calls."
                    )
                    self.lessons.append(lesson)
                    self._record_attempt(choice.name, kind="contract")
                    self.agent_logger.error(
                        f"Step {self.step_count}: candidate rejected by the "
                        f"recompute probe: {lesson}"
                    )
                    self._note_stale_round(diagnosis, choice)
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=diagnosis.bottleneck,
                        technique=choice.name,
                        success=False,
                        outcome=artifacts.STEP_NO_CANDIDATE,
                        failure_kind="contract",
                        message=f"step {self.step_count}: {lesson}",
                    )
                    self._save_state(self.step_count + 1)
                    continue
                if recomputes:
                    self.agent_logger.info(
                        f"Step {self.step_count}: recompute probe passed "
                        f"({validation.e2e_ms:.6f} ms with the output "
                        "cleared before every call)."
                    )
                elif recomputes is None:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: recompute probe returned "
                        "no verdict; the commit is not confirmed by it."
                    )
            audit_note = ""
            if speedup > self.commit_gate:
                audit_note = await self._commit_audit(
                    choice=choice,
                    diagnosis=diagnosis,
                    measurement=measurement,
                    validation=validation,
                    record=record,
                    report=audit_report,
                )
                self.stale_rounds = 0
                self.stale_round_diagnoses = []
                self.continuation = {}
                ctx.current_code = validation.code
                ctx.current_e2e = candidate_e2e
                self.technique_commits[choice.name] = (
                    self.technique_commits.get(choice.name, 0) + 1
                )
                self.technique_uncommitted.pop(choice.name, None)
                self.bottleneck_commits[diagnosis.bottleneck] = (
                    self.bottleneck_commits.get(diagnosis.bottleneck, 0) + 1
                )
                self.bottleneck_uncommitted.pop(diagnosis.bottleneck, None)
                self._refresh_stale_bottlenecks()
                # A new version is a new kernel: the experiments run on the
                # old code, and the lessons drawn from them, no longer apply.
                self.tried_on_version.clear()
                self.version_attempts.clear()
                self.lessons.clear()
                # technique_fails is deliberately NOT cleared here. It counts
                # implement failures for an entry that has never produced a
                # valid candidate; a commit by a different technique does not
                # make those failures go away. The streak ends only when that
                # technique itself yields a valid candidate (see above).
                artifacts.commit_version(
                    self.folder,
                    step=self.step_count,
                    version=self.version_count,
                    code=validation.code,
                    e2e_ms=candidate_e2e,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    message=(
                        f"passed, speedup {speedup:.2f}x "
                        f"({seed_speedup:.2f}x vs seed)"
                    ),
                )
                self.version_count += 1
                self._save_sass_counts(self.version_count - 1, audit_report)
                self._record_attempt(
                    choice.name,
                    kind="committed",
                    speedup=speedup,
                    committed=True,
                    version=self.version_count - 1,
                )
                self._save_attempt_snapshot(
                    choice.name, validation.code, base_path
                )
                self._prune_backups(validation.code, candidate_e2e)
                self.current_e2e = candidate_e2e
                self.agent_logger.info(
                    f"Step {self.step_count}: new best "
                    f"{candidate_e2e:.6f} ms e2e "
                    f"({speedup:.2f}x vs previous) via {choice.name}"
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=True,
                    outcome=artifacts.STEP_COMMITTED,
                    e2e_ms=candidate_e2e,
                    speedup=speedup,
                    message=(
                        f"step {self.step_count}: passed, committed "
                        f"V{self.version_count - 1}, speedup {speedup:.2f}x "
                        f"({seed_speedup:.2f}x vs seed){fallback_note}"
                        f"{vacuity_note}{identical_note}{perf_note}"
                        f"{near_gate_note}{audit_note}"
                    ),
                    retry=validation.attempt - 1,
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
            else:
                if speedup > 1.0:
                    # Correct and measured faster, but under the gate. That
                    # is not a failed direction - though a single timing this
                    # close to 1.0x can also be run-to-run noise, so say only
                    # what was measured and leave the direction open. When
                    # the version to beat's speed-of-light metric is
                    # saturated, a difference this small is measurement noise.
                    saturation = selection.attribution.binding_saturation(
                        measurement.ncu_summary
                    )
                    if (
                        saturation is not None
                        and saturation >= selection.attribution.SATURATION_LIMIT
                    ):
                        lesson = (
                            f"step {self.step_count} {choice.name}: correct, "
                            f"measured {speedup:.2f}x, not committed - the "
                            f"version to beat's speed-of-light metric is "
                            f"already at {saturation:.1f}%, so a difference "
                            "this small is measurement noise; do not treat it "
                            "as a direction"
                        )
                    else:
                        lesson = (
                            f"step {self.step_count} {choice.name}: correct, "
                            f"measured {speedup:.2f}x faster, below the "
                            f"{self.commit_gate:g}x commit gate so not "
                            "committed - a small gain or timing noise; this "
                            "direction is not ruled out"
                        )
                else:
                    lesson = self._slower_lesson(choice.name, speedup, record)
                if validation.first_error:
                    lesson += (
                        "; its first attempt failed with "
                        f"{validation.first_error[:200]}"
                    )
                self.lessons.append(lesson)
                self._record_attempt(
                    choice.name, kind="no_commit", speedup=speedup
                )
                self._save_attempt_snapshot(
                    choice.name, validation.code, base_path
                )
                self.agent_logger.info(
                    f"Step {self.step_count}: candidate below commit threshold "
                    f"({candidate_e2e:.6f} vs {ctx.current_e2e:.6f} ms e2e, "
                    f"{speedup:.3f}x < {self.commit_gate:g}x); "
                    "keeping current code."
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=True,
                    outcome=artifacts.STEP_NO_COMMIT,
                    e2e_ms=candidate_e2e,
                    speedup=speedup,
                    message=(
                        f"step {self.step_count}: passed, no commit, "
                        f"speedup {speedup:.3f}x "
                        f"< {self.commit_gate:g}x gate "
                        f"({seed_speedup:.2f}x vs seed){fallback_note}"
                        f"{identical_note}{perf_note}{near_gate_note}"
                    ),
                    retry=validation.attempt - 1,
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
            if speedup <= self.commit_gate:
                self._note_stale_round(diagnosis, choice)
                await self._maybe_schedule_continuation(
                    choice=choice,
                    diagnosis=diagnosis,
                    measurement=measurement,
                    validation=validation,
                    record=record,
                    speedup=speedup,
                    base_code=base_code,
                )
                self._keep_backup(
                    choice, validation, ctx.current_code, ctx.current_e2e, record
                )
            self._save_state(self.step_count + 1)

        best_version, best_e2e = self._best_committed()
        best_file = self.folder / f"V{best_version}" / "init.cu"
        self.agent_logger.info(
            f"Optimization finished. Best result: {best_file} "
            f"({self.initial_e2e:.6f} -> {best_e2e:.6f} ms e2e)"
            + (
                " - UNVERIFIED: this operator's verification is vacuous"
                if self.vacuous
                else ""
            )
        )