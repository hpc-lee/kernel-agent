import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents.resume import RunState, load_state, replay_history, save_state


class SyncResumeTests(unittest.TestCase):
    def test_replay_computes_bottleneck_streaks_and_stale_bottlenecks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = [
                {
                    "step": step,
                    "outcome": "no_commit",
                    "bottleneck": "b1",
                    "technique": "t1",
                    "success": True,
                    "message": f"step {step}: no commit",
                }
                for step in range(1, 5)
            ]
            (folder / "optimization_log.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            with patch(
                "src.agents.resume.config.MAX_ATTEMPTS_PER_BOTTLENECK", 4
            ):
                stats = replay_history(folder)
            self.assertEqual(stats["bottleneck_uncommitted"]["b1"], 4)
            self.assertEqual(stats["stale_bottlenecks"], ["b1"])
            self.assertEqual(stats["technique_uncommitted"]["t1"], 4)
            self.assertIn("bottleneck_streak_base", stats)
            self.assertIn("technique_streak_base", stats)

    def test_old_state_payload_gets_optional_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            payload = {
                "schema": 1,
                "operator_dir": "001",
                "gpu_sm": "sm_86",
                "driver_sha": "a",
                "ncu_driver_sha": "b",
                "seed_sha": "c",
                "num_iterations": 20,
                "commit_gate": 1.05,
                "next_step": 1,
                "version_count": 1,
                "current_code_sha": "d",
                "current_e2e": 1.0,
                "initial_e2e": 1.0,
                "vacuous": False,
                "stale_bottlenecks": [],
            }
            (folder / "state.json").write_text(json.dumps(payload))
            state = load_state(folder)
            self.assertEqual(state.backups, [])
            self.assertEqual(state.stale_bottlenecks, [])
            self.assertEqual(state.continuation, {})
            self.assertEqual(state.stale_rounds, 0)
            self.assertEqual(state.stale_round_diagnoses, [])

    def test_new_fields_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state = RunState(
                schema=1,
                operator_dir="001",
                gpu_sm="sm_86",
                driver_sha="a",
                ncu_driver_sha="b",
                seed_sha="c",
                num_iterations=20,
                commit_gate=1.05,
                next_step=3,
                version_count=1,
                current_code_sha="d",
                current_e2e=1.0,
                initial_e2e=1.0,
                vacuous=False,
                ncu_failures=0,
                ncu_deterministic_failures=0,
                attempts={},
                backups=[],
                stale_bottlenecks=["b1"],
                continuation={"strategy": "t1", "fix": "do x"},
                stale_rounds=2,
                stale_round_diagnoses=["step 1: b/t"],
            )
            save_state(folder, state)
            loaded = load_state(folder)
            self.assertEqual(loaded.stale_bottlenecks, ["b1"])
            self.assertEqual(loaded.continuation["strategy"], "t1")
            self.assertEqual(loaded.stale_rounds, 2)


    def test_streak_base_uses_versions_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "versions.jsonl").write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {"step": 0, "version": 0, "e2e_ms": 1.0},
                        {"step": 1, "version": 1, "e2e_ms": 0.5},
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            (folder / "optimization_log.jsonl").write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {
                            "step": 1,
                            "outcome": "committed",
                            "bottleneck": "b1",
                            "technique": "t1",
                            "success": True,
                            "message": "m",
                        },
                        {
                            "step": 2,
                            "outcome": "no_commit",
                            "bottleneck": "b2",
                            "technique": "t2",
                            "success": True,
                            "message": "m",
                        },
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            stats = replay_history(folder)
            # V0 + V1 are the two committed versions; attempts measured
            # after the step-1 commit belong to that version count.
            self.assertNotIn("t1", stats["technique_streak_base"])
            self.assertEqual(stats["technique_streak_base"]["t2"], 2)
            self.assertEqual(stats["bottleneck_streak_base"]["b2"], 2)


if __name__ == "__main__":
    unittest.main()
