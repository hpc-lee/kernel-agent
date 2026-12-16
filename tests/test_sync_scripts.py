import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts import audit_knowledge, derive_witnesses, measure_pytorch_reference
from scripts import summarize_experiment


class SyncScriptTests(unittest.TestCase):
    def test_derive_witnesses_from_sass(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "mma_sync_instructions.sass").write_text(
                "/*0000*/ HMMA.1688.F32.TF32 R0, R1, R2 ;\n",
                encoding="utf-8",
            )
            (directory / "spill_elimination.sass").write_text(
                "/*0000*/ FADD R0, R1, R2 ;\n", encoding="utf-8"
            )
            payload = derive_witnesses.derive_directory(directory)
            self.assertEqual(payload["version"], 3)
            self.assertIn(
                "mma", payload["techniques"]["mma_sync_instructions"]["any"]
            )
            self.assertEqual(
                payload["techniques"]["spill_elimination"]["count"][0][
                    "opcode"
                ],
                "LDL",
            )

    def test_eight_op_reference_specs(self):
        path = Path("scripts/reference_specs_8ops.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["specs"]), 8)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            measure_pytorch_reference.main(
                ["--spec", str(path), "--list"]
            )
        output = buffer.getvalue()
        self.assertIn("003_Batched_matrix_multiplication", output)
        self.assertIn("089_cumsum", output)

    def test_summarize_operator_has_no_name_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "versions.jsonl").write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {"version": 0, "e2e_ms": 10.0},
                        {"version": 1, "e2e_ms": 5.0},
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
                            "step": 0,
                            "outcome": "committed",
                            "e2e_ms": 10.0,
                            "speedup": None,
                        },
                        {
                            "step": 1,
                            "outcome": "committed",
                            "bottleneck": "b",
                            "technique": "t",
                            "e2e_ms": 5.0,
                            "speedup": 2.0,
                        },
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            info = summarize_experiment.summarize_operator(folder, 1.05)
            self.assertEqual(info["commits"], 1)
            self.assertEqual(info["best_ms"], 5.0)
            self.assertEqual(info["steps"], 1)

    def test_audit_knowledge_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            op = exp / "001_Test"
            op.mkdir(parents=True)
            (op / "optimization_log.jsonl").write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {
                            "step": 1,
                            "bottleneck": "b1",
                            "technique": "t1",
                            "outcome": "committed",
                            "speedup": 1.2,
                        },
                        {
                            "step": 2,
                            "bottleneck": "b1",
                            "technique": "t1",
                            "outcome": "no_commit",
                            "speedup": 0.9,
                        },
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            stats = audit_knowledge.collect([exp])
            rows = audit_knowledge.summarize(stats)
            self.assertEqual(rows[0]["attempts"], 2)
            self.assertEqual(rows[0]["commits"], 1)
            self.assertEqual(rows[0]["validated"], 2)

    def test_runner_scripts_exist(self):
        for name in (
            "launch_ab.sh",
            "smoke_1op.sh",
            "run_validation_5ops.sh",
            "run_ab_8ops.sh",
            "run_arm_c.sh",
            "run_deepE_gate_on.sh",
            "run_deepE_gate_off.sh",
        ):
            path = Path("scripts") / name
            self.assertTrue(path.exists(), name)


if __name__ == "__main__":
    unittest.main()
