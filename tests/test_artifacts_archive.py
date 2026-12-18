import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.agents import artifacts
from src.agents.population import Action, NodeStats


LEGACY_VERSION_KEYS = [
    "time",
    "step",
    "version",
    "bottleneck",
    "technique",
    "success",
    "e2e_ms",
    "kernel_ms",
    "non_kernel_ms",
    "profiled_step",
    "message",
]


class VersionNodeFieldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _rows(self, name):
        return [
            json.loads(line)
            for line in (self.folder / name)
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_legacy_log_version_has_exact_old_keys_and_order(self):
        artifacts.log_version(
            self.folder,
            step=0,
            version=0,
            bottleneck=None,
            technique=None,
            e2e_ms=1.5,
            message="seed",
        )
        row = self._rows("versions.jsonl")[0]
        self.assertEqual(list(row), LEGACY_VERSION_KEYS)
        for key in ("node_id", "parent", "action", "node_stats"):
            self.assertNotIn(key, row)

    def test_legacy_commit_version_has_exact_old_keys(self):
        artifacts.commit_version(
            self.folder,
            step=1,
            version=1,
            code="code",
            e2e_ms=0.9,
            bottleneck="b",
            technique="t",
            message="m",
        )
        row = self._rows("versions.jsonl")[0]
        self.assertEqual(list(row), LEGACY_VERSION_KEYS)
        for key in ("node_id", "parent", "action", "node_stats"):
            self.assertNotIn(key, row)

    def test_log_version_writes_supplied_node_fields(self):
        action = Action.small("tcgen05", "memory", 2)
        stats = NodeStats(attempts=2, commits=1).to_dict()
        artifacts.log_version(
            self.folder,
            step=2,
            version=2,
            bottleneck="memory",
            technique="tcgen05",
            e2e_ms=0.7,
            message="m",
            node_id="V2",
            parent="V1",
            action=action,
            node_stats=stats,
        )
        row = self._rows("versions.jsonl")[0]
        self.assertEqual(row["node_id"], "V2")
        self.assertEqual(row["parent"], "V1")
        self.assertEqual(row["action"], action)
        self.assertEqual(row["node_stats"], stats)

    def test_commit_version_writes_supplied_node_fields(self):
        target = artifacts.commit_version(
            self.folder,
            step=3,
            version=3,
            code="code",
            e2e_ms=0.6,
            message="m",
            node_id="V3",
            parent="V2",
            action=Action.small("tiling", "memory", 3),
            node_stats=NodeStats(attempts=1),
        )
        self.assertEqual(target, self.folder / "V3" / "init.cu")
        row = self._rows("versions.jsonl")[0]
        self.assertEqual(row["node_id"], "V3")
        self.assertEqual(row["parent"], "V2")
        self.assertEqual(row["action"]["kind"], "small")
        self.assertEqual(row["node_stats"]["attempts"], 1)

    def test_explicit_parent_none_is_omitted(self):
        artifacts.log_version(
            self.folder,
            step=0,
            version=0,
            bottleneck=None,
            technique=None,
            e2e_ms=1.0,
            message="seed",
            node_id="V0",
            parent=None,
            action={"kind": "seed"},
            node_stats={},
        )
        row = self._rows("versions.jsonl")[0]
        self.assertEqual(row["node_id"], "V0")
        self.assertNotIn("parent", row)
        self.assertEqual(row["action"], {"kind": "seed"})
        self.assertEqual(row["node_stats"], {})

    def test_update_version_profile_preserves_node_fields(self):
        action = Action.small("tcgen05", "memory", 1)
        stats = NodeStats(
            attempts=1,
            commits=1,
            by_action={},
        ).to_dict()
        artifacts.log_version(
            self.folder,
            step=1,
            version=1,
            bottleneck="memory",
            technique="tcgen05",
            e2e_ms=0.8,
            message="m",
            node_id="V1",
            parent="V0",
            action=action,
            node_stats=stats,
        )
        artifacts.update_version_profile(self.folder, 1, 0.7, 0.1, 2)
        row = self._rows("versions.jsonl")[0]
        self.assertEqual(row["kernel_ms"], 0.7)
        self.assertEqual(row["non_kernel_ms"], 0.1)
        self.assertEqual(row["profiled_step"], 2)
        self.assertEqual(row["node_id"], "V1")
        self.assertEqual(row["parent"], "V0")
        self.assertEqual(row["action"], action)
        self.assertEqual(row["node_stats"], stats)


class ArchiveIoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _rows(self, name):
        return [
            json.loads(line)
            for line in (self.folder / name)
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_save_archive_code_reuses_and_overwrites(self):
        code = "__global__ void k() {}\n"
        rel = artifacts.save_archive_code(self.folder, "A012", code)
        self.assertEqual(rel, "archive/A012.cu")
        path = self.folder / rel
        self.assertEqual(path.read_text(encoding="utf-8"), code)

        self.assertEqual(
            artifacts.save_archive_code(self.folder, "A012", code), rel
        )
        changed = code + "// changed\n"
        self.assertEqual(
            artifacts.save_archive_code(self.folder, "A012", changed), rel
        )
        self.assertEqual(path.read_text(encoding="utf-8"), changed)

        rel2 = artifacts.save_archive_code(self.folder, "A012-1", code)
        self.assertEqual(rel2, "archive/A012-1.cu")
        self.assertEqual(
            (self.folder / rel2).read_text(encoding="utf-8"), code
        )
        with self.assertRaises(ValueError):
            artifacts.save_archive_code(self.folder, "../bad", code)

    def test_append_and_load_archive_node(self):
        code = "__global__ void archived() {}\n"
        rel = artifacts.save_archive_code(self.folder, "A012", code)
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        payload = {
            "node_id": "A012",
            "parent": "V3",
            "action": Action.small("tcgen05", "memory", 12),
            "step": 12,
            "e2e_ms": 2.34,
            "speedup_vs_base": 0.47,
            "speedup_vs_incumbent": 0.47,
            "code_path": rel,
            "code_sha256": digest,
            "mechanism_present": True,
            "mechanism_delivered": False,
            "expected_mechanism": ["tcgen05_mma"],
            "features": {"tcgen05_mma": True},
            "source_review": None,
            "validation": {"correct": True, "vacuous": False},
            "profile_path": None,
        }
        row = artifacts.append_archive_node(self.folder, payload)
        self.assertRegex(
            row["time"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"
        )
        self.assertEqual(row["created_at_step"], 12)
        for key, value in payload.items():
            self.assertEqual(row[key], value, key)
        self.assertEqual(
            self._rows("archive.jsonl")[0], row
        )
        self.assertEqual(
            artifacts.load_archive_nodes(self.folder), [row]
        )
        self.assertEqual(
            hashlib.sha256(
                (self.folder / row["code_path"])
                .read_text(encoding="utf-8")
                .encode("utf-8")
            ).hexdigest(),
            row["code_sha256"],
        )

    def test_archive_minimal_payload_writes_nulls_and_extra_keys(self):
        row = artifacts.append_archive_node(
            self.folder, {"node_id": "A013", "custom": 7}
        )
        self.assertEqual(row["node_id"], "A013")
        self.assertEqual(row["custom"], 7)
        self.assertIsNone(row["step"])
        self.assertIsNone(row["created_at_step"])
        for key in (
            "parent",
            "action",
            "e2e_ms",
            "speedup_vs_base",
            "speedup_vs_incumbent",
            "code_path",
            "code_sha256",
            "mechanism_present",
            "mechanism_delivered",
            "expected_mechanism",
            "features",
            "source_review",
            "validation",
            "profile_path",
        ):
            self.assertIn(key, row)
            self.assertIsNone(row[key], key)
        self.assertEqual(artifacts.load_archive_nodes(self.folder), [row])

    def test_load_archive_nodes_missing_and_malformed(self):
        self.assertEqual(artifacts.load_archive_nodes(self.folder), [])
        (self.folder / "archive.jsonl").write_text(
            'not json\n{"node_id": "A001"}\n[]\n{"broken"\n',
            encoding="utf-8",
        )
        self.assertEqual(
            artifacts.load_archive_nodes(self.folder),
            [{"node_id": "A001"}],
        )
        (self.folder / "archive.jsonl").write_bytes(b"\xff\xfe\x00")
        self.assertEqual(artifacts.load_archive_nodes(self.folder), [])

    def test_archive_does_not_touch_versions_or_best_committed(self):
        from src.agents.agent import KernelAgent

        artifacts.commit_version(
            self.folder,
            step=0,
            version=0,
            code="seed",
            e2e_ms=2.0,
            message="seed",
        )
        artifacts.commit_version(
            self.folder,
            step=1,
            version=1,
            code="v1",
            e2e_ms=1.0,
            message="m",
        )
        versions_before = (self.folder / "versions.jsonl").read_bytes()
        code = "fast archived candidate"
        rel = artifacts.save_archive_code(self.folder, "A005", code)
        artifacts.append_archive_node(
            self.folder,
            {
                "node_id": "A005",
                "parent": "V1",
                "step": 5,
                "e2e_ms": 0.01,
                "code_path": rel,
                "code_sha256": hashlib.sha256(
                    code.encode("utf-8")
                ).hexdigest(),
                "mechanism_present": True,
            },
        )
        self.assertEqual(
            (self.folder / "versions.jsonl").read_bytes(), versions_before
        )
        versions_rows = self._rows("versions.jsonl")
        self.assertEqual([row["version"] for row in versions_rows], [0, 1])
        agent = object.__new__(KernelAgent)
        agent.folder = self.folder
        agent.version_count = 2
        agent.current_e2e = 1.0
        agent.initial_e2e = 2.0
        self.assertEqual(agent._best_committed(), (1, 1.0))


if __name__ == "__main__":
    unittest.main()
