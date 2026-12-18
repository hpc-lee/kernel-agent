import json
import unittest

from src.agents.population import (
    Action,
    ActionStats,
    Node,
    NodeStats,
    SEED_NODE_ID,
    archive_node_id,
    is_archive_node_id,
    is_valid_node_id,
    is_version_node_id,
    node_id_for_version,
    normalize_action,
    normalize_node_record,
    normalize_parent,
    validate_node_id,
)


class NodeIdTests(unittest.TestCase):
    def test_version_node_ids(self):
        self.assertEqual(node_id_for_version(0), "V0")
        self.assertEqual(node_id_for_version(1), "V1")
        self.assertEqual(node_id_for_version(27), "V27")
        for node_id in ("V0", "V1", "V27"):
            self.assertTrue(is_version_node_id(node_id))
            self.assertTrue(is_valid_node_id(node_id))
            self.assertEqual(validate_node_id(node_id), node_id)

    def test_archive_node_ids(self):
        self.assertEqual(archive_node_id(12), "A012")
        self.assertEqual(archive_node_id(12, 0), "A012")
        self.assertEqual(archive_node_id(12, 1), "A012-1")
        self.assertEqual(archive_node_id(3, 2), "A003-2")
        self.assertEqual(archive_node_id(1000), "A1000")
        for node_id in ("A000", "A012", "A012-0", "A012-3", "A1000"):
            self.assertTrue(is_archive_node_id(node_id))
            self.assertTrue(is_valid_node_id(node_id))
            self.assertEqual(validate_node_id(node_id), node_id)

    def test_invalid_node_ids_are_rejected(self):
        invalid = [
            "",
            "seed",
            "V",
            "V01",
            "V-1",
            "v1",
            "A12",
            "A012-",
            "A012-x",
            "A0012",
            "B012",
            None,
            1,
        ]
        for node_id in invalid:
            self.assertFalse(is_valid_node_id(node_id), node_id)
            with self.assertRaises(ValueError):
                validate_node_id(node_id)

    def test_id_helpers_reject_bad_numbers(self):
        for bad in (-1, 1.5, "1", True, None):
            with self.assertRaises(ValueError):
                node_id_for_version(bad)
            with self.assertRaises(ValueError):
                archive_node_id(bad)
        for bad_seq in (-1, 1.5, "1", True):
            with self.assertRaises(ValueError):
                archive_node_id(12, bad_seq)


class ActionAndNormalizationTests(unittest.TestCase):
    def test_action_constructors(self):
        self.assertEqual(Action.seed(), {"kind": "seed"})
        self.assertEqual(
            Action.small("tcgen05", "memory", 7),
            {
                "kind": "small",
                "strategy": "tcgen05",
                "bottleneck": "memory",
                "step": 7,
            },
        )
        self.assertEqual(Action.large("gemm", "compute", 8)["kind"], "large")
        self.assertEqual(
            Action.restart(9, target="V0"),
            {"kind": "restart", "step": 9, "target": "V0"},
        )

    def test_normalize_parent(self):
        self.assertIsNone(normalize_parent(None))
        self.assertIsNone(normalize_parent(""))
        self.assertEqual(normalize_parent("seed"), SEED_NODE_ID)
        self.assertEqual(normalize_parent("V3"), "V3")
        self.assertEqual(normalize_parent("A012-1"), "A012-1")

    def test_normalize_action(self):
        self.assertEqual(normalize_action(None), {"kind": "unknown"})
        self.assertEqual(normalize_action("not-a-dict"), {"kind": "unknown"})
        self.assertEqual(
            normalize_action({"kind": "mystery"}), {"kind": "unknown"}
        )
        self.assertEqual(normalize_action({}), {"kind": "unknown"})
        self.assertEqual(
            normalize_action(None, default=Action.seed()), {"kind": "seed"}
        )
        action = {"kind": "small", "strategy": "s", "bottleneck": "b", "step": 1}
        self.assertEqual(normalize_action(action), action)
        self.assertIsNot(normalize_action(action), action)


class SerializationTests(unittest.TestCase):
    def test_action_stats_json_roundtrip(self):
        stats = ActionStats(
            attempts=4,
            valid=3,
            commits=1,
            archives=1,
            best_speedup=1.25,
            reward_sum=0.75,
            reward_count=2,
        )
        payload = json.loads(json.dumps(stats.to_dict()))
        self.assertEqual(
            ActionStats.from_dict(payload), stats
        )
        self.assertEqual(ActionStats.from_dict({}), ActionStats())
        self.assertEqual(
            ActionStats.from_dict({"attempts": 2, "unknown": 9}),
            ActionStats(attempts=2),
        )

    def test_node_stats_json_roundtrip(self):
        stats = NodeStats(
            attempts=3,
            valid=2,
            commits=1,
            archives=1,
            last_attempt_step=5,
            last_commit_step=4,
            best_child_speedup=1.4,
            by_action={
                "tcgen05": ActionStats(
                    attempts=2, commits=1, best_speedup=1.4
                ),
                "tiling": ActionStats(attempts=1, archives=1),
            },
        )
        payload = json.loads(json.dumps(stats.to_dict()))
        self.assertEqual(NodeStats.from_dict(payload), stats)
        self.assertEqual(NodeStats.from_dict({}), NodeStats())
        self.assertEqual(
            NodeStats.from_dict(
                {
                    "attempts": 1,
                    "by_action": {"x": {"attempts": 2}, "bad": "skip"},
                    "unknown": True,
                }
            ),
            NodeStats(attempts=1, by_action={"x": ActionStats(attempts=2)}),
        )

    def test_node_json_roundtrip(self):
        node = Node(
            node_id="A012-1",
            kind="archive",
            parent="V3",
            action=Action.small("tcgen05", "memory", 12),
            step=12,
            e2e_ms=1.234,
            code_path="archive/A012-1.cu",
            code_sha256="abc123",
            status="archived",
            stats=NodeStats(
                attempts=1,
                valid=1,
                archives=1,
                last_attempt_step=13,
                best_child_speedup=0.9,
                by_action={"tcgen05": ActionStats(attempts=1, archives=1)},
            ),
        )
        payload = node.to_dict()
        self.assertEqual(
            set(payload),
            {
                "node_id",
                "kind",
                "parent",
                "action",
                "step",
                "e2e_ms",
                "code_path",
                "code_sha256",
                "status",
                "stats",
            },
        )
        encoded = json.dumps(payload)
        self.assertEqual(Node.from_dict(json.loads(encoded)), node)

    def test_optional_fields_can_be_none_or_missing(self):
        node = Node(node_id="V0", kind="committed", status="committed")
        self.assertIsNone(node.parent)
        self.assertIsNone(node.e2e_ms)
        self.assertEqual(node.action, {"kind": "seed"})
        payload = node.to_dict()
        payload.pop("e2e_ms")
        payload.pop("code_sha256")
        restored = Node.from_dict(payload)
        self.assertIsNone(restored.e2e_ms)
        self.assertEqual(restored.code_sha256, "")
        self.assertEqual(restored.action, {"kind": "seed"})


class LegacyRecordNormalizationTests(unittest.TestCase):
    def test_minimal_record_gets_defaults(self):
        node = Node.from_dict({"node_id": "V3"})
        self.assertEqual(node.node_id, "V3")
        self.assertEqual(node.kind, "committed")
        self.assertIsNone(node.parent)
        self.assertEqual(node.action, {"kind": "unknown"})
        self.assertEqual(node.step, 0)
        self.assertIsNone(node.e2e_ms)
        self.assertEqual(node.code_path, "")
        self.assertEqual(node.code_sha256, "")
        self.assertEqual(node.status, "available")
        self.assertEqual(node.stats, NodeStats())

    def test_seed_defaults_to_seed_action(self):
        node = Node.from_dict({"node_id": "V0"})
        self.assertEqual(node.action, {"kind": "seed"})
        self.assertIsNone(node.parent)

    def test_parent_seed_is_normalized(self):
        node = Node.from_dict(
            {"node_id": "V2", "parent": "seed", "e2e_ms": 2.5}
        )
        self.assertEqual(node.parent, "V0")
        self.assertEqual(node.e2e_ms, 2.5)

    def test_legacy_versions_row_is_normalized(self):
        raw = {
            "time": "2026-12-17T00:00:00",
            "step": 5,
            "version": 2,
            "bottleneck": "memory",
            "technique": "tcgen05",
            "success": True,
            "e2e_ms": 1.5,
            "unknown_key": "ignored",
        }
        node = Node.from_dict(raw)
        self.assertEqual(node.node_id, "V2")
        self.assertEqual(node.kind, "committed")
        self.assertIsNone(node.parent)
        self.assertEqual(
            node.action,
            {
                "kind": "small",
                "strategy": "tcgen05",
                "bottleneck": "memory",
                "step": 5,
            },
        )
        self.assertEqual(node.step, 5)
        self.assertEqual(node.e2e_ms, 1.5)
        self.assertEqual(node.stats, NodeStats())
        self.assertNotIn("unknown_key", node.to_dict())

    def test_unknown_action_stats_alias_and_unknown_keys(self):
        raw = {
            "node_id": "A012",
            "kind": "archive",
            "parent": "seed",
            "status": "archived",
            "action": {"kind": "weird"},
            "stats": {
                "attempts": 2,
                "last_attempt_step": 4,
                "by_action": {
                    "tcgen05": {"attempts": 1, "best_speedup": 1.25}
                },
                "extra": 1,
            },
            "extra": 2,
        }
        normalized = normalize_node_record(raw)
        self.assertEqual(
            set(normalized),
            {
                "node_id",
                "kind",
                "parent",
                "action",
                "step",
                "e2e_ms",
                "code_path",
                "code_sha256",
                "status",
                "stats",
            },
        )
        self.assertEqual(normalized["parent"], "V0")
        self.assertEqual(normalized["action"], {"kind": "unknown"})
        node = Node.from_dict(raw)
        self.assertEqual(node.parent, "V0")
        self.assertEqual(node.action, {"kind": "unknown"})
        self.assertEqual(node.stats.attempts, 2)
        self.assertEqual(node.stats.last_attempt_step, 4)
        self.assertEqual(
            node.stats.by_action,
            {"tcgen05": ActionStats(attempts=1, best_speedup=1.25)},
        )

        alias = Node.from_dict(
            {"node_id": "V1", "node_stats": {"commits": 3}}
        )
        self.assertEqual(alias.stats.commits, 3)

    def test_invalid_required_enums_raise(self):
        with self.assertRaises(ValueError):
            Node.from_dict({"node_id": "bad-id"})
        with self.assertRaises(ValueError):
            Node.from_dict({"node_id": "V1", "kind": "other"})
        with self.assertRaises(ValueError):
            Node.from_dict({"node_id": "V1", "status": "other"})
        with self.assertRaises(TypeError):
            normalize_node_record(None)


if __name__ == "__main__":
    unittest.main()
