import json
import unittest

from src.agents import selector


def node(
    node_id,
    *,
    e2e_ms=1.0,
    action=None,
    kind="committed",
    status="committed",
    code_path=None,
):
    return {
        "node_id": node_id,
        "kind": kind,
        "parent": None,
        "action": action if action is not None else {"kind": "seed"},
        "step": 0,
        "e2e_ms": e2e_ms,
        "code_path": (
            code_path
            if code_path is not None
            else f"{node_id}/init.cu"
        ),
        "code_sha256": "",
        "status": status,
        "stats": {},
    }


def action(bottleneck=None, strategy=None):
    value = {"kind": "small", "step": 1}
    if bottleneck is not None:
        value["bottleneck"] = bottleneck
    if strategy is not None:
        value["strategy"] = strategy
    return value


class PlateauStateTests(unittest.TestCase):
    def test_requires_min_steps_without_commit(self):
        state = selector.PlateauState()
        for step in range(1, 10):
            state.observe(step, 1.0, False)
        self.assertFalse(state.is_plateau(9))
        self.assertFalse(state.is_plateau(9, 1.0))
        self.assertTrue(state.is_plateau(10))
        self.assertTrue(state.is_plateau(10, 1.0))

    def test_requires_window_plus_one_history_points(self):
        state = selector.PlateauState(
            window=3, min_steps_without_commit=1
        )
        for step in (1, 2, 3):
            state.observe(step, 1.0, False)
        self.assertFalse(state.is_plateau(3))
        state.observe(4, 1.0, False)
        self.assertTrue(state.is_plateau(4))

    def test_noise_floor_boundary(self):
        good = selector.PlateauState(
            window=3, noise_floor=0.015, min_steps_without_commit=2
        )
        for step, value in (
            (1, 1.0),
            (2, 1.0),
            (3, 0.99),
            (4, 1.0),
            (5, 1.0),
        ):
            good.observe(step, value, False)
        # prior best 1.0, recent best 0.99 >= 1.0 * (1 - 0.015)
        self.assertTrue(good.is_plateau(5))

        bad = selector.PlateauState(
            window=3, noise_floor=0.015, min_steps_without_commit=2
        )
        for step, value in (
            (1, 1.0),
            (2, 1.0),
            (3, 0.98),
            (4, 1.0),
            (5, 1.0),
        ):
            bad.observe(step, value, False)
        # recent best 0.98 < 0.985: a real >1.5% improvement
        self.assertFalse(bad.is_plateau(5))

    def test_observe_replaces_same_step_and_commit_resets_clock(self):
        state = selector.PlateauState(
            min_steps_without_commit=10
        )
        state.observe(1, 1.0, False)
        state.observe(1, 0.9, False)
        self.assertEqual(
            state.history, [{"step": 1, "best_e2e": 0.9}]
        )
        for step in range(2, 10):
            state.observe(step, 0.9, False)
        state.observe(10, 0.8, True)
        self.assertEqual(state.last_commit_step, 10)
        self.assertEqual(state.mode, selector.MODE_CONTINUE)
        self.assertIn(
            {"step": 1, "best_e2e": 0.9}, state.history
        )
        for step in range(11, 20):
            state.observe(step, 0.8, False)
        self.assertFalse(state.is_plateau(19, 0.8))
        self.assertTrue(state.is_plateau(20, 0.8))

    def test_mark_fallback_and_cooldown(self):
        state = selector.PlateauState(
            min_steps_without_commit=10
        )
        for step in range(1, 20):
            state.observe(step, 1.0, False)
        state.mark_fallback(20)
        self.assertEqual(state.last_fallback_step, 20)
        self.assertEqual(state.mode, selector.MODE_FALLBACK)
        self.assertFalse(state.is_plateau(29, 1.0))
        self.assertTrue(state.is_plateau(30, 1.0))
        state.enter_continue()
        self.assertEqual(state.mode, selector.MODE_CONTINUE)

    def test_fallback_hold_window_and_release_on_commit(self):
        state = selector.PlateauState()
        state.mark_fallback(5, "A001")
        self.assertEqual(state.last_fallback_step, 5)
        self.assertEqual(state.mode, selector.MODE_FALLBACK)
        self.assertEqual(state.fallback_node_id, "A001")
        self.assertTrue(state.fallback_hold_active(5, 10))
        self.assertTrue(state.fallback_hold_active(15, 10))
        self.assertFalse(state.fallback_hold_active(16, 10))
        self.assertFalse(state.fallback_hold_active(4, 10))
        self.assertFalse(state.fallback_hold_active(5, 0))
        self.assertFalse(state.fallback_hold_active(5, -1))

        state.observe(7, 0.9, committed=True)
        self.assertIsNone(state.fallback_node_id)
        self.assertEqual(state.last_fallback_step, 5)
        self.assertEqual(state.last_commit_step, 7)
        self.assertEqual(state.mode, selector.MODE_CONTINUE)
        self.assertFalse(state.fallback_hold_active(8, 10))

        state.mark_fallback(20)
        self.assertIsNone(state.fallback_node_id)
        self.assertFalse(state.fallback_hold_active(21, 10))

    def test_json_roundtrip_and_missing_fields(self):
        state = selector.PlateauState(
            window=4,
            noise_floor=0.02,
            min_steps_without_commit=8,
            last_commit_step=3,
            last_fallback_step=5,
            mode=selector.MODE_FALLBACK,
            fallback_node_id="A001",
        )
        state.observe(1, 1.0, False)
        state.observe(2, 0.9, False)
        payload = json.loads(json.dumps(state.to_dict()))
        restored = selector.PlateauState.from_dict(payload)
        self.assertEqual(restored, state)
        self.assertEqual(
            set(payload),
            {
                "window",
                "noise_floor",
                "min_steps_without_commit",
                "last_commit_step",
                "last_fallback_step",
                "history",
                "mode",
                "fallback_node_id",
            },
        )

        old = selector.PlateauState.from_dict(
            {
                "history": [{"step": 2, "best_e2e": 1.2}],
                "unknown": 9,
            }
        )
        self.assertEqual(old.window, 3)
        self.assertEqual(old.noise_floor, 0.015)
        self.assertEqual(old.min_steps_without_commit, 10)
        self.assertEqual(old.last_commit_step, 0)
        self.assertIsNone(old.last_fallback_step)
        self.assertIsNone(old.fallback_node_id)
        self.assertEqual(old.mode, selector.MODE_INITIAL)
        self.assertEqual(
            old.history, [{"step": 2, "best_e2e": 1.2}]
        )
        self.assertEqual(
            selector.PlateauState.from_dict({}), selector.PlateauState()
        )


class HeadroomTests(unittest.TestCase):
    NAMES = ("a", "b", "c", "d")

    def test_headroom_score_counts_missing_and_false(self):
        self.assertEqual(
            selector.headroom_score({"a": True, "b": False}, self.NAMES),
            3,
        )
        self.assertEqual(
            selector.headroom_score(
                {"a": True, "b": True, "c": True, "d": True}, self.NAMES
            ),
            0,
        )
        self.assertEqual(selector.headroom_score(None, self.NAMES), 4)
        self.assertEqual(selector.headroom_score({}, self.NAMES), 4)
        self.assertEqual(
            selector.headroom_score({"a": True}, (n for n in ("a", "b"))),
            1,
        )

    def test_feature_gap_is_signed_difference(self):
        a = {"a": False, "b": False, "c": True, "d": False}
        b = {"a": True, "b": True, "c": False, "d": False}
        self.assertEqual(selector.feature_gap(a, b, self.NAMES), 1)
        self.assertEqual(selector.feature_gap(b, a, self.NAMES), -1)
        self.assertEqual(
            selector.feature_gap(None, {"a": True}, ("a",)), 1
        )


class FallbackCandidateTests(unittest.TestCase):
    def test_seed_and_per_direction_best_ordered_by_e2e(self):
        nodes = [
            node("V0", e2e_ms=2.0, action={"kind": "seed"}),
            node(
                "V1",
                e2e_ms=1.8,
                action=action(bottleneck="compute", strategy="tcgen05"),
            ),
            node(
                "V2",
                e2e_ms=1.8,
                action=action(bottleneck="compute", strategy="tcgen05"),
            ),
            node(
                "A009",
                e2e_ms=1.5,
                action=action(bottleneck="memory", strategy="tiling"),
                kind="archive",
                status="archived",
                code_path="archive/A009.cu",
            ),
            node(
                "A010",
                e2e_ms=1.2,
                action=action(bottleneck="memory", strategy="other"),
                kind="archive",
                status="archived",
                code_path="archive/A010.cu",
            ),
            node(
                "A011",
                e2e_ms=1.0,
                action=action(strategy="strategy_only"),
                kind="archive",
                status="archived",
                code_path="archive/A011.cu",
            ),
            node(
                "A012",
                e2e_ms=None,
                action=action(strategy="neutral"),
                kind="archive",
                status="archived",
                code_path="archive/A012.cu",
            ),
            node(
                "A013",
                e2e_ms=0.5,
                action=action(bottleneck="missing"),
                status="missing",
                code_path="",
            ),
        ]
        self.assertEqual(
            selector.fallback_candidates(nodes),
            ["A011", "A010", "V1", "V0", "A012"],
        )

    def test_custom_seed_id_and_no_seed(self):
        nodes = [
            node("seed", e2e_ms=2.0, action={"kind": "seed"}),
            node(
                "A1",
                e2e_ms=1.0,
                action=action(bottleneck="memory"),
                kind="archive",
                status="archived",
                code_path="archive/A1.cu",
            ),
        ]
        self.assertEqual(
            selector.fallback_candidates(nodes, seed_id="seed"),
            ["A1", "seed"],
        )
        self.assertEqual(
            selector.fallback_candidates(nodes[1:]),
            ["A1"],
        )


class SelectNodeTests(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            node("V0", e2e_ms=2.0, action={"kind": "seed"}),
            node(
                "V1",
                e2e_ms=1.0,
                action=action(bottleneck="compute", strategy="tcgen05"),
            ),
            node(
                "A001",
                e2e_ms=1.1,
                action=action(bottleneck="memory", strategy="tiling"),
                kind="archive",
                status="archived",
                code_path="archive/A001.cu",
            ),
            node(
                "A002",
                e2e_ms=0.5,
                action=action(bottleneck="dead"),
                kind="archive",
                status="missing",
                code_path="archive/A002.cu",
            ),
        ]

    def test_initial_and_continue_default_to_best_then_current(self):
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id="V0",
                best_node_id="V1",
                nodes=self.nodes,
            ),
            "V1",
        )
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_CONTINUE,
                current_node_id="V0",
                best_node_id="V1",
                nodes=self.nodes,
            ),
            "V1",
        )
        # Best unavailable -> current; both unavailable -> first available.
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id="V0",
                best_node_id="A002",
                nodes=self.nodes,
            ),
            "V0",
        )
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_CONTINUE,
                current_node_id=None,
                best_node_id=None,
                nodes=self.nodes,
            ),
            "V0",
        )
        self.assertIsNone(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id=None,
                best_node_id=None,
                nodes=[self.nodes[3]],
            )
        )

    def test_headroom_picks_slower_node_with_more_missing_features(self):
        names = ("a", "b", "c")
        features_by_node = {
            "V1": {"a": True, "b": True, "c": True},
            "A001": {"a": False, "b": False, "c": True},
            "V0": {"a": False, "b": False, "c": True},
        }
        chosen = selector.select_node(
            mode=selector.MODE_INITIAL,
            current_node_id="V1",
            best_node_id="V1",
            nodes=self.nodes,
            features_by_node=features_by_node,
            feature_names=names,
            headroom_min_gap=2,
            max_slowdown=1.5,
        )
        # V0 (e2e 2.0) is outside 1.5x; A001 (1.1) qualifies with gap 2.
        self.assertEqual(chosen, "A001")

    def test_headroom_rejects_slowdown_and_falls_back_to_best(self):
        names = ("a", "b", "c")
        # A001 misses all 3 features but is too slow (>1.5x best's 1.0).
        nodes = [
            node(
                "V1",
                e2e_ms=1.0,
                action=action(bottleneck="compute"),
            ),
            node(
                "A001",
                e2e_ms=1.6,
                action=action(bottleneck="memory"),
                kind="archive",
                status="archived",
                code_path="archive/A001.cu",
            ),
        ]
        features_by_node = {
            "V1": {"a": True, "b": True, "c": True},
            "A001": {"a": False, "b": False, "c": False},
        }
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_CONTINUE,
                current_node_id="V1",
                best_node_id="V1",
                nodes=nodes,
                features_by_node=features_by_node,
                feature_names=names,
            ),
            "V1",
        )
        # Missing gap also falls back to best.
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_CONTINUE,
                current_node_id="V1",
                best_node_id="V1",
                nodes=nodes,
                features_by_node=features_by_node,
                feature_names=names,
                headroom_min_gap=4,
            ),
            "V1",
        )

    def test_headroom_tie_breaks_by_headroom_then_e2e_then_node_id(self):
        names = ("a", "b", "c")
        nodes = [
            node("V1", e2e_ms=1.0, action=action(bottleneck="compute")),
            node(
                "V2",
                e2e_ms=1.2,
                action=action(bottleneck="memory"),
                status="archived",
                kind="archive",
                code_path="archive/A2.cu",
            ),
            node(
                "V3",
                e2e_ms=1.2,
                action=action(bottleneck="memory2"),
                status="archived",
                kind="archive",
                code_path="archive/A3.cu",
            ),
            node(
                "V4",
                e2e_ms=1.3,
                action=action(bottleneck="memory3"),
                status="archived",
                kind="archive",
                code_path="archive/A4.cu",
            ),
        ]
        features_by_node = {
            "V1": {"a": True, "b": True, "c": True},
            "V2": {"a": False, "b": False, "c": True},
            "V3": {"a": False, "b": False, "c": True},
            "V4": {"a": False, "b": False, "c": False},
        }
        # V4 has one more missing feature than V2/V3, so it wins despite
        # being slightly slower; V2 and V3 tie otherwise (e2e and score),
        # so the node_id tie-break would pick V2.
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id="V1",
                best_node_id="V1",
                nodes=nodes,
                features_by_node=features_by_node,
                feature_names=names,
            ),
            "V4",
        )
        features_by_node["V4"] = {"a": False, "b": False, "c": True}
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id="V1",
                best_node_id="V1",
                nodes=nodes,
                features_by_node=features_by_node,
                feature_names=names,
            ),
            "V2",
        )

    def test_fallback_avoids_current_and_uses_seed_when_needed(self):
        chosen = selector.select_node(
            mode=selector.MODE_FALLBACK,
            current_node_id="A001",
            best_node_id="A001",
            nodes=self.nodes,
        )
        # fallback order: V1 (1.0), V0 (2.0); A001 is current.
        self.assertEqual(chosen, "V1")
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_FALLBACK,
                current_node_id="V1",
                best_node_id="V1",
                nodes=self.nodes,
            ),
            "A001",
        )
        only_current = [node("V1", e2e_ms=1.0)]
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_FALLBACK,
                current_node_id="V1",
                best_node_id="V1",
                nodes=only_current,
            ),
            "V1",
        )
        # Missing current does not prevent choosing the available seed.
        nodes = [
            node("V0", e2e_ms=2.0, action={"kind": "seed"}),
            node(
                "A002",
                e2e_ms=0.5,
                action=action(bottleneck="dead"),
                kind="archive",
                status="missing",
                code_path="archive/A002.cu",
            ),
        ]
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_FALLBACK,
                current_node_id="A002",
                best_node_id="A002",
                nodes=nodes,
            ),
            "V0",
        )

    def test_missing_nodes_are_skipped(self):
        nodes = [
            node(
                "V1",
                e2e_ms=1.0,
                action=action(bottleneck="compute"),
                status="missing",
                code_path="V1/init.cu",
            ),
            node(
                "V0",
                e2e_ms=2.0,
                action={"kind": "seed"},
                status="committed",
                code_path="V0/init.cu",
            ),
        ]
        self.assertEqual(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id="V1",
                best_node_id="V1",
                nodes=nodes,
            ),
            "V0",
        )
        # A usable-status node with an empty code_path is also skipped.
        nodes[1]["code_path"] = ""
        self.assertIsNone(
            selector.select_node(
                mode=selector.MODE_INITIAL,
                current_node_id=None,
                best_node_id=None,
                nodes=nodes,
            )
        )


if __name__ == "__main__":
    unittest.main()
