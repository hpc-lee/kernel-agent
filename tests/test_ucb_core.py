import json
import math
import unittest

from src.agents import selector
from src.agents.population import Action, Node, NodeStats


def node(
    node_id,
    *,
    status="committed",
    code_path="auto",
    reward_sum=0.0,
    reward_count=0,
    stats_present=True,
):
    data = Node(
        node_id=node_id,
        kind="committed",
        action=Action.seed(),
        e2e_ms=1.0,
        code_path=f"{node_id}/init.cu" if code_path == "auto" else code_path,
        status=status,
        stats=NodeStats(),
    ).to_dict()
    if stats_present:
        data["stats"]["reward_sum"] = reward_sum
        data["stats"]["reward_count"] = reward_count
    else:
        data.pop("stats", None)
    return data


class NodeRewardStatsTests(unittest.TestCase):
    def test_reward_fields_roundtrip(self):
        stats = NodeStats(
            attempts=2,
            reward_sum=-0.75,
            reward_count=3,
        )
        payload = json.loads(json.dumps(stats.to_dict()))
        self.assertEqual(payload["reward_sum"], -0.75)
        self.assertEqual(payload["reward_count"], 3)
        self.assertEqual(NodeStats.from_dict(payload), stats)

    def test_old_record_and_invalid_values_default_to_zero(self):
        old = NodeStats.from_dict({"attempts": 1})
        self.assertEqual(old.reward_sum, 0.0)
        self.assertEqual(old.reward_count, 0)
        invalid = NodeStats.from_dict(
            {"reward_sum": "bad", "reward_count": "bad"}
        )
        self.assertEqual(invalid.reward_sum, 0.0)
        self.assertEqual(invalid.reward_count, 0)
        negative = NodeStats.from_dict({"reward_count": -4})
        self.assertEqual(negative.reward_count, 0)


class GradeRewardTests(unittest.TestCase):
    def test_committed_log_reward_and_clipping(self):
        self.assertAlmostEqual(
            selector.grade_reward(outcome="committed", speedup=1.0),
            0.0,
        )
        self.assertAlmostEqual(
            selector.grade_reward(outcome="committed", speedup=2.0),
            math.log(2.0),
        )
        self.assertEqual(
            selector.grade_reward(outcome="committed", speedup=100.0),
            selector.REWARD_COMMITTED_MAX,
        )
        self.assertEqual(
            selector.grade_reward(outcome="committed", speedup=0.0),
            selector.REWARD_COMMITTED_MIN,
        )
        self.assertEqual(
            selector.grade_reward(outcome="committed", speedup=-5.0),
            selector.REWARD_COMMITTED_MIN,
        )
        self.assertAlmostEqual(
            selector.grade_reward(outcome="committed", speedup=None),
            math.log(selector.DEFAULT_COMMIT_SPEEDUP),
        )

    def test_other_outcomes(self):
        self.assertEqual(
            selector.grade_reward(outcome="no_commit"), 0.05
        )
        for outcome in ("invalid", "compile_error", "error"):
            self.assertEqual(
                selector.grade_reward(outcome=outcome), -1.0
            )
        self.assertEqual(selector.grade_reward(outcome="mystery"), 0.0)
        self.assertEqual(selector.grade_reward(outcome=None), 0.0)


class UcbScoreTests(unittest.TestCase):
    def test_ucb_formula(self):
        total = 10
        expected = 1.0 + 1.4 * math.sqrt(math.log(11) / 3.0)
        self.assertAlmostEqual(
            selector.ucb_score(
                reward_sum=2.0,
                reward_count=2,
                total_visits=total,
                c=1.4,
            ),
            expected,
        )

    def test_unvisited_virtual_explore_bonus(self):
        total = 0
        unvisited = selector.ucb_score(
            reward_sum=0.0,
            reward_count=0,
            total_visits=total,
            c=1.4,
        )
        visited = selector.ucb_score(
            reward_sum=0.0,
            reward_count=1,
            total_visits=total,
            c=1.4,
        )
        self.assertAlmostEqual(
            unvisited,
            1.4 * math.sqrt(math.log(2.0) / 1.0),
        )
        self.assertGreater(unvisited, visited)
        self.assertEqual(
            selector.ucb_score(
                reward_sum=0.0,
                reward_count=0,
                total_visits=total,
                c=0.0,
            ),
            0.0,
        )
        self.assertEqual(
            selector.ucb_score(
                reward_sum=0.0,
                reward_count=-2,
                total_visits=-5,
                c=0.0,
            ),
            0.0,
        )


class SelectNodeUcbTests(unittest.TestCase):
    def test_exploit_steps_prefer_best_then_current(self):
        nodes = [
            node("V0", reward_sum=10.0, reward_count=1),
            node("V1", reward_sum=-1.0, reward_count=1),
            node("A001", status="archived", reward_sum=5.0, reward_count=1),
        ]
        # step 3 is not an explore step for explore_every=2.
        self.assertEqual(
            selector.select_node_ucb(
                nodes=nodes,
                best_node_id="V1",
                current_node_id="V0",
                step=3,
                explore_every=2,
            ),
            "V1",
        )
        self.assertEqual(
            selector.select_node_ucb(
                nodes=nodes,
                best_node_id="missing",
                current_node_id="V0",
                step=3,
                explore_every=2,
            ),
            "V0",
        )
        # explore_every <= 0 never schedules an explore step.
        self.assertEqual(
            selector.select_node_ucb(
                nodes=nodes,
                best_node_id="V1",
                current_node_id="V0",
                step=4,
                explore_every=0,
            ),
            "V1",
        )

    def test_explore_step_picks_highest_ucb_and_unvisited(self):
        nodes = [
            node("V1", reward_sum=-4.0, reward_count=2),
            node("A001", status="archived", reward_sum=0.0, reward_count=0),
        ]
        # V1 mean -2.0; unvisited A001 has 0 mean + full exploration bonus.
        self.assertEqual(
            selector.select_node_ucb(
                nodes=nodes,
                best_node_id="V1",
                current_node_id="V1",
                step=2,
                explore_every=2,
                c=1.4,
            ),
            "A001",
        )
        high = [
            node("V1", reward_sum=0.0, reward_count=5),
            node("A002", status="archived", reward_sum=8.0, reward_count=1),
        ]
        self.assertEqual(
            selector.select_node_ucb(
                nodes=high,
                best_node_id="V1",
                current_node_id="V1",
                step=4,
                explore_every=2,
                c=1.4,
            ),
            "A002",
        )

    def test_tie_break_and_missing_nodes(self):
        # Both unvisited with identical score: node_id lexicographic.
        nodes = [
            node("A002", status="archived", reward_count=0),
            node("A001", status="archived", reward_count=0),
            node("V2", status="missing", reward_sum=99.0, reward_count=1),
            node("V3", code_path="", reward_sum=99.0, reward_count=1),
        ]
        self.assertEqual(
            selector.select_node_ucb(
                nodes=nodes,
                best_node_id=None,
                current_node_id=None,
                step=2,
                explore_every=2,
            ),
            "A001",
        )
        self.assertIsNone(
            selector.select_node_ucb(
                nodes=[
                    node("V2", status="missing"),
                    node("V3", code_path=""),
                ],
                best_node_id=None,
                current_node_id=None,
                step=2,
            )
        )
        self.assertIsNone(
            selector.select_node_ucb(
                nodes=[],
                best_node_id=None,
                current_node_id=None,
                step=2,
            )
        )

    def test_missing_stats_and_top_level_rewards(self):
        nodes = [
            node("A001", status="archived", stats_present=False),
            node("A002", status="archived", reward_sum=100.0, reward_count=1),
        ]
        nodes[0]["reward_sum"] = -10.0
        nodes[0]["reward_count"] = 1
        self.assertEqual(
            selector.select_node_ucb(
                nodes=nodes,
                best_node_id=None,
                current_node_id=None,
                step=2,
                explore_every=2,
            ),
            "A002",
        )


if __name__ == "__main__":
    unittest.main()
