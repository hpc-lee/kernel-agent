import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.agents.knowledge import (
    DEFAULT_ROOT,
    PRIORITY_CLASSES,
    KnowledgeBase,
    normalize_priority_class,
)

P1_BOTTLENECKS = {
    "compute_throughput_saturated",
    "memory_bandwidth_saturated",
    "high_level_inefficiency",
}
P3_BOTTLENECKS = {
    "instruction_mix_suboptimal",
    "instruction_cache_bound",
    "dependency_latency_bound",
}


class BottleneckPriorityClassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_all_24_entries_have_valid_priority_class(self):
        self.assertEqual(len(self.kb.bottlenecks), 24)
        classes = {}
        for name, bottleneck in self.kb.bottlenecks.items():
            self.assertIn(bottleneck.priority_class, PRIORITY_CLASSES)
            classes[name] = bottleneck.priority_class
        self.assertEqual(
            {n for n, c in classes.items() if c == "P1"},
            P1_BOTTLENECKS,
        )
        self.assertEqual(
            {n for n, c in classes.items() if c == "P3"},
            P3_BOTTLENECKS,
        )
        self.assertEqual(
            {n for n, c in classes.items() if c == "P2"},
            set(classes) - P1_BOTTLENECKS - P3_BOTTLENECKS,
        )
        self.assertEqual(sum(c == "P2" for c in classes.values()), 18)

    def test_raw_json_entries_carry_priority_class(self):
        raw = json.loads(
            (DEFAULT_ROOT / "optimization_database.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(raw), 24)
        for name, entry in raw.items():
            self.assertIn(entry.get("priority_class"), PRIORITY_CLASSES, name)

    def test_normalize_missing_and_invalid_default_to_p2(self):
        self.assertEqual(normalize_priority_class("P1"), "P1")
        self.assertEqual(normalize_priority_class("p3"), "P3")
        self.assertEqual(normalize_priority_class(" P2 "), "P2")
        for value in (None, "", "P4", "high", 1, [], "P1 "):
            if value == "P1 ":
                self.assertEqual(normalize_priority_class(value), "P1")
            else:
                self.assertEqual(normalize_priority_class(value), "P2")

    def test_loader_missing_and_invalid_fall_back_to_p2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            shutil.copytree(DEFAULT_ROOT, root)
            path = root / "optimization_database.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["high_level_inefficiency"].pop("priority_class")
            raw["memory_bandwidth_saturated"]["priority_class"] = "P9"
            path.write_text(
                json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            kb = KnowledgeBase.load(root)
        self.assertEqual(
            kb.bottleneck("high_level_inefficiency").priority_class, "P2"
        )
        self.assertEqual(
            kb.bottleneck("memory_bandwidth_saturated").priority_class, "P2"
        )
        self.assertEqual(
            kb.bottleneck("instruction_cache_bound").priority_class, "P3"
        )


class PriorityConfigTests(unittest.TestCase):
    def test_defaults_and_env_override(self):
        import os
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        keys = (
            "SEARCH_PRIORITY_CLASSES",
            "SEARCH_P1_STALE_LIMIT",
            "SEARCH_P3_HEADROOM_GATE",
            "SEARCH_P3_TECHNIQUES",
        )
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps({k: getattr(config, k) for k in "
            + repr(keys) + "}))\n"
        )
        env = dict(os.environ)
        for key in keys:
            env.pop(key, None)
        default = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertIs(default["SEARCH_PRIORITY_CLASSES"], False)
        self.assertEqual(default["SEARCH_P1_STALE_LIMIT"], 15)
        self.assertEqual(default["SEARCH_P3_HEADROOM_GATE"], 1.15)
        p3 = default["SEARCH_P3_TECHNIQUES"].split(",")
        self.assertEqual(len(p3), 9)
        self.assertEqual(
            p3,
            [
                "instruction_scheduling_optimization",
                "instruction_reordering",
                "loop_unrolling",
                "register_pressure_reduction",
                "bank_conflict_padding",
                "integer_arithmetic_optimization",
                "instruction_footprint_trim",
                "divergence_instruction_balance",
                "fence_light_sync",
            ],
        )
        env.update(
            {
                "SEARCH_PRIORITY_CLASSES": "true",
                "SEARCH_P1_STALE_LIMIT": "3",
                "SEARCH_P3_HEADROOM_GATE": "1.25",
                "SEARCH_P3_TECHNIQUES": "alpha, beta",
            }
        )
        overridden = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertIs(overridden["SEARCH_PRIORITY_CLASSES"], True)
        self.assertEqual(overridden["SEARCH_P1_STALE_LIMIT"], 3)
        self.assertEqual(overridden["SEARCH_P3_HEADROOM_GATE"], 1.25)
        self.assertEqual(overridden["SEARCH_P3_TECHNIQUES"], "alpha, beta")


class PriorityMenuTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _diagnosis(self, bottleneck):
        from dataclasses import replace
        from tests.test_agent_loop import diagnosis

        return replace(diagnosis(), bottleneck=bottleneck)

    def _measurement(self, summary):
        from dataclasses import replace
        from tests.test_agent_loop import measurement

        return replace(measurement(), ncu_summary=summary)

    async def _prompt(
        self,
        bottleneck,
        *,
        summary="Compute (SM) throughput: 50.0 %\n"
        "Memory throughput (SOL): 40.0 %",
        p1_stale_steps=0,
        enabled=True,
        selected=None,
    ):
        from unittest.mock import patch
        from src.agents import selection
        from tests.test_agent_loop import DummyLogger

        class FakeChat:
            def __init__(self, choice):
                self.choice = choice
                self.prompts = []

            async def complete(
                self, prompt, *, step=None, purpose="", attempt=None,
                format_issue="",
            ):
                self.prompts.append(prompt)
                return (
                    "REASON: ok\nSELECTED_OPTIMIZATION: "
                    + (self.choice or "")
                )

        raw_techniques, raw_combinations = selection.menu_entries(
            self.kb, bottleneck, "sm_86"
        )
        if selected is None:
            selected = (
                raw_techniques[0].name
                if raw_techniques
                else (raw_combinations[0].name if raw_combinations else "")
            )
        chat = FakeChat(selected)
        captured = {}
        original = selection.build_technique_prompt

        def spy(*args, **kwargs):
            captured["techniques"] = [
                item.name for item in kwargs.get("techniques", [])
            ]
            captured["combinations"] = [
                item.name for item in kwargs.get("combinations", [])
            ]
            return original(*args, **kwargs)

        with patch(
            "src.agents.selection.config.SEARCH_PRIORITY_CLASSES", enabled
        ), patch(
            "src.agents.selection.build_technique_prompt", side_effect=spy
        ):
            await selection.choose_technique(
                kb=self.kb,
                chat=chat,
                diagnosis=self._diagnosis(bottleneck),
                measurement=self._measurement(summary),
                code="base",
                driver_code="void launch_gpu_implementation(float*, int);\n",
                gpu_info="gpu",
                folder=self.folder,
                step=1,
                logger=DummyLogger(),
                gpu_sm="sm_86",
                p1_stale_steps=p1_stale_steps,
            )
        return chat.prompts[0], captured

    async def test_p1_diagnosis_menu_is_p1_only(self):
        prompt, menu = await self._prompt(
            "high_level_inefficiency", p1_stale_steps=0
        )
        names = set(menu["techniques"]) | set(menu["combinations"])
        self.assertIn("redundant_computation_elimination", names)
        self.assertIn("dead_work_elimination", names)
        self.assertNotIn("algorithmic_changes", names)
        self.assertNotIn("fused_operations", names)
        self.assertNotIn(" - algorithmic_changes:", prompt)

    async def test_disabled_menu_matches_current(self):
        _prompt, menu = await self._prompt(
            "high_level_inefficiency",
            p1_stale_steps=15,
            enabled=False,
        )
        from src.agents import selection

        raw_t, raw_c = selection.menu_entries(
            self.kb, "high_level_inefficiency", "sm_86"
        )
        self.assertEqual(menu["techniques"], [t.name for t in raw_t])
        self.assertEqual(menu["combinations"], [c.name for c in raw_c])
        _p3_prompt, p3_menu = await self._prompt(
            "memory_bank_conflicts", enabled=False
        )
        self.assertIn("bank_conflict_padding", p3_menu["techniques"])

    async def test_p2_enters_menu_at_step_16_after_p1_stale(self):
        _before_prompt, before = await self._prompt(
            "high_level_inefficiency", p1_stale_steps=14
        )
        before_names = set(before["techniques"]) | set(
            before["combinations"]
        )
        self.assertNotIn("algorithmic_changes", before_names)
        self.assertNotIn("fused_operations", before_names)
        _at_prompt, at = await self._prompt(
            "high_level_inefficiency", p1_stale_steps=15
        )
        at_names = set(at["techniques"]) | set(at["combinations"])
        self.assertIn("algorithmic_changes", at_names)
        self.assertIn("fused_operations", at_names)

    async def test_p3_gate_headroom_and_none_conservative(self):
        _high, high = await self._prompt("memory_bank_conflicts")
        self.assertNotIn("bank_conflict_padding", high["techniques"])
        _low, low = await self._prompt(
            "memory_bank_conflicts",
            summary="Compute (SM) throughput: 90.0 %",
        )
        self.assertIn("bank_conflict_padding", low["techniques"])
        _no_metric, no_metric = await self._prompt(
            "memory_bank_conflicts", summary="NCU"
        )
        self.assertNotIn("bank_conflict_padding", no_metric["techniques"])

    async def test_p3_gate_p1_stale_and_p3_diagnosis(self):
        _stale, stale = await self._prompt(
            "memory_bank_conflicts", p1_stale_steps=15
        )
        self.assertIn("bank_conflict_padding", stale["techniques"])
        _p3diag, p3diag = await self._prompt("instruction_mix_suboptimal")
        names = set(p3diag["techniques"]) | set(p3diag["combinations"])
        self.assertIn("instruction_scheduling_optimization", names)
        self.assertIn("loop_unrolling", names)

    def test_p3_boundary_and_empty_fallback(self):
        from types import SimpleNamespace
        from src.agents import selector

        techniques = [
            SimpleNamespace(name="p2"),
            SimpleNamespace(name="p3"),
        ]
        priority_of = lambda name: "P3" if name == "p3" else "P2"
        names = lambda pair: [
            item.name for item in pair[0]
        ] + [item.name for item in pair[1]]
        allowed = selector.filter_priority_menu(
            techniques,
            [],
            priority_of=priority_of,
            diagnosis_class="P2",
            p1_stale_steps=0,
            p1_stale_limit=15,
            headroom=1.15,
            p3_headroom_gate=1.15,
        )
        self.assertIn("p3", names(allowed))
        blocked = selector.filter_priority_menu(
            techniques,
            [],
            priority_of=priority_of,
            diagnosis_class="P2",
            p1_stale_steps=0,
            p1_stale_limit=15,
            headroom=1.1501,
            p3_headroom_gate=1.15,
        )
        self.assertNotIn("p3", names(blocked))
        no_headroom = selector.filter_priority_menu(
            techniques,
            [],
            priority_of=priority_of,
            diagnosis_class="P2",
            p1_stale_steps=0,
            p1_stale_limit=15,
            headroom=None,
            p3_headroom_gate=1.15,
        )
        self.assertNotIn("p3", names(no_headroom))
        only_p3 = [SimpleNamespace(name="p3")]
        fallback = selector.filter_priority_menu(
            only_p3,
            [],
            priority_of=priority_of,
            diagnosis_class="P2",
            p1_stale_steps=0,
            p1_stale_limit=15,
            headroom=2.0,
            p3_headroom_gate=1.15,
        )
        self.assertEqual([item.name for item in fallback[0]], ["p3"])


class PriorityCounterTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        (self.folder / "driver.cpp").write_text(
            "void launch_gpu_implementation(float*, int);\n"
        )
        (self.folder / "init.cu").write_text("__global__ void k(){}\n")
        (self.folder / "ncu_driver.cpp").write_text(
            "// ncu driver\nvoid launch_gpu_implementation(float*, int);\n"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _light_agent(self):
        from src.agents.agent import KernelAgent

        agent = object.__new__(KernelAgent)
        agent.knowledge = self.kb
        agent.p1_stale_steps = 0
        return agent

    def _diag(self, bottleneck):
        from dataclasses import replace
        from tests.test_agent_loop import diagnosis

        return replace(diagnosis(), bottleneck=bottleneck)

    def test_counter_increment_and_reset_rules(self):
        agent = self._light_agent()
        p1 = self._diag("compute_throughput_saturated")
        p2 = self._diag("memory_bank_conflicts")
        agent._note_p1_stale_step(p1, committed=False)
        agent._note_p1_stale_step(p1, committed=False)
        self.assertEqual(agent.p1_stale_steps, 2)
        agent._note_p1_stale_step(p2, committed=False)
        self.assertEqual(agent.p1_stale_steps, 2)
        agent._note_p1_stale_step(p1, committed=True)
        self.assertEqual(agent.p1_stale_steps, 0)
        agent.p1_stale_steps = 5
        agent._note_p1_stale_step(p2, committed=True)
        self.assertEqual(agent.p1_stale_steps, 0)

    async def test_agent_choose_under_passes_p1_stale_steps(self):
        from unittest.mock import AsyncMock, patch
        from src.agents.agent import KernelAgent, _LoopContext
        from src.agents.selection import TechniqueChoice
        from tests.test_agent_loop import (
            DummyLogger,
            diagnosis,
            measurement,
        )

        agent = KernelAgent(
            agent_name="test",
            base_folder=self.folder,
            logger=DummyLogger(),
            model="m",
            gpu_model="__none__",
            gpu_sm="sm_86",
            test_code_path=self.folder / "driver.cpp",
            init_code_path=self.folder / "init.cu",
            knowledge=self.kb,
            chat=AsyncMock(),
            profiler=AsyncMock(),
            evaluator=AsyncMock(),
        )
        agent.p1_stale_steps = 7
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        ctx = _LoopContext(
            current_code="base",
            current_e2e=1.0,
            measurement_cache={},
            reference_line="",
        )
        with patch("src.agents.selection.choose_technique", new=choose):
            await agent._choose_under(
                ctx, diagnosis(), measurement(), False
            )
        self.assertEqual(
            choose.await_args.kwargs["p1_stale_steps"], 7
        )

    def test_old_state_missing_field_defaults_zero_and_roundtrip(self):
        from src.agents.resume import RunState, load_state, save_state

        old_payload = {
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
            "ncu_failures": 0,
            "ncu_deterministic_failures": 0,
            "attempts": {},
            "stale_bottlenecks": [],
        }
        (self.folder / "state.json").write_text(
            json.dumps(old_payload), encoding="utf-8"
        )
        loaded = load_state(self.folder)
        self.assertEqual(loaded.p1_stale_steps, 0)
        state = RunState(**{
            **old_payload,
            "ncu_failures": 0,
            "ncu_deterministic_failures": 0,
            "p1_stale_steps": 7,
        })
        save_state(self.folder, state)
        self.assertEqual(load_state(self.folder).p1_stale_steps, 7)

    async def test_run_increments_p1_no_commit_and_commit_resets(self):
        from unittest.mock import AsyncMock, patch
        from src.agents.agent import KernelAgent
        from src.agents.resume import load_state
        from src.agents.selection import TechniqueChoice
        from tests.test_agent_loop import (
            DummyLogger,
            diagnosis,
            measurement,
            validation,
        )

        def make_agent():
            agent = KernelAgent(
                agent_name="test",
                base_folder=self.folder,
                logger=DummyLogger(),
                model="m",
                gpu_model="__none__",
                gpu_sm="sm_86",
                test_code_path=self.folder / "driver.cpp",
                init_code_path=self.folder / "init.cu",
                knowledge=self.kb,
                chat=AsyncMock(),
                profiler=AsyncMock(),
                evaluator=AsyncMock(),
            )
            agent.evaluator.verification_is_vacuous = AsyncMock(
                return_value=False
            )
            agent.evaluator.recomputes_on_repeat = AsyncMock(
                return_value=True
            )
            return agent

        async def init(agent):
            with patch(
                "src.agents.selection.repair_until_valid",
                new=AsyncMock(
                    return_value=validation(
                        "__global__ void k(){}\n", 1.0
                    )
                ),
            ):
                await agent.initialize()

        def patches(e2e):
            code = "__global__ void v1(){}\n"
            return (
                patch(
                    "src.agents.selection.measure_and_route",
                    new=AsyncMock(return_value=measurement()),
                ),
                patch(
                    "src.agents.selection.diagnose",
                    new=AsyncMock(return_value=diagnosis()),
                ),
                patch(
                    "src.agents.selection.choose_technique",
                    new=AsyncMock(
                        return_value=TechniqueChoice(
                            "algorithmic_changes", "single", "", "g"
                        )
                    ),
                ),
                patch(
                    "src.agents.selection.generate",
                    new=AsyncMock(return_value=code),
                ),
                patch(
                    "src.agents.selection.repair_until_valid",
                    new=AsyncMock(
                        return_value=validation(code, e2e)
                    ),
                ),
            )

        agent = make_agent()
        agent.num_iterations = 1
        await init(agent)
        ps = patches(0.99)
        with ps[0], ps[1], ps[2], ps[3], ps[4]:
            await agent.run()
        self.assertEqual(agent.p1_stale_steps, 1)
        self.assertEqual(load_state(self.folder).p1_stale_steps, 1)

        agent.p1_stale_steps = 5
        agent.num_iterations = 2
        ps = patches(0.8)
        with ps[0], ps[1], ps[2], ps[3], ps[4]:
            await agent.run()
        self.assertEqual(agent.p1_stale_steps, 0)
        self.assertEqual(load_state(self.folder).p1_stale_steps, 0)


if __name__ == "__main__":
    unittest.main()
