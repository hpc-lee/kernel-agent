import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import selection
from src.agents.knowledge import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]

MATMUL_DRIVER = (
    "#include <torch/torch.h>\n"
    "int main() {\n"
    "  auto a = torch::randn({16, 16});\n"
    "  auto b = torch::randn({16, 16});\n"
    "  auto ref = torch::matmul(a, b);\n"
    "  return 0;\n"
    "}\n"
)
BMM_DRIVER = "auto ref = torch::bmm(a, b);\n"
EINSUM_DRIVER = 'auto ref = torch::einsum("ij,jk->ik", a, b);\n'
CONV_DRIVER = "auto ref = torch::conv2d(x, w);\n"
OTHER_DRIVER = "auto ref = torch::relu(x);\n"


class GemmUpliftConfigTests(unittest.TestCase):
    def test_default_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps(config.SEARCH_GEMM_UPLIFT))\n"
        )
        for override, expected in ((None, False), ("true", True), ("0", False)):
            env = dict(os.environ)
            env.pop("SEARCH_GEMM_UPLIFT", None)
            if override is not None:
                env["SEARCH_GEMM_UPLIFT"] = override
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIs(json.loads(result.stdout.strip()), expected)


class GemmUpliftTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_operator_type_scan(self):
        self.assertEqual(
            selection.operator_type_hint(MATMUL_DRIVER), "gemm"
        )
        self.assertEqual(selection.operator_type_hint(BMM_DRIVER), "gemm")
        self.assertEqual(selection.operator_type_hint(EINSUM_DRIVER), "gemm")
        self.assertEqual(selection.operator_type_hint(CONV_DRIVER), "conv")
        self.assertEqual(selection.operator_type_hint(OTHER_DRIVER), "")

    async def _menu(
        self,
        driver_code,
        *,
        bottleneck="memory_bank_conflicts",
        enabled=True,
        gpu_sm="sm_86",
    ):
        from dataclasses import replace
        from unittest.mock import AsyncMock
        from tests.test_agent_loop import (
            DummyLogger,
            diagnosis,
            measurement,
        )

        class FakeChat:
            async def complete(self, prompt, **kwargs):
                return "REASON: ok\nSELECTED_OPTIMIZATION: access_pattern_swizzling"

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

        folder = self.folder
        with patch(
            "src.agents.selection.config.SEARCH_GEMM_UPLIFT", enabled
        ), patch.object(
            selection, "build_technique_prompt", side_effect=spy
        ):
            await selection.choose_technique(
                kb=self.kb,
                chat=FakeChat(),
                diagnosis=replace(diagnosis(), bottleneck=bottleneck),
                measurement=measurement(),
                code="base",
                driver_code=driver_code,
                gpu_info="gpu",
                folder=folder,
                step=1,
                logger=DummyLogger(),
                gpu_sm=gpu_sm,
            )
        return captured

    async def test_matmul_other_diagnosis_injects_tc_recipes(self):
        menu = await self._menu(MATMUL_DRIVER)
        combos = menu["combinations"]
        self.assertIn("sm90_gemm_tma_warpspecialized", combos)
        self.assertIn("sm90_gemm_cpasync_warpspecialized", combos)
        self.assertIn("sm90_gemm_tma_no_ws", combos)
        self.assertIn("wgmma_async", menu["techniques"])
        self.assertEqual(len(combos), len(set(combos)))
        self.assertEqual(
            len(menu["techniques"]), len(set(menu["techniques"]))
        )

    async def test_compute_saturated_diagnosis_does_not_inject(self):
        raw_t, raw_c = selection.menu_entries(
            self.kb, "compute_throughput_saturated", "sm_90a"
        )
        menu = await self._menu(
            MATMUL_DRIVER,
            bottleneck="compute_throughput_saturated",
            gpu_sm="sm_90a",
        )
        self.assertEqual(menu["techniques"], [t.name for t in raw_t])
        self.assertEqual(menu["combinations"], [c.name for c in raw_c])
        self.assertEqual(
            len(menu["combinations"]), len(set(menu["combinations"]))
        )

    async def test_conv_and_non_gemm_do_not_inject(self):
        for driver in (CONV_DRIVER, OTHER_DRIVER):
            with self.subTest(driver=driver[:20]):
                raw_t, raw_c = selection.menu_entries(
                    self.kb, "memory_bank_conflicts", "sm_86"
                )
                menu = await self._menu(driver)
                self.assertEqual(
                    menu["techniques"], [t.name for t in raw_t]
                )
                self.assertEqual(
                    menu["combinations"], [c.name for c in raw_c]
                )

    async def test_disabled_does_not_inject(self):
        raw_t, raw_c = selection.menu_entries(
            self.kb, "memory_bank_conflicts", "sm_86"
        )
        menu = await self._menu(MATMUL_DRIVER, enabled=False)
        self.assertEqual(menu["techniques"], [t.name for t in raw_t])
        self.assertEqual(menu["combinations"], [c.name for c in raw_c])

    def test_uplift_deduplicates_existing_entries(self):
        techniques, combinations = selection.menu_entries(
            self.kb, "memory_bank_conflicts", "sm_90a"
        )
        existing = self.kb.combination_doc("sm90_gemm_tma_warpspecialized")
        techniques, combinations = selection.gemm_uplift_entries(
            self.kb,
            techniques,
            list(combinations) + [existing],
            operator_type="gemm",
            diagnosis_bottleneck="memory_bank_conflicts",
        )
        names = [c.name for c in combinations]
        self.assertEqual(
            names.count("sm90_gemm_tma_warpspecialized"), 1
        )


if __name__ == "__main__":
    unittest.main()
