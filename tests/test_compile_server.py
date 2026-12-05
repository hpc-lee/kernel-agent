import unittest

from src.servers.compile import extract_arch_version


class ExtractArchVersionTests(unittest.TestCase):
    def test_plain_arch(self):
        self.assertEqual(extract_arch_version("sm_86"), "86")
        self.assertEqual(extract_arch_version("sm_120"), "120")

    def test_arch_with_a_suffix(self):
        self.assertEqual(extract_arch_version("sm_90a"), "90a")
        self.assertEqual(extract_arch_version("sm_100a"), "100a")
        self.assertEqual(extract_arch_version("sm_103a"), "103a")
        self.assertEqual(extract_arch_version("sm_120a"), "120a")

    def test_invalid(self):
        for sm in ("90", "sm_40", "sm_90x", "sm_", "sm_90aa"):
            with self.subTest(sm=sm):
                with self.assertRaises(ValueError):
                    extract_arch_version(sm)


if __name__ == "__main__":
    unittest.main()
