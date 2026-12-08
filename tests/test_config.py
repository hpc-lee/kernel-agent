import unittest

from src.config import config


class EarlyStopConfigTests(unittest.TestCase):
    def test_early_stop_defaults(self):
        self.assertEqual(config.EARLY_STOP_MIN_STEPS, 25)
        self.assertEqual(config.EARLY_STOP_SETTLED_MIN_STEPS, 3)
        self.assertEqual(config.EARLY_STOP_DROUGHT, 10)


if __name__ == "__main__":
    unittest.main()
