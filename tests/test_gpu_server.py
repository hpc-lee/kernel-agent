import unittest

from src.servers.gpu import GpuCommandResult


class GpuCommandResultTests(unittest.TestCase):
    def test_device_is_serialized(self):
        payload = GpuCommandResult(success=True, device="2").model_dump()
        self.assertEqual(payload["device"], "2")

    def test_device_defaults_to_none(self):
        self.assertIsNone(GpuCommandResult(success=False).device)


if __name__ == "__main__":
    unittest.main()
