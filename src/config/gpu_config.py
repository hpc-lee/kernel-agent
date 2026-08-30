from enum import Enum
import subprocess


# StrEnum class is not included in python <3.11, so we define it here
class StrEnum(str, Enum):
    pass


_current_gpu = None

_SM_MAP = {
    # Please modify test_gpu_config.py if you modify this map
    "a100": "sm_80",
    "a40": "sm_86",
    "a6000": "sm_86",
    "l40": "sm_89",
    "l40s": "sm_89",
    "l40g": "sm_89",
    "rtx4090": "sm_89",
    "rtx5000": "sm_89",
    "rtx6000": "sm_89",
    "h100": "sm_90",
    "h200": "sm_90",
    "b200": "sm_100",
}


class GPUType(StrEnum):
    A100 = "a100"
    A40 = "a40"
    A6000 = "a6000"
    L40 = "l40"
    L40S = "l40s"
    L40G = "l40g"
    RTX4090 = "rtx4090"
    H100 = "h100"
    H200 = "h200"
    B200 = "b200"
    RTX5000 = "rtx5000"
    RTX6000 = "rtx6000"

    @property
    def sm(self):
        assert self.value in _SM_MAP, f"Unknown GPU type: {self.value}"
        return _SM_MAP[self.value]

    @staticmethod
    def current():
        """
        Detect the current GPU type at runtime.

        Detection order:
        1. Query the actual compute capability of GPU 0 via CUDA (torch),
           then resolve the matching GPUType by SM version.
        2. Fall back to parsing the GPU name from nvidia-smi.
        The result is cached to avoid repeated queries.
        """
        global _current_gpu
        if _current_gpu is None:
            _current_gpu = _detect_current_gpu()
        return _current_gpu


def _detect_current_gpu() -> GPUType:
    # 1) Actual compute capability of GPU 0 via CUDA.
    capability = _get_compute_capability()
    if capability is not None:
        major, minor = capability
        sm_version = f"sm_{major}{minor}"
        # Resolve the GPUType whose SM version matches the measured capability.
        for gpu_type in GPUType:
            if _SM_MAP[gpu_type.value] == sm_version:
                return gpu_type

    # 2) Fallback: parse the GPU name reported by nvidia-smi.
    name = (
        subprocess.check_output(
            "nvidia-smi --query-gpu=gpu_name --format=csv,noheader", shell=True
        )
        .decode("utf-8")
        .strip()
        .split("\n")[0]
    )
    return _parse_gpu_name(name)


def _get_compute_capability():
    """Return (major, minor) compute capability of GPU 0, or None on failure."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_capability(0)
    except Exception:
        pass
    return None


def _parse_gpu_name(nvidia_smi_name: str) -> GPUType:
    """
    Parse the GPU type from the nvidia-smi output.
    """
    nvidia_smi_name = nvidia_smi_name.replace(" ", "").lower()

    # Sort the gpu types in descending order of lengths to match the longest possible name.
    # This covers the case where the gpu name is a substring of a different gpu name like l40 and l40s.
    avail_types = sorted(
        [gpu.value for gpu in GPUType], key=lambda x: len(x), reverse=True
    )
    for gpu in avail_types:
        if gpu.lower() in nvidia_smi_name:
            return GPUType(gpu)
    raise ValueError(f"Unknown GPU type: {nvidia_smi_name}")
