"""
Hardware capability detection.

OCR runs strictly on CPU (PaddlePaddle CPU build) across all operating
systems. No GPU / CUDA / Apple Metal dependencies are required.
"""

import logging
import platform
from dataclasses import dataclass
from enum import Enum

log = logging.getLogger(__name__)


class ComputeDevice(Enum):
    CPU = "cpu"


@dataclass(frozen=True)
class HardwareInfo:
    """Snapshot of compute hardware configuration."""

    device: ComputeDevice
    device_name: str          # Always "CPU"
    cpu_arch: str             # e.g. "arm64", "x86_64"

    @property
    def display_string(self) -> str:
        """Short string suitable for a status bar."""
        return f"CPU ({self.cpu_arch})"


def detect_hardware() -> HardwareInfo:
    """Return a `HardwareInfo` snapshot configured strictly for CPU execution."""
    cpu_arch = platform.machine() or "unknown"
    log.info("Compute device: CPU (%s)", cpu_arch)
    return HardwareInfo(
        device=ComputeDevice.CPU,
        device_name="CPU",
        cpu_arch=cpu_arch,
    )
