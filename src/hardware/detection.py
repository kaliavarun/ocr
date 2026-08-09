"""
Hardware capability configuration.

Configured strictly for CPU-only operation across all operating systems.
Bypasses GPU accelerators (CUDA / Apple Metal MPS) to ensure maximum
portability, lower memory requirements, and predictable execution.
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
    gpu_name: str | None      # Always None
    cpu_arch: str             # e.g. "arm64", "x86_64"
    torch_available: bool

    @property
    def display_string(self) -> str:
        """Short string suitable for a status bar."""
        return f"CPU ({self.cpu_arch})"


def detect_hardware() -> HardwareInfo:
    """Return a `HardwareInfo` snapshot configured strictly for CPU execution."""
    cpu_arch = platform.machine() or "unknown"
    torch_available = False

    try:
        import torch  # noqa: F401
        torch_available = True
    except ImportError:
        log.info("PyTorch not installed — AI features unavailable")

    log.info("Compute device: CPU (%s)", cpu_arch)
    return HardwareInfo(
        device=ComputeDevice.CPU,
        device_name="CPU",
        gpu_name=None,
        cpu_arch=cpu_arch,
        torch_available=torch_available,
    )


def get_torch_device_string(hw: HardwareInfo | None = None) -> str:
    """Return PyTorch device string. Always returns 'cpu'."""
    return "cpu"
