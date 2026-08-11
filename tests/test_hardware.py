"""Unit tests for CPU-only hardware capability detection."""

from src.hardware.detection import (
    ComputeDevice,
    detect_hardware,
)


def test_detect_hardware_returns_cpu():
    hw = detect_hardware()
    assert hw.device == ComputeDevice.CPU
    assert hw.device_name == "CPU"
    assert isinstance(hw.cpu_arch, str)
    assert "CPU" in hw.display_string
