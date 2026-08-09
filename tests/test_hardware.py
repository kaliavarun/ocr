"""Unit tests for CPU-only hardware capability configuration."""

from src.hardware.detection import (
    ComputeDevice,
    detect_hardware,
    get_torch_device_string,
)


def test_detect_hardware_returns_cpu():
    hw = detect_hardware()
    assert hw.device == ComputeDevice.CPU
    assert hw.device_name == "CPU"
    assert hw.gpu_name is None
    assert isinstance(hw.cpu_arch, str)
    assert "CPU" in hw.display_string


def test_get_torch_device_string_returns_cpu():
    device_str = get_torch_device_string()
    assert device_str == "cpu"
