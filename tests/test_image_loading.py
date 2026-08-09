"""Unit tests for image loading, validation, and format conversions."""


import pytest
from PIL import Image as PILImage

from src.image.loader import (
    is_supported_format,
    load_from_path,
    numpy_to_pil,
    pil_to_numpy,
)


def test_supported_format_extensions():
    assert is_supported_format("sample.png")
    assert is_supported_format("sample.JPG")
    assert is_supported_format("sample.webp")
    assert is_supported_format("sample.tiff")
    assert is_supported_format("sample.bmp")
    assert is_supported_format("sample.gif")
    assert not is_supported_format("sample.pdf")
    assert not is_supported_format("sample.txt")


def test_load_from_path_valid(tmp_path):
    img_path = tmp_path / "test.png"
    img = PILImage.new("RGB", (100, 100), color="red")
    img.save(img_path)

    loaded = load_from_path(img_path)
    assert isinstance(loaded, PILImage.Image)
    assert loaded.size == (100, 100)


def test_load_from_path_nonexistent():
    with pytest.raises(FileNotFoundError):
        load_from_path("non_existent_file_xyz.png")


def test_load_from_path_unsupported_format(tmp_path):
    dummy_file = tmp_path / "test.xyz"
    dummy_file.write_text("hello")
    with pytest.raises(ValueError):
        load_from_path(dummy_file)


def test_pil_numpy_conversion():
    img = PILImage.new("RGB", (50, 50), color="blue")
    arr = pil_to_numpy(img)
    assert arr.shape == (50, 50, 3)

    restored = numpy_to_pil(arr)
    assert isinstance(restored, PILImage.Image)
    assert restored.size == (50, 50)
