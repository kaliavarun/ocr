"""Unit tests for image preprocessing modes."""

from PIL import Image as PILImage

from src.image.preprocessing import PreprocessMode, preprocess


def test_preprocess_original():
    img = PILImage.new("RGB", (100, 100), color="white")
    processed = preprocess(img, PreprocessMode.ORIGINAL)
    assert processed.size == (100, 100)


def test_preprocess_auto():
    img = PILImage.new("RGB", (100, 100), color="gray")
    processed = preprocess(img, PreprocessMode.AUTO)
    assert isinstance(processed, PILImage.Image)
    assert processed.size == (100, 100)


def test_preprocess_document():
    img = PILImage.new("RGB", (100, 100), color="white")
    processed = preprocess(img, PreprocessMode.DOCUMENT)
    assert isinstance(processed, PILImage.Image)
    assert processed.mode == "RGB"


def test_preprocess_low_light():
    img = PILImage.new("RGB", (100, 100), color="black")
    processed = preprocess(img, PreprocessMode.LOW_LIGHT)
    assert isinstance(processed, PILImage.Image)
