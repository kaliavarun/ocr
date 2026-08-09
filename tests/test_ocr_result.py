"""Unit tests for OCR result data structures and reading order reconstruction."""

from src.ocr.result import OCRResult, TextBlock


def test_text_block_properties():
    bbox = [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]]
    block = TextBlock(text="Hello", confidence=0.95, bbox=bbox)

    assert block.left == 10.0
    assert block.top == 20.0
    assert block.right == 50.0
    assert block.bottom == 40.0
    assert block.height == 20.0
    assert block.center_y == 30.0


def test_ocr_result_empty():
    res = OCRResult.from_blocks([])
    assert res.text == ""
    assert res.average_confidence == 0.0
    assert len(res.blocks) == 0


def test_ocr_result_reading_order_sort():
    # Two lines of text: line 1 at y=10, line 2 at y=50
    # Create them out of order
    b1_right = TextBlock("World", 0.9, [[100.0, 10.0], [150.0, 10.0], [150.0, 30.0], [100.0, 30.0]])
    b1_left = TextBlock("Hello", 0.95, [[10.0, 10.0], [60.0, 10.0], [60.0, 30.0], [10.0, 30.0]])
    b2_left = TextBlock("Paragraph 2", 0.85, [[10.0, 80.0], [120.0, 80.0], [120.0, 100.0], [10.0, 100.0]])

    res = OCRResult.from_blocks([b2_left, b1_right, b1_left])

    assert len(res.blocks) == 3
    assert res.blocks[0].text == "Hello"
    assert res.blocks[1].text == "World"
    assert res.blocks[2].text == "Paragraph 2"
    assert "Hello World" in res.text
    assert "\n\nParagraph 2" in res.text
    assert res.average_confidence == pytest.approx(0.9, abs=0.01)


import pytest
