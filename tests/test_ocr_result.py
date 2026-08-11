"""Unit tests for OCR result data structures and reading order reconstruction.

Tests both the legacy reading-order join and the new layout-preserving
renderer.
"""

import pytest

from src.ocr.layout_renderer import LayoutConfig, TableCell, TableResult
from src.ocr.result import LayoutMode, OCRResult, TextBlock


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
    b2_left = TextBlock(
        "Paragraph 2", 0.85, [[10.0, 80.0], [120.0, 80.0], [120.0, 100.0], [10.0, 100.0]]
    )

    res = OCRResult.from_blocks([b2_left, b1_right, b1_left])

    assert len(res.blocks) == 3
    assert res.blocks[0].text == "Hello"
    assert res.blocks[1].text == "World"
    assert res.blocks[2].text == "Paragraph 2"
    assert "Hello World" in res.text
    assert "\n\nParagraph 2" in res.text
    assert res.average_confidence == pytest.approx(0.9, abs=0.01)


def test_ocr_result_has_image_dimensions():
    """from_blocks should store image dimensions."""
    b = TextBlock("Hi", 0.9, [[0.0, 0.0], [10.0, 0.0], [10.0, 20.0], [0.0, 20.0]])
    res = OCRResult.from_blocks([b], image_width=800, image_height=600)
    assert res.image_width == 800
    assert res.image_height == 600


def test_ocr_result_default_layout_mode_reading_order():
    res = OCRResult.from_blocks([])
    assert res.layout_mode == LayoutMode.READING_ORDER


def test_ocr_result_layout_preserve_mode():
    """from_blocks_preserve_layout should set layout_mode correctly."""
    word_w = TextBlock(
        "Hello", 0.95,
        [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
    )
    word_x = TextBlock(
        "World", 0.9,
        [[100.0, 0.0], [150.0, 0.0], [150.0, 20.0], [100.0, 20.0]],
    )

    res = OCRResult.from_blocks_preserve_layout(
        [word_w, word_x],
        image_width=200,
        image_height=100,
    )

    assert res.layout_mode == LayoutMode.LAYOUT_PRESERVE
    assert res.image_width == 200
    assert res.image_height == 100
    assert "Hello" in res.text
    assert "World" in res.text
    assert res.tables == []
    assert len(res.blocks) == 2


def test_layout_preserve_preserves_indentation():
    """Indented text should have leading spaces in the output."""
    indented = TextBlock(
        "Indented", 0.95,
        [[200.0, 0.0], [300.0, 0.0], [300.0, 20.0], [200.0, 20.0]],
    )

    res = OCRResult.from_blocks_preserve_layout(
        [indented],
        image_width=400,
        image_height=100,
    )

    lines = res.text.split("\n")
    assert lines[0].startswith("  ")  # some leading spaces


def test_layout_preserve_with_empty_blocks():
    """Empty blocks should return empty text in layout mode."""
    res = OCRResult.from_blocks_preserve_layout(
        [], image_width=100, image_height=100,
    )
    assert res.text == ""
    assert res.layout_mode == LayoutMode.LAYOUT_PRESERVE


def test_layout_preserve_with_table():
    """Tables should produce ASCII-bordered output."""
    cells = [
        TableCell(left=0, top=0, right=50, bottom=25),
        TableCell(left=100, top=0, right=130, bottom=25),
        TableCell(left=0, top=25, right=50, bottom=55),
        TableCell(left=100, top=25, right=130, bottom=55),
    ]
    table = TableResult(cells=cells, score=0.9)

    blocks = [
        TextBlock("Name", 0.95, [[0, 0], [40, 0], [40, 20], [0, 20]]),
        TextBlock("Age", 0.9, [[100, 0], [130, 0], [130, 20], [100, 20]]),
        TextBlock("Bob", 0.85, [[0, 25], [40, 25], [40, 45], [0, 45]]),
        TextBlock("42", 0.8, [[100, 25], [130, 25], [130, 45], [100, 45]]),
    ]

    cfg = LayoutConfig(char_width=10.0, char_height=20.0)

    res = OCRResult.from_blocks_preserve_layout(
        blocks,
        image_width=200,
        image_height=100,
        tables=[table],
        config=cfg,
    )

    assert "+" in res.text
    assert "Name" in res.text
    assert "Age" in res.text


def test_merge_word_blocks():
    """_merge_word_blocks should combine words on the same line."""
    from src.gui.ocr_panel import _merge_word_blocks

    blocks = [
        TextBlock("Hello", 0.9, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]]),
        TextBlock("World", 0.9, [[60.0, 0.0], [110.0, 0.0], [110.0, 20.0], [60.0, 20.0]]),
    ]

    merged = _merge_word_blocks(blocks)
    assert len(merged) == 1
    assert "Hello" in merged[0].text
    assert "World" in merged[0].text
