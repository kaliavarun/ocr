"""Unit tests for the layout-preserving text renderer.

Tests verify that:
  - Indentation is preserved via grid-based character placement
  - Multi-column layouts render text at original horizontal positions
  - Tables are rendered as ASCII grid tables with ``+---+`` borders
  - The fallback path (reading-order join) works on edge cases
"""

import numpy as np

from src.ocr.layout_renderer import (
    LayoutConfig,
    LayoutRenderer,
    TableCell,
    TableResult,
)
from src.ocr.result import TextBlock

# ── Helpers ─────────────────────────────────────────────────────────

def make_block(
    text: str,
    left: float,
    top: float,
    width: float = 50.0,
    height: float = 20.0,
    confidence: float = 0.95,
) -> TextBlock:
    """Create a TextBlock with a simple axis-aligned bbox."""
    right = left + width
    bottom = top + height
    return TextBlock(
        text=text,
        confidence=confidence,
        bbox=[
            [left, top],
            [right, top],
            [right, bottom],
            [left, bottom],
        ],
    )


# ── Basic layout tests ─────────────────────────────────────────────

def test_indented_text_preserved():
    """Text at different x-positions should produce different indentation."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
    ))

    blocks = [
        make_block("Hello", left=0, top=0),
        make_block("Indented", left=60, top=0),
    ]

    result = renderer.render(blocks, image_width=800, image_height=100)

    lines = result.split("\n")
    # First line should have "Hello" near col 0 and "Indented" further right
    assert "Hello" in lines[0]
    assert "Indented" in lines[0]
    indented_idx = lines[0].index("Indented")
    hello_idx = lines[0].index("Hello")
    assert indented_idx > hello_idx


def test_multiline_text_preserved():
    """Multiple lines should appear on separate grid rows."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
    ))

    blocks = [
        make_block("Line 1", left=0, top=0),
        make_block("Line 2", left=0, top=20),
        make_block("Line 3", left=0, top=40),
    ]

    result = renderer.render(blocks, image_width=400, image_height=80)

    lines = result.split("\n")
    assert len(lines) >= 3
    assert "Line 1" in lines[0]
    assert "Line 2" in lines[1]
    assert "Line 3" in lines[2]


def test_empty_blocks_returns_empty():
    renderer = LayoutRenderer()
    result = renderer.render([], image_width=100, image_height=100)
    assert result == ""


def test_fallback_when_no_char_size():
    """When char size can't be estimated, fall back to reading-order join."""
    renderer = LayoutRenderer()

    blocks = [
        TextBlock(
            text="Hello World",
            confidence=0.9,
            bbox=[[0, 0], [0, 0], [0, 0], [0, 0]],  # zero-size bbox
        )
    ]

    result = renderer.render(blocks, image_width=100, image_height=100)
    assert "Hello World" in result


# ── Table rendering tests ──────────────────────────────────────────

def test_simple_table_ascii_borders():
    """A detected table should be rendered with +---+ borders."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
    ))

    blocks = [
        make_block("Name", left=0, top=0, width=40),
        make_block("Age", left=100, top=0, width=30),
        make_block("Bob", left=0, top=30, width=40),
        make_block("42", left=100, top=30, width=30),
    ]

    table = TableResult(
        cells=[
            TableCell(left=0, top=0, right=50, bottom=25),
            TableCell(left=100, top=0, right=130, bottom=25),
            TableCell(left=0, top=25, right=50, bottom=55),
            TableCell(left=100, top=25, right=130, bottom=55),
        ],
        score=0.9,
    )

    result = renderer.render(blocks, image_width=200, image_height=100, tables=[table])

    lines = result.split("\n")
    # Should contain border lines with + characters
    border_lines = [line for line in lines if line.startswith("+") and line.endswith("+")]
    assert len(border_lines) >= 1
    assert "Name" in result
    assert "Age" in result
    assert "Bob" in result
    assert "42" in result


def test_table_cell_content_extraction():
    """Table cell content should be extracted from the grid correctly."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
    ))

    blocks = [
        make_block("A1", left=10, top=10, width=20),
        make_block("B1", left=110, top=10, width=20),
        make_block("A2", left=10, top=50, width=20),
        make_block("B2", left=110, top=50, width=20),
    ]

    table = TableResult(
        cells=[
            TableCell(left=0, top=0, right=100, bottom=40),
            TableCell(left=100, top=0, right=200, bottom=40),
            TableCell(left=0, top=40, right=100, bottom=80),
            TableCell(left=100, top=40, right=200, bottom=80),
        ],
        score=0.9,
    )

    result = renderer.render(blocks, image_width=400, image_height=120, tables=[table])

    assert "A1" in result
    assert "B1" in result
    assert "A2" in result
    assert "B2" in result
    assert "+" in result


def test_table_with_low_score_skipped():
    """Tables below min_table_score should not be rendered with borders."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
        min_table_score=0.5,
    ))

    blocks = [make_block("Hello", left=0, top=0, width=50)]
    table = TableResult(
        cells=[TableCell(left=0, top=0, right=50, bottom=20)],
        score=0.3,
    )

    result = renderer.render(blocks, image_width=200, image_height=100, tables=[table])

    assert "+" not in result


def test_no_tables_still_renders_text():
    """Without tables, text should still be layout-preserved."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
    ))

    blocks = [
        make_block("Indented text", left=50, top=0, width=100),
    ]

    result = renderer.render(blocks, image_width=400, image_height=100)

    assert "Indented text" in result
    lines = result.split("\n")
    assert lines[0].startswith(" " * 4)  # 50px / 10px = 5 chars, but at least some indent


# ── Column layout test ─────────────────────────────────────────────

def test_multipcolumn_preserves_positions():
    """Text in different columns should maintain horizontal separation."""
    renderer = LayoutRenderer(LayoutConfig(
        char_width=10.0, char_height=20.0,
    ))

    blocks = [
        make_block("Left", left=0, top=0, width=40),
        make_block("Right", left=300, top=0, width=50),
    ]

    result = renderer.render(blocks, image_width=600, image_height=100)

    lines = result.split("\n")
    left_idx = lines[0].index("Left")
    right_idx = lines[0].index("Right")
    assert right_idx > left_idx
    gap = right_idx - (left_idx + len("Left"))
    assert gap > 3  # Should have significant space between columns


# ── Numpy edge cases ───────────────────────────────────────────────

def test_parse_paddle_result_words_with_numpy_word_boxes():
    """word_boxes as numpy array should not trigger ambiguity error."""
    from src.ocr.paddle_backend import _parse_paddle_result_words

    word_boxes_line = np.array(
        [[10, 10, 60, 50], [65, 10, 110, 50]], dtype=np.int32
    )
    raw = [{
        "rec_texts": ["Hello World"],
        "rec_scores": [0.95],
        "text_word": [["Hello", "World"]],
    "text_word_region": [
        [np.array([[10, 10], [60, 10], [60, 50], [10, 50]])],
        [np.array([[65, 10], [110, 10], [110, 50], [65, 50]])],
    ],
    "text_word_boxes": [word_boxes_line],
        "rec_polys": [np.array(
            [[10, 10], [110, 10], [110, 50], [10, 50]], dtype=np.float32)],
        "text_type": "general",
    }]
    blocks = _parse_paddle_result_words(raw)
    assert len(blocks) == 2
    assert blocks[0].text == "Hello"
    assert blocks[1].text == "World"


def test_poly_to_bbox_contour_format():
    """Polygons with shape (4, 1, 2) should be handled by squeeze."""
    from src.ocr.paddle_backend import _poly_to_bbox

    poly = np.array([
        [[50, 50]], [[200, 50]], [[200, 80]], [[50, 80]]],
        dtype=np.float32)
    bbox = _poly_to_bbox(poly)
    assert bbox == [[50.0, 50.0], [200.0, 50.0], [200.0, 80.0], [50.0, 80.0]]


def test_parse_paddle_result_dict_with_numpy_rec_polys():
    """Dict-format results with numpy array rec_polys should parse correctly."""
    from src.ocr.paddle_backend import _parse_paddle_result

    rec_polys = [
        np.array([[50, 50], [200, 50], [200, 80], [50, 80]], dtype=np.int32),
        np.array([[50, 100], [150, 100], [150, 130], [50, 130]], dtype=np.int32),
    ]
    raw = [{"rec_texts": ["Hello World", "Foo Bar"],
            "rec_scores": [0.95, 0.87],
            "rec_polys": rec_polys}]
    blocks = _parse_paddle_result(raw)
    assert len(blocks) == 2
    assert blocks[0].text == "Hello World"
    assert blocks[1].text == "Foo Bar"
