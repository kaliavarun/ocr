"""Unit tests for the table structure recognition backend.

Tests verify:
  - Cell bounding box parsing from PaddleOCR's output format
  - Fallback parsing for axis-aligned (4-value) bboxes
  - Graceful handling of empty/unavailable model
  - Table cell geometry extraction
"""

from unittest.mock import MagicMock

import numpy as np

from src.ocr.table_backend import (
    TableStructureBackend,
    _bbox_to_cell,
    _parse_table_cells,
    _result_to_dict,
)


def test_bbox_to_cell_8_values():
    """8-value bbox (4 corner points) should convert to axis-aligned cell."""
    bbox = [10.0, 20.0, 30.0, 20.0, 30.0, 40.0, 10.0, 40.0]
    cell = _bbox_to_cell(bbox)
    assert cell is not None
    assert cell.left == 10.0
    assert cell.top == 20.0
    assert cell.right == 30.0
    assert cell.bottom == 40.0


def test_bbox_to_cell_4_values():
    """4-value bbox (axis-aligned) should convert correctly."""
    bbox = [10.0, 20.0, 30.0, 40.0]
    cell = _bbox_to_cell(bbox)
    assert cell is not None
    assert cell.left == 10.0
    assert cell.top == 20.0
    assert cell.right == 30.0
    assert cell.bottom == 40.0


def test_bbox_to_cell_numpy_array():
    """numpy array bbox should be handled."""
    bbox = np.array([10.0, 20.0, 30.0, 20.0, 30.0, 40.0, 10.0, 40.0])
    cell = _bbox_to_cell(bbox)
    assert cell is not None
    assert cell.left == 10.0
    assert cell.right == 30.0


def test_bbox_to_cell_invalid():
    """Invalid bbox should return None."""
    assert _bbox_to_cell([1.0]) is None
    assert _bbox_to_cell([]) is None
    assert _bbox_to_cell([5, 5, 5, 5]) is None  # zero-area


def test_result_to_dict_plain():
    """Plain dict results pass through."""
    page = {"bbox": [[0, 0, 10, 10]], "structure": [], "structure_score": 0.9}
    result = _result_to_dict(page)
    assert result == page


def test_result_to_dict_mock_object():
    """Objects with _to_json method are converted."""
    mock_obj = MagicMock()
    mock_obj._to_json = MagicMock(return_value={"bbox": [], "structure": []})
    result = _result_to_dict(mock_obj)
    assert result == {"bbox": [], "structure": []}


def test_parse_table_cells_basic():
    """Should parse <td> tags with corresponding bboxes."""
    bboxes = [
        [0, 0, 50, 0, 50, 20, 0, 20],
        [50, 0, 100, 0, 100, 20, 50, 20],
        [0, 20, 50, 20, 50, 40, 0, 40],
        [50, 20, 100, 20, 100, 40, 50, 40],
    ]
    # SLANet uses <td></td> as a single merged token
    structure = ["<tr>", "<td></td>", "<td></td>", "</tr>",
                 "<tr>", "<td></td>", "<td></td>", "</tr>"]
    cells = _parse_table_cells(bboxes, structure)
    assert len(cells) == 4
    assert cells[0].left == 0
    assert cells[0].right == 50
    assert cells[1].left == 50


def test_parse_table_cells_split_td():
    """Should parse split <td> and </td> tokens."""
    bboxes = [[0, 0, 50, 0, 50, 20, 0, 20]]
    structure = ["<tr>", "<td>", "</td>", "</tr>"]
    cells = _parse_table_cells(bboxes, structure)
    assert len(cells) == 1


def test_parse_table_cells_no_td():
    """Structure without <td> should return no cells."""
    cells = _parse_table_cells([], ["<tr>", "</tr>"])
    assert cells == []


def test_parse_table_cells_fewer_bboxes():
    """Fewer bboxes than <td> tags should not crash."""
    bboxes = [[0, 0, 10, 0, 10, 10, 0, 10]]
    structure = ["<tr>", "<td></td>", "<td></td>", "</tr>"]
    cells = _parse_table_cells(bboxes, structure)
    assert len(cells) == 1


def test_backend_not_available_returns_empty():
    """Recognize should return empty list when model is not initialized."""
    backend = TableStructureBackend()
    # Don't initialize — model should be None
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    result = backend.recognize(img)
    assert result == []


def test_backend_shutdown_when_not_initialized():
    """Shutdown should be safe to call when not initialized."""
    backend = TableStructureBackend()
    backend.shutdown()
    assert backend._model is None


def test_backend_shutdown_with_mock():
    """Shutdown should close an initialized mock model."""
    backend = TableStructureBackend()
    mock_model = MagicMock()
    backend._model = mock_model
    backend.shutdown()
    mock_model.close.assert_called_once()
    assert backend._model is None
