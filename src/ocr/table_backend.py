"""
Table structure recognition backend.

Wraps PaddleOCR's ``TableStructureRecognition`` (SLANet) model to detect
table cell structures in document images. Returns pixel-coordinate cell
bounding boxes that the :class:`~src.ocr.layout_renderer.LayoutRenderer`
consumes to render ASCII-bordered tables.

Models are cached within the project's ``models/paddleocr/`` directory
(see ``src/utils/paths.py``) — they are never stored in the user's
home directory.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.ocr.layout_renderer import TableCell, TableResult
from src.utils.paths import configure_paddle_cache

configure_paddle_cache()

log = logging.getLogger(__name__)

try:
    from paddleocr import TableStructureRecognition
    _TABLE_MODEL_AVAILABLE = True
except Exception:  # pragma: no cover
    _TABLE_MODEL_AVAILABLE = False
    TableStructureRecognition = None  # type: ignore[assignment]


class TableStructureBackend:
    """Backend for detecting table cell structures via PaddleOCR SLANet.

    The model operates on the full document image and returns detected
    table cell bounding boxes with confidence scores. Only cells belonging
    to a single table per image are expected (one dominant table).
    """

    def __init__(self) -> None:
        self._model: Any | None = None

    def initialize(self) -> None:
        """Lazy-initialise the table recognition model."""
        if self._model is not None:
            return

        if not _TABLE_MODEL_AVAILABLE or TableStructureRecognition is None:
            raise RuntimeError(
                "TableStructureRecognition is not available. "
                "Install it with: pip install paddleocr"
            )

        log.info("Initialising TableStructureRecognition (SLANet)")
        try:
            self._model = TableStructureRecognition()
        except Exception as exc:
            log.error("Failed to initialise table structure model: %s", exc)
            raise RuntimeError(
                f"Failed to initialise table structure model: {exc}"
            ) from exc

    def is_available(self) -> bool:
        """Return True if the model loaded successfully."""
        return self._model is not None

    def recognize(self, image: np.ndarray) -> list[TableResult]:
        """Detect table structures in ``image``.

        Args:
            image: BGR or RGB numpy array (same as expected by PaddleOCR).

        Returns:
            A list of :class:`TableResult` objects, one per detected table.
            Returns an empty list if no tables are found or the model
            is not initialised.
        """
        if self._model is None:
            return []

        try:
            results = self._model.predict(image)
        except Exception as exc:
            log.warning("TableStructureRecognition failed: %s", exc)
            return []

        tables: list[TableResult] = []

        for res in results:
            res_dict = _result_to_dict(res)
            structure = res_dict.get("structure", [])
            bboxes = res_dict.get("bbox", [])
            score = res_dict.get("structure_score", 0.0)

            if not bboxes or not structure:
                continue

            cells = _parse_table_cells(bboxes, structure)
            if not cells:
                continue

            tables.append(TableResult(cells=cells, score=float(score)))

        return tables

    def shutdown(self) -> None:
        """Release the model."""
        if self._model is not None:
            try:
                self._model.close()
            except Exception:
                pass
            self._model = None


# ── Result parsing ─────────────────────────────────────────────────────

def _to_list(arr: Any) -> list:
    """Convert numpy arrays or other array-likes to a plain list."""
    if hasattr(arr, "tolist"):
        return arr.tolist()
    if isinstance(arr, (list, tuple)):
        return list(arr)
    return []


def _result_to_dict(res: Any) -> dict:
    """Convert a PaddleX result object to a plain dict."""
    if isinstance(res, dict):
        return res
    if hasattr(res, "_to_json"):
        return res._to_json()
    if hasattr(res, "json"):
        return res.json
    if hasattr(res, "str"):
        return res.str
    return dict(res) if res else {}


def _parse_table_cells(
    bboxes: list,
    structure: list[str],
) -> list[TableCell]:
    """Parse table structure output into :class:`TableCell` objects.

    PaddleOCR's table structure recognition returns:
    - ``bbox``: list of cell bounding boxes (each has 8 values = 4 corner
      points as ``x0,y0,x1,y1,x2,y2,x3,y3``)
    - ``structure``: list of HTML-like tags that define the table structure

    Each ``<td>`` (or ``<td></td>`` merged token) in the structure list
    that has a corresponding bbox entry corresponds to one table cell.
    The ``td_token`` set used by PaddleOCR is ``["<td>", "<td", "<td></td>"]``.
    """

    bd_boxes = _to_list(bboxes)
    if not bd_boxes:
        return []

    cells: list[TableCell] = []
    bbox_idx = 0

    for token in structure:
        if not isinstance(token, str):
            continue
        is_td = token in ("<td>", "<td></td>") or token.startswith("<td>")
        if is_td and bbox_idx < len(bd_boxes):
            bbox = bd_boxes[bbox_idx]
            cell = _bbox_to_cell(bbox)
            if cell is not None:
                cells.append(cell)
            bbox_idx += 1

    return cells


def _bbox_to_cell(bbox: Any) -> TableCell | None:
    """Convert a table cell bounding box to a :class:`TableCell`.

    The bbox format from SLANet is typically 4 corner points
    (8 values: x0,y0,x1,y1,x2,y2,x3,y3), but may also be a list of
    [x1,y1,x2,y2] for axis-aligned boxes or a 4x2 array.
    """
    arr = np.array(bbox, dtype=float).flatten()

    if len(arr) >= 8:
        xs = arr[0::2]
        ys = arr[1::2]
        left = float(np.min(xs))
        top = float(np.min(ys))
        right = float(np.max(xs))
        bottom = float(np.max(ys))
    elif len(arr) == 4:
        left = float(arr[0])
        top = float(arr[1])
        right = float(arr[2])
        bottom = float(arr[3])
    else:
        return None

    if right <= left or bottom <= top:
        return None

    return TableCell(
        left=left,
        top=top,
        right=right,
        bottom=bottom,
    )
