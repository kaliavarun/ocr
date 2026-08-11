"""
Layout-aware text renderer for OCR results.

Instead of joining detected text blocks in a flat top-to-bottom, left-to-right
reading order (which discards horizontal positioning), this module renders
text onto a **monospace character grid** whose coordinates are derived from
the pixel bounding boxes of each word.

The result preserves:
  • Indentation and leading whitespace
  • Multi-column layouts
  • Table structure (rendered as ASCII grid tables with ``+---+---+`` borders)
  • Relative spacing between words within a line

The renderer is purely algorithmic — no additional model downloads are
required for basic layout preservation. It works from word-level ``TextBlock``
objects produced by ``PaddleOCRBackend.recognize()`` with
``return_word_box=True``.

When table cell bounding boxes are supplied (by
:class:`~src.ocr.table_backend.TableStructureBackend`), tables are rendered
with proper ASCII borders.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import median

from src.ocr.result import TextBlock

log = logging.getLogger(__name__)


# ── Data models ────────────────────────────────────────────────────────

@dataclass
class TableCell:
    """A single table cell with pixel-coordinate bounding box.

    Coordinates are axis-aligned: (left, top, right, bottom).
    """

    left: float
    top: float
    right: float
    bottom: float
    text: str = ""


@dataclass
class TableResult:
    """Detected table with its cells in pixel coordinates."""

    cells: list[TableCell]
    score: float = 0.0


@dataclass
class LayoutConfig:
    """Tunable parameters for the layout renderer."""

    #: Pixels-per-character-column. If 0, estimated automatically.
    char_width: float = 0.0
    #: Pixels-per-text-row. If 0, estimated automatically.
    char_height: float = 0.0
    #: Minimum confidence for a table to be rendered with ASCII borders.
    min_table_score: float = 0.0


# ── Renderer ───────────────────────────────────────────────────────────

class LayoutRenderer:
    """Render OCR text blocks onto a monospace character grid.

    The renderer accepts a list of ``TextBlock`` objects (typically
    word-level) and produces a string where each word appears at the
    grid column/row corresponding to its pixel bounding box.

    Table regions supplied by
    :class:`~src.ocr.table_backend.TableStructureBackend`
    are rendered as ASCII grid tables with ``+---+---+`` borders.
    """

    def __init__(self, config: LayoutConfig | None = None) -> None:
        self._config = config or LayoutConfig()

    def render(
        self,
        blocks: list[TextBlock],
        image_width: int,
        image_height: int,
        tables: list[TableResult] | None = None,
    ) -> str:
        """Render ``blocks`` onto a grid sized to ``image_width``×``image_height``.

        Args:
            blocks: Word-level (or line-level) text blocks with bounding boxes.
            image_width: Source image width in pixels.
            image_height: Source image height in pixels.
            tables: Pre-detected tables (with cell bounding boxes in pixels).

        Returns:
            A multi-line string with preserved layout.
        """
        if not blocks:
            return ""

        cfg = self._config
        char_width = cfg.char_width or _estimate_char_width(blocks)
        char_height = cfg.char_height or _estimate_char_height(blocks)

        if char_width <= 0 or char_height <= 0:
            log.warning(
                "Could not estimate character cell size (w=%s, h=%s); "
                "falling back to reading-order join",
                char_width, char_height,
            )
            return _fallback_join(blocks)

        grid_w = max(int(image_width / char_width), 1)
        grid_h = max(int(image_height / char_height), 1)

        log.debug(
            "Layout render: %d blocks, grid %dx%d (char cell %dx%d px)",
            len(blocks), grid_w, grid_h, int(char_width), int(char_height),
        )

        grid: list[list[str]] = [
            [" " for _ in range(grid_w)] for _ in range(grid_h)
        ]

        for blk in sorted(blocks, key=lambda b: (b.top, b.left)):
            word = blk.text
            if not word:
                continue
            col = int(blk.left / char_width)
            row = int(blk.top / char_height)
            col = max(0, min(col, grid_w - len(word)))
            row = max(0, min(row, grid_h - 1))
            _write_word(grid, word, row, col)

        grid = self._strip_empty_trailing_rows(grid)

        tables = tables or []
        for table in tables:
            if table.score < cfg.min_table_score:
                continue
            grid = self._render_table(grid, table, char_width, char_height)

        grid = self._strip_empty_trailing_rows(grid)

        return _grid_to_string(grid)

    # ── Table rendering ────────────────────────────────────────────────

    def _render_table(
        self,
        grid: list[list[str]],
        table: TableResult,
        char_width: float,
        char_height: float,
    ) -> list[list[str]]:
        """Replace a table region on the grid with ASCII-bordered cells.

        Converts each cell's pixel bounding box to grid coordinates,
        extracts the text already written to the grid within that cell,
        and re-renders the table with ``+---+`` borders.
        """
        if not table.cells:
            return grid

        cells = table.cells

        col_edges_sorted = sorted(
            {int(c.left / char_width) for c in cells}
            | {int(c.right / char_width) for c in cells}
        )
        row_edges_sorted = sorted(
            {int(c.top / char_height) for c in cells}
            | {int(c.bottom / char_height) for c in cells}
        )

        col_idx = {edge: i for i, edge in enumerate(col_edges_sorted)}
        row_idx = {edge: i for i, edge in enumerate(row_edges_sorted)}

        num_cols = max(len(col_edges_sorted) - 1, 1)
        num_rows = max(len(row_edges_sorted) - 1, 1)

        cell_grid: list[list[str]] = [
            ["" for _ in range(num_cols)] for _ in range(num_rows)
        ]

        for cell in cells:
            cs = int(cell.left / char_width)
            ce = int(cell.right / char_width)
            rs = int(cell.top / char_height)
            re = int(cell.bottom / char_height)

            c0 = col_idx.get(cs, 0)
            c1 = col_idx.get(ce, num_cols)
            r0 = row_idx.get(rs, 0)
            r1 = row_idx.get(re, num_rows)

            c0 = max(0, min(c0, num_cols - 1))
            c1 = max(c0 + 1, min(c1, num_cols))
            r0 = max(0, min(r0, num_rows - 1))
            r1 = max(r0 + 1, min(r1, num_rows))

            cell_text = _extract_cell_text(
                grid, col_edges_sorted, row_edges_sorted, c0, c1, r0, r1
            )
            cell_grid[r0][c0] = cell_text.strip()

        clean = [r for r in cell_grid if any(c.strip() for c in r)]
        if not clean:
            return grid

        table_str = self._render_ascii_table(cell_grid)

        min_col = int(min(c.left for c in cells) / char_width)
        min_row = int(min(c.top for c in cells) / char_height)
        table_lines = table_str.split("\n")

        needed_rows = min_row + len(table_lines)
        while len(grid) < needed_rows:
            grid.append([" " for _ in range(len(grid[0]) if grid else 1)])

        for i, tline in enumerate(table_lines):
            if min_row + i >= len(grid):
                break
            row = grid[min_row + i]
            for j, ch in enumerate(tline):
                col = min_col + j
                if 0 <= col < len(row):
                    row[col] = ch

        return grid

    def _render_ascii_table(self, cell_grid: list[list[str]]) -> str:
        """Render a 2D list of cell strings as a Markdown/plain ASCII table."""
        if not cell_grid:
            return ""

        num_cols = max(len(r) for r in cell_grid) if cell_grid else 0
        if num_cols == 0:
            return ""

        col_widths: list[int] = [0] * num_cols
        for row in cell_grid:
            for ci, cell in enumerate(row):
                for line in cell.split("\n"):
                    col_widths[ci] = max(col_widths[ci], len(line))
                col_widths[ci] = max(col_widths[ci], 1)

        border = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"

        lines: list[str] = [border]

        for row in cell_grid:
            cells = row + [""] * (num_cols - len(row))
            cell_lines_list = [c.split("\n") for c in cells]
            max_lines = max(len(cl) for cl in cell_lines_list) if cell_lines_list else 1

            for sub in range(max_lines):
                rendered: list[str] = []
                for ci in range(num_cols):
                    lines_in_cell = cell_lines_list[ci] if ci < len(cell_lines_list) else [""]
                    text = lines_in_cell[sub] if sub < len(lines_in_cell) else ""
                    rendered.append(text.ljust(col_widths[ci]))
                lines.append("|" + "|".join(f" {cell} " for cell in rendered) + "|")

            lines.append(border)

        return "\n".join(lines)

    def _strip_empty_trailing_rows(self, grid: list[list[str]]) -> list[list[str]]:
        """Remove trailing rows that are entirely blank."""
        while grid and all(ch == " " for ch in grid[-1]):
            grid.pop()
        return grid


# ── Helpers ────────────────────────────────────────────────────────────

def _estimate_char_width(blocks: list[TextBlock]) -> float:
    """Estimate pixel width of one character column from OCR blocks."""
    ratios = []
    for blk in blocks:
        text = blk.text
        if not text:
            continue
        width = blk.right - blk.left
        if width > 0:
            ratios.append(width / max(len(text), 1))
    if ratios:
        return max(median(ratios), 1.0)
    return 0.0


def _estimate_char_height(blocks: list[TextBlock]) -> float:
    """Estimate pixel height of one text row from OCR blocks."""
    heights = sorted(b.height for b in blocks if b.height > 0)
    if heights:
        return max(heights[len(heights) // 2], 1.0)
    return 0.0


def _write_word(grid: list[list[str]], word: str, row: int, col: int) -> None:
    """Write ``word`` into the grid at ``(row, col)``, overwriting existing chars."""
    grid_w = len(grid[0]) if grid else 0
    grid_h = len(grid)
    if row < 0 or row >= grid_h:
        return
    for i, ch in enumerate(word):
        c = col + i
        if 0 <= c < grid_w:
            grid[row][c] = ch


def _extract_cell_text(
    grid: list[list[str]],
    col_edges: list[int],
    row_edges: list[int],
    c0: int,
    c1: int,
    r0: int,
    r1: int,
) -> str:
    """Extract text from the grid within the cell's grid boundaries.

    ``c0``/``c1`` are indices into ``col_edges``; ``r0``/``r1`` are indices
    into ``row_edges``. The function iterates over the grid rows at
    ``row_edges[r0]`` … ``row_edges[r1-1]`` and column segments at
    ``col_edges[c0]`` … ``col_edges[c1-1]``.
    """
    lines: list[str] = []
    for ri in range(r0, r1):
        if ri >= len(row_edges):
            break
        grid_row = row_edges[ri]
        if grid_row >= len(grid):
            break
        row_data = grid[grid_row]
        row_chars: list[str] = []
        for ci in range(c0, c1):
            if ci >= len(col_edges) - 1:
                break
            cs = col_edges[ci]
            ce = col_edges[ci + 1]
            for gc in range(max(0, cs), min(ce, len(row_data))):
                row_chars.append(row_data[gc])
        lines.append("".join(row_chars).rstrip())
    return "\n".join(lines) if lines else ""


def _grid_to_string(grid: list[list[str]]) -> str:
    """Convert a 2D character grid into a multi-line string."""
    if not grid:
        return ""
    return "\n".join(
        "".join(row).rstrip() if isinstance(row, list) else str(row)
        for row in grid
    )


def _fallback_join(blocks: list[TextBlock]) -> str:
    """Emergency fallback: simple reading-order join."""
    from src.ocr.result import _join_blocks, _sort_reading_order

    sorted_blocks = _sort_reading_order(blocks)
    return _join_blocks(sorted_blocks)
