"""
Structured OCR result data models.

Preserves bounding boxes, confidence scores, and reading order so that
downstream consumers (AI processing, export, overlay) can use rich OCR metadata
rather than a flat string.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextBlock:
    """A single detected text region."""

    text: str
    confidence: float
    bbox: list[list[float]]   # Four corner points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    block_index: int = 0

    @property
    def top(self) -> float:
        """Top-most Y coordinate of the bounding box."""
        return min(pt[1] for pt in self.bbox)

    @property
    def left(self) -> float:
        """Left-most X coordinate of the bounding box."""
        return min(pt[0] for pt in self.bbox)

    @property
    def bottom(self) -> float:
        return max(pt[1] for pt in self.bbox)

    @property
    def right(self) -> float:
        return max(pt[0] for pt in self.bbox)

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass
class OCRResult:
    """Complete OCR output for one image."""

    text: str = ""
    blocks: list[TextBlock] = field(default_factory=list)
    average_confidence: float = 0.0
    language: str = ""
    processing_time: float = 0.0

    @staticmethod
    def from_blocks(blocks: list[TextBlock], language: str = "",
                    processing_time: float = 0.0) -> OCRResult:
        """Build a full OCRResult from a list of TextBlocks.

        Blocks are sorted into reading order (top-to-bottom, then
        left-to-right within lines sharing a similar vertical position)
        and joined with appropriate line/paragraph breaks.
        """
        if not blocks:
            return OCRResult(language=language,
                             processing_time=processing_time)

        sorted_blocks = _sort_reading_order(blocks)
        for i, blk in enumerate(sorted_blocks):
            blk.block_index = i

        text = _join_blocks(sorted_blocks)
        avg_conf = (sum(b.confidence for b in sorted_blocks)
                    / len(sorted_blocks)) if sorted_blocks else 0.0

        return OCRResult(
            text=text,
            blocks=sorted_blocks,
            average_confidence=avg_conf,
            language=language,
            processing_time=processing_time,
        )


# ── Reading-order reconstruction ─────────────────────────────────

def _sort_reading_order(blocks: list[TextBlock]) -> list[TextBlock]:
    """Sort blocks into natural reading order.

    Strategy:
      1. Group blocks into "lines" by similar vertical centre.
      2. Sort lines top-to-bottom.
      3. Within each line, sort left-to-right.
    """
    if not blocks:
        return []

    # Estimate a typical line height from the median block height.
    heights = sorted(b.height for b in blocks if b.height > 0)
    if heights:
        median_height = heights[len(heights) // 2]
    else:
        median_height = 20.0  # safe fallback

    threshold = median_height * 0.5

    # Sort by vertical centre first
    by_y = sorted(blocks, key=lambda b: b.center_y)

    lines: list[list[TextBlock]] = []
    current_line: list[TextBlock] = [by_y[0]]

    for blk in by_y[1:]:
        if abs(blk.center_y - current_line[0].center_y) <= threshold:
            current_line.append(blk)
        else:
            lines.append(current_line)
            current_line = [blk]
    lines.append(current_line)

    # Sort each line left-to-right, then flatten
    ordered: list[TextBlock] = []
    for line in lines:
        line.sort(key=lambda b: b.left)
        ordered.extend(line)

    return ordered


def _join_blocks(blocks: list[TextBlock]) -> str:
    """Join sorted blocks into a single string with line/paragraph breaks.

    Inserts a single newline between lines and a double newline when a
    significant vertical gap suggests a paragraph break.
    """
    if not blocks:
        return ""

    # Estimate typical line height again for paragraph gap detection
    heights = [b.height for b in blocks if b.height > 0]
    median_height = sorted(heights)[len(heights) // 2] if heights else 20.0
    para_gap = median_height * 1.5

    from itertools import pairwise

    parts: list[str] = [blocks[0].text]

    for prev, curr in pairwise(blocks):
        vertical_gap = curr.top - prev.bottom

        # Same line — separate with space
        if abs(curr.center_y - prev.center_y) <= median_height * 0.5:
            parts.append(" " + curr.text)
        # Paragraph break
        elif vertical_gap > para_gap:
            parts.append("\n\n" + curr.text)
        # Regular line break
        else:
            parts.append("\n" + curr.text)

    return "".join(parts)
