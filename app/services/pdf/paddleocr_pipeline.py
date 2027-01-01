"""PaddleOCR-VL structural-pass contract + parser."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Label taxonomy — PP-DocLayout (V3 in the v1.5/v1.6 pipelines) categories → the existing region_type vocab
# (TEXT / TABLE / TITLE / CAPTION / IMAGE / FIGURE / BLANK) used across the
# pipeline. Labels are lowercased before lookup; anything unmapped falls back to
# TEXT (conservative: TEXT is OCR-eligible and never treated as a product crop,
# so an unknown label can't silently become a bogus image crop).
# ---------------------------------------------------------------------------
PADDLE_LABEL_TO_REGION_TYPE: Dict[str, str] = {
    # titles / headers
    "doc_title": "TITLE",
    "title": "TITLE",
    "paragraph_title": "TITLE",
    "chart_title": "TITLE",
    "table_title": "TITLE",
    "figure_title": "CAPTION",
    "abstract": "TEXT",
    # body text
    "text": "TEXT",
    "plain_text": "TEXT",
    "content": "TEXT",
    "reference": "TEXT",
    "footnote": "TEXT",
    "header": "TEXT",
    "footer": "TEXT",
    "page_number": "TEXT",
    "header_image": "TEXT",
    "footer_image": "TEXT",
    "aside_text": "TEXT",
    "number": "TEXT",
    "reference_content": "TEXT",
    "vision_footnote": "CAPTION",
    # captions
    "figure_caption": "CAPTION",
    "image_caption": "CAPTION",
    "table_caption": "CAPTION",
    "caption": "CAPTION",
    "chart_caption": "CAPTION",
    # tables / forms (structure preserved as HTML/markdown in metadata)
    "table": "TABLE",
    "form": "TABLE",
    # visual blocks — the product-crop sources
    "image": "IMAGE",
    "figure": "FIGURE",
    "chart": "FIGURE",
    "diagram": "FIGURE",
    "seal": "FIGURE",
    # math / code stay text-eligible
    "formula": "TEXT",
    "formula_number": "TEXT",
    "display_formula": "TEXT",
    "inline_formula": "TEXT",
    "equation": "TEXT",
    "algorithm": "TEXT",
    "code": "TEXT",
}

#: region_types that are product-image crop sources (Stage 3 cuts crops from
#: these). RT-DETR's chart boxes are a new, welcome crop source.
CROP_SOURCE_REGION_TYPES = frozenset({"IMAGE", "FIGURE"})

#: Crop-source labels whose content is text the VLM read (chart values, diagram notes, a name
#: printed across a photo). They stay crop sources AND feed chunking / discovery. Only true when
#: the Modal app runs with chart recognition and image-block OCR on; otherwise content is empty.
TEXT_BEARING_CROP_LABELS = frozenset({"chart", "diagram", "image"})

#: Labels whose recognized content is structured (kept as HTML in metadata for
#: the TABLE region so Stage 2 can preserve table structure).
TABLE_REGION_TYPES = frozenset({"TABLE"})

#: Used only when the Modal app matched no PP-DocLayoutV3 box to a block (or predates scores);
#: `metadata.confidence_source` says which, so a default never reads as a measurement.
DEFAULT_REGION_CONFIDENCE = 0.9


_REFUSAL_SENTENCE = re.compile(r"The image is too blurry to recogni[sz]e any text content\.?", re.I)
_CJK = r"\u3040-\u30ff\u3400-\u9fff"
_CJK_RUN = re.compile(rf"\[[^\]\n]*[{_CJK}][^\]\n]*\]|[{_CJK}][{_CJK}\u3000-\u303f\uff00-\uffef\s]*")
_WRITTEN = re.compile(r"[A-Za-z\u00c0-\u024f\u0370-\u03ff]")
LATIN_PAGE_LETTERS = 30


def drop_invented_text(content: str, page_text: str) -> str:
    """Remove what the reader makes up on icons and empty cells: its refusal sentence, and Chinese on a Latin or Greek page."""
    out = _REFUSAL_SENTENCE.sub("", content or "")
    if len(_WRITTEN.findall(re.sub(r"<[^>]+>", "", _REFUSAL_SENTENCE.sub("", page_text or "")))) >= LATIN_PAGE_LETTERS:
        out = _CJK_RUN.sub("", out)
    if out == content:
        return out
    return re.sub(r"\n{3,}", "\n\n", out).strip() if re.search(r"\w", re.sub(r"<[^>]+>", "", out)) else ""


@dataclass
class PaddleRegion:
    """One region from a PaddleOCR-VL parse.

    ``bbox`` is ``(x0, y0, x1, y1)`` in **0..1** normalized space. ``content`` is
    the recognized text (markdown for tables, LaTeX for formulas, empty for pure
    visual blocks). ``order`` is the reading-order index from PP-DocLayoutV3.
    """

    label: str
    bbox: Tuple[float, float, float, float]  # 0..1 normalized (x0, y0, x1, y1)
    content: str
    order: int
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def region_type(self) -> str:
        return PADDLE_LABEL_TO_REGION_TYPE.get(self.label.strip().lower(), "TEXT")

    @property
    def is_crop_source(self) -> bool:
        return self.region_type in CROP_SOURCE_REGION_TYPES

    @property
    def is_text_bearing(self) -> bool:
        # Charts/diagrams are crop sources but their VLM-recognized text is
        # meaningful (S1-1) — count it as text-bearing so page-mode reading text
        # includes it, matching region_to_layout_element's text_content handling.
        return bool(self.content) and (
            self.region_type not in CROP_SOURCE_REGION_TYPES
            or self.label.strip().lower() in TEXT_BEARING_CROP_LABELS
        )


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def parse_parse_response(payload: Dict[str, Any]) -> List[PaddleRegion]:
    """Turn the Modal ``/parse`` JSON into :class:`PaddleRegion` list.

    Normalizes pixel bbox → 0..1 using the response's ``width``/``height``,
    clamps + order-corrects. Regions missing a usable bbox are skipped (never
    guessed). Returns regions in reading order.
    """
    # Page dimensions are load-bearing: every bbox is normalised against them.
    # This used to read `float(... or 0) or 1.0`, so a response with a missing or
    # zero width divided pixel coordinates by 1.0 — a bbox at x=1800 clamped to
    # 1.0, collapsing every region onto the page edge, and nothing raised. A
    # response we cannot normalise is a malformed response, not a page with odd
    # layout: raise so the caller marks the page `ocr_failed` and retries it.
    from app.services.pdf.paddleocr_endpoint_manager import PaddleOCRResponseError

    try:
        width = float(payload.get("width") or 0)
        height = float(payload.get("height") or 0)
    except (TypeError, ValueError) as exc:
        raise PaddleOCRResponseError(f"non-numeric page dimensions in parse response: {exc}")
    if not (width > 0 and height > 0):
        raise PaddleOCRResponseError(
            f"parse response has unusable page dimensions (width={width!r}, "
            f"height={height!r}) — cannot normalise bboxes"
        )

    out: List[PaddleRegion] = []
    skipped_degenerate = 0
    for raw in payload.get("regions", []) or []:
        bbox = raw.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            skipped_degenerate += 1
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            skipped_degenerate += 1
            continue
        meta: Dict[str, object] = {}
        if raw.get("truncation_suspected") is True:
            meta["truncation_suspected"] = True
        score = raw.get("score")
        if isinstance(score, (int, float)) and math.isfinite(score):
            meta["score"] = float(score)
            meta["score_source"] = raw.get("score_source") or "detector"
        poly = _normalise_polygon(raw.get("polygon"), width, height)
        if poly:
            meta["polygon"] = poly
        nx0, ny0, nx1, ny1 = (
            _clamp01(x0 / width), _clamp01(y0 / height),
            _clamp01(x1 / width), _clamp01(y1 / height),
        )
        if nx1 < nx0:
            nx0, nx1 = nx1, nx0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0
        # A zero-area box is not a region. It survives clamping happily and then
        # becomes a layout element with width 0 — a crop of nothing for Stage 3
        # and a chunk of nothing for Stage 2.
        if (nx1 - nx0) <= 0 or (ny1 - ny0) <= 0:
            skipped_degenerate += 1
            continue
        out.append(
            PaddleRegion(
                label=str(raw.get("label") or "text"),
                bbox=(nx0, ny0, nx1, ny1),
                content=str(raw.get("content") or ""),
                order=int(raw.get("order", len(out))),
                metadata=meta,
            )
        )
    if skipped_degenerate:
        logger.warning(
            f"PaddleOCR parse: skipped {skipped_degenerate} degenerate region(s) "
            f"(non-numeric, non-finite, or zero-area bbox)"
        )
    out.sort(key=lambda r: r.order)
    page_text = "\n".join(r.content for r in out)
    for region in out:
        region.content = drop_invented_text(region.content, page_text)
    return out


def _normalise_polygon(points: Any, width: float, height: float) -> List[Tuple[float, float]]:
    """PP-DocLayoutV3 polygon points (pixels of the image sent) → 0..1; [] when absent or unusable."""
    if not isinstance(points, list) or len(points) < 3:
        return []
    out: List[Tuple[float, float]] = []
    for pt in points:
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            return []
        if not (math.isfinite(x) and math.isfinite(y)):
            return []
        out.append((_clamp01(x / width), _clamp01(y / height)))
    return out


def region_to_layout_element(
    region: PaddleRegion,
    page_width_px: float,
    page_height_px: float,
    page_number: int,
) -> Dict[str, object]:
    """Convert a :class:`PaddleRegion` (0..1) into a pixel-space layout element
    matching the ``layout_elements[]`` contract Stage 2 chunking, Stage 3 crops,
    and focused extraction already consume.

    ``page_width_px`` / ``page_height_px`` are the rendered page pixel size
    (250 DPI render) used to denormalize.
    """
    x0, y0, x1, y1 = region.bbox
    return {
        "region_type": region.region_type,
        "bbox": {
            "x": x0 * page_width_px,
            "y": y0 * page_height_px,
            "width": (x1 - x0) * page_width_px,
            "height": (y1 - y0) * page_height_px,
            "page": page_number,
        },
        "confidence": region.metadata.get("score", DEFAULT_REGION_CONFIDENCE),
        "reading_order": region.order,
        "text_content": region.content if (
            region.region_type not in CROP_SOURCE_REGION_TYPES
            or region.label.strip().lower() in TEXT_BEARING_CROP_LABELS
        ) else "",
        "fragments": [],  # PaddleOCR returns merged regions; no sub-fragment list.
        "metadata": {
            "paddle_label": region.label,
            # Table content is markdown/HTML from the VLM — preserve for Stage 2.
            "html": region.content if region.region_type in TABLE_REGION_TYPES else None,
            "source": "paddleocr-vl",
            "truncation_suspected": region.metadata.get("truncation_suspected") is True,
            "confidence_source": region.metadata.get("score_source") or "default",
            "polygon": [
                [x * page_width_px, y * page_height_px] for x, y in region.metadata.get("polygon") or []
            ] or None,
        },
    }


def regions_to_layout_elements(
    regions: List[PaddleRegion],
    page_width_px: float,
    page_height_px: float,
    page_number: int,
) -> List[Dict[str, object]]:
    """Convert a page's regions into the ``layout_elements[]`` list persisted to
    ``document_layout_analysis`` (``BLANK`` regions dropped — there are none in
    PaddleOCR's taxonomy, but the guard mirrors the old contract)."""
    return [
        region_to_layout_element(r, page_width_px, page_height_px, page_number)
        for r in regions
        if r.region_type != "BLANK"
    ]


def regions_to_reading_text(regions: List[PaddleRegion]) -> str:
    """Join text-bearing regions in reading order — the page's plain text.

    Used as the page text for discovery + chunking input. Regions arrive in
    reading order already, so this is an order-preserving join.
    """
    return "\n\n".join(r.content for r in regions if r.is_text_bearing and r.content).strip()
