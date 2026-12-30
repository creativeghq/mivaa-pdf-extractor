"""Product spec extraction via Claude Vision on rendered PDF spec pages."""

import base64
import io
import logging
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Set

import pymupdf
from PIL import Image

from app.services.core.anthropic_error_reporter import report_anthropic_failure
from app.services.metadata.field_registry import field_registry
from app.services.metadata.metadata_normalizer import scale_value
from app.services.utilities.prompt_registry import get_cached

logger = logging.getLogger(__name__)

# Haiku 4.5 is plenty capable for ceramic tile spec extraction and 10x cheaper
# than Opus. If results are weak on a specific catalog, we can override via
# env var without changing code.
CLAUDE_VISION_MODEL = os.getenv("PRODUCT_SPEC_VISION_MODEL", "claude-haiku-5-5")

# Render DPI for PDF pages. 280 is high enough for the technical-characteristics
# icon strip (slip resistance / PEI / water absorption glyphs are ~20-30 px tall
# at 220 DPI and Claude Haiku struggles to classify them; at 280 they're
# clearly readable). When the resulting PNG exceeds 5 MB, _render_page_under_limit
# drops DPI step-by-step and switches to JPEG so we always fit within Claude's
# hard limit without losing the icons.
PAGE_RENDER_DPI = 280

# Max bytes per image before we downscale. 4 MB leaves comfortable headroom
# under Claude's 5 MB hard limit after base64 expansion overhead.
MAX_IMAGE_BYTES = 4_000_000

# Prompt: extraction / image_analysis / product_spec_vision (#347 phase 3P).


from app.services.core.claude_tool_call import ToolCallNotReturned, extract_tool_input


def _build_spec_prompt(product_name: str, category: Optional[str] = None) -> str:
    """Fill the stored spec template with the target product name (and category fields).

    A plain `.replace`, because the template embeds literal JSON braces. `{category_fields}`
    is filled from the registry when the stored prompt carries that placeholder.
    """
    safe = (product_name or "").strip() or "the product on this page"
    template = get_cached("extraction", "product_spec_vision", stage="image_analysis")
    prompt = template.replace("{product_name}", safe)
    if "{category_fields}" in prompt:
        block = ""
        if category and field_registry.is_loaded:
            block = field_registry.priority_fields_prompt(category)
        prompt = prompt.replace("{category_fields}", block)
    return prompt


# Was `SPEC_PROMPT = _build_spec_prompt(...)`, evaluated at IMPORT time — which can neither
# await nor reach the prompt store. A function instead, resolved when it is actually needed
# (#347 phase 3P).
# The forced tool for spec extraction (#25 M12-2).
SPEC_VISION_TOOL = {
    "name": "emit_product_spec",
    "description": (
        "Emit the extracted product specification for this catalogue page as a JSON "
        "object, using exactly the keys described in the instructions."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"page_contains_target": {"type": "boolean"}},
        "required": ["page_contains_target"],
        "additionalProperties": True,
    },
}


def default_spec_prompt() -> str:
    return _build_spec_prompt("the product on this page")


def _render_pdf_page_to_bytes(
    pdf_path: str,
    page_index: int,
    dpi: int = PAGE_RENDER_DPI,
    *,
    fmt: str = "png",
    jpeg_quality: int = 85,
) -> bytes:
    """Render one PDF page to image bytes.

    `fmt` may be "png" or "jpg". JPEG is ~4-6x smaller for photographic
    brochure pages and is used as a fallback when PNG renders exceed the
    5 MB Claude limit (some high-res Harmony spreads produce 6-8 MB PNGs).
    """
    doc = pymupdf.open(pdf_path)
    try:
        pix = doc[page_index].get_pixmap(dpi=dpi)
        if fmt == "jpg":
            return pix.tobytes("jpg", jpg_quality=jpeg_quality)
        return pix.tobytes("png")
    finally:
        doc.close()


def _render_page_under_limit(
    pdf_path: str,
    page_index: int,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> Optional[bytes]:
    """Render a PDF page into bytes guaranteed to fit under `max_bytes`."""
    # Pass 1: PNG at several DPIs
    for dpi in (PAGE_RENDER_DPI, 180, 150, 120):
        try:
            data = _render_pdf_page_to_bytes(pdf_path, page_index, dpi=dpi, fmt="png")
        except Exception as e:
            logger.warning(f"   ⚠️ PNG render page {page_index} @ {dpi} dpi failed: {e}")
            continue
        if len(data) <= max_bytes:
            return data

    # Pass 2: JPEG at several DPI / quality combos
    for dpi, q in ((180, 88), (150, 85), (120, 80), (100, 75)):
        try:
            data = _render_pdf_page_to_bytes(
                pdf_path, page_index, dpi=dpi, fmt="jpg", jpeg_quality=q,
            )
        except Exception as e:
            logger.warning(f"   ⚠️ JPEG render page {page_index} @ {dpi} dpi q={q} failed: {e}")
            continue
        if len(data) <= max_bytes:
            return data

    # Last-resort attempt — even an oversized payload is preferable to None
    # since the caller logs the failure and moves on.
    try:
        return _render_pdf_page_to_bytes(pdf_path, page_index, dpi=100, fmt="jpg", jpeg_quality=70)
    except Exception:
        return None


def _shrink_if_needed(png_bytes: bytes, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """Downscale a PNG (and optionally flatten to JPEG) to fit under max_bytes."""
    if len(png_bytes) <= max_bytes:
        return png_bytes
    try:
        im = Image.open(io.BytesIO(png_bytes))
        im.load()  # force decode so errors surface here, not later
    except Exception as e:
        logger.warning(
            f"product_spec_vision_extractor: PIL could not open {len(png_bytes)//1024} KB "
            f"PNG from PyMuPDF ({e}); returning raw bytes unchanged"
        )
        return png_bytes
    # Flatten alpha to white so JPEG fallback works if we need it.
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")

    # Pass 1: PNG at descending sizes.
    last_png = png_bytes
    for edge in (2200, 1800, 1400, 1100, 900, 700):
        scaled = im.copy()
        scaled.thumbnail((edge, edge))
        buf = io.BytesIO()
        scaled.save(buf, format="PNG", optimize=True)
        out = buf.getvalue()
        last_png = out
        if len(out) <= max_bytes:
            return out

    # Pass 2: JPEG fallback — always fits thanks to much better compression.
    for edge, quality in ((2200, 88), (1800, 88), (1400, 85), (1100, 82)):
        scaled = im.copy()
        scaled.thumbnail((edge, edge))
        buf = io.BytesIO()
        scaled.save(buf, format="JPEG", quality=quality, optimize=True)
        out = buf.getvalue()
        if len(out) <= max_bytes:
            return out

    # Last resort: return whatever is smallest. _call_claude_vision will still
    # attempt it; a 400 from Claude is preferable to silently dropping a page.
    return last_png


def _detect_image_media_type(image_bytes: bytes) -> str:
    """Sniff PNG vs JPEG from the first few bytes so we can tell Claude which
    media_type to use after _shrink_if_needed may have re-encoded to JPEG."""
    if image_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "image/png"  # fallback


def _call_claude_vision(
    png_bytes: bytes,
    prompt: Optional[str] = None,
    *,
    job_id: Optional[str] = None,
    product_id: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Single Claude Vision call, returns parsed JSON dict or None on failure."""
    if prompt is None:
        prompt = default_spec_prompt()
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.error("product_spec_vision_extractor: ANTHROPIC_API_KEY not set")
        return None

    image_bytes = _shrink_if_needed(png_bytes)
    media_type = _detect_image_media_type(image_bytes)
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    logger.info(
        f"   📤 spec vision: sending {len(image_bytes)//1024} KB {media_type} to Claude"
    )

    try:
        from app.services.core.claude_helper import tracked_claude_call
        resp = tracked_claude_call(
            task="product_spec_vision_extraction",
            model=model or CLAUDE_VISION_MODEL,
            max_tokens=3000,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}},
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                ],
            }],
            job_id=job_id,
            product_id=product_id,
            # Forced, so the reply is a tool call and not prose that has to be repaired.
            # This whole chain is synchronous up through product_spec_extractor_v2, so it
            # uses the sync helper plus the shared extractor rather than
            # `call_with_tool` — same contract, no event loop required, and no async
            # refactor smuggled into a parsing fix.
            extra_kwargs={
                "tools": [SPEC_VISION_TOOL],
                "tool_choice": {"type": "tool", "name": SPEC_VISION_TOOL["name"]},
            },
        )
    except Exception as e:
        report_anthropic_failure(e, service="product_spec_vision_extractor")
        logger.warning(f"product_spec_vision_extractor: Claude call failed: {e}")
        return None

    # The fence-stripping and the json.loads that used to be here are gone with the
    # contract that needed them. The comment on the strip said it all: "if Claude
    # ignored the 'no fences' instruction" — repair logic written by someone who had
    # already watched the free-form contract break.
    try:
        data = extract_tool_input(resp, SPEC_VISION_TOOL["name"])
    except ToolCallNotReturned as e:
        # None = this page FAILED; the caller counts it and moves to the next page. A page
        # with nothing for the product answers page_contains_target=false instead.
        logger.warning(f"product_spec_vision_extractor: {e}")
        return None
    if not isinstance(data.get("page_contains_target"), bool):
        logger.warning("product_spec_vision_extractor: reply has no boolean page_contains_target")
        return None
    return data


def _get_source_pdf_path(document_id: str) -> Optional[str]:
    """Find the source PDF for a document on disk."""
    candidates = [
        f"/tmp/pdf_processor_{document_id}/{document_id}.pdf",
        f"/tmp/pdf_processor_{document_id}/source.pdf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            if size > 0:
                return p
            # Empty file — clean it up so the caller's re-download writes
            # cleanly without an EEXIST or partial-write conflict.
            try:
                os.unlink(p)
            except OSError:
                pass
    return None


# Per-document memo for the layout-cache text map. The cache is immutable for the
# life of a job, so reading it once per document (not once per product) is safe.
# Bounded so a long-lived worker doesn't accumulate full-document text maps.
_CACHE_TEXT_BY_DOC: Dict[str, Dict[int, str]] = {}
_CACHE_TEXT_MAX_DOCS = 4


def _normalize_for_match(s: str) -> str:
    """Accent-strip + uppercase so 'PIQUÉ' matches 'PIQUE' for name lookup."""
    import unicodedata
    s = unicodedata.normalize("NFD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.upper().strip()


def _load_cache_page_texts(document_id: Optional[str]) -> Dict[int, str]:
    """0-indexed PDF page → PaddleOCR-VL reading-order text, from the layout cache."""
    if not document_id:
        return {}
    memo = _CACHE_TEXT_BY_DOC.get(document_id)
    if memo is not None:
        return memo
    try:
        from app.services.core.supabase_client import get_supabase_client
        from app.api.pdf_processing.stage_1_layout_precompute import (
            load_page_texts_from_cache,
        )
        # 0-indexed to match PDF page indices used by doc[idx] in the name scan.
        result = load_page_texts_from_cache(
            get_supabase_client(), document_id, logger=logger, zero_indexed=True,
        )
    except Exception as e:
        logger.debug(f"   spec vision: layout cache read failed (non-fatal): {e}")
        return {}
    # Memoize only non-empty successes, so a transient failure / no-rows can retry
    # on the next product instead of caching an empty map. Evict oldest on overflow.
    if result:
        if len(_CACHE_TEXT_BY_DOC) >= _CACHE_TEXT_MAX_DOCS:
            oldest = next(iter(_CACHE_TEXT_BY_DOC), None)
            if oldest is not None:
                _CACHE_TEXT_BY_DOC.pop(oldest, None)  # crash-safe under concurrency
        _CACHE_TEXT_BY_DOC[document_id] = result
    return result


def _find_pages_by_name_in_texts(
    page_texts: Dict[int, str], product_name: str, max_pages: int = 12,
) -> List[int]:
    """0-indexed pages whose (normalized) reading-order text contains the name.

    The cache-backed counterpart to :func:`_find_pdf_pages_by_text` — used as the
    fallback that locates products whose name is baked into a page image, without
    re-opening the PDF.
    """
    needle = _normalize_for_match(product_name)
    if not needle:
        return []
    out: List[int] = []
    for i in sorted(page_texts):
        if needle in _normalize_for_match(page_texts[i]):
            out.append(i)
            if len(out) >= max_pages:
                break
    return out


CROWDED_PAGE_NAMES = 5


def crowded_pages(pdf_path: str, product_names: Iterable[str], document_id: Optional[str] = None,
                  min_names: int = CROWDED_PAGE_NAMES) -> Set[int]:
    """0-indexed pages naming `min_names` or more of the catalogue's products.

    An index, packing or technical table page names every series on it, so the name scan
    resolves it for each of them; rendering and sending it once per series is the cost,
    and the per-series prompt reads one row of a table the deterministic tiers already parse.
    """
    names = sorted({n for n in (_normalize_for_match(x) for x in product_names) if len(n) >= 3})
    if len(names) < min_names or not pdf_path or not os.path.exists(pdf_path):
        return set()
    patterns = [re.compile(r"(?<![A-Z0-9])" + re.escape(n) + r"(?![A-Z0-9])") for n in names]
    cache = _load_cache_page_texts(document_id) if document_id else {}
    out: Set[int] = set()
    doc = pymupdf.open(pdf_path)
    try:
        for i in range(doc.page_count):
            text = _normalize_for_match(doc[i].get_text() or cache.get(i, ""))
            if sum(1 for p in patterns if p.search(text)) >= min_names:
                out.add(i)
    finally:
        doc.close()
    return out


def _find_pdf_pages_by_text(
    pdf_path: str,
    product_name: str,
    max_pages: int = 12,
) -> List[int]:
    """Scan the PDF TEXT LAYER and return 0-indexed page indices whose text
    contains `product_name` (case- and accent-insensitive).
    """
    needle = _normalize_for_match(product_name)
    if not needle:
        return []

    doc = pymupdf.open(pdf_path)
    matches: List[int] = []
    try:
        for i in range(doc.page_count):
            if needle in _normalize_for_match(doc[i].get_text()):
                matches.append(i)
                if len(matches) >= max_pages:
                    break
    finally:
        doc.close()
    return matches


def _resolve_pdf_pages_for_product(
    pdf_path: str,
    product_page_range: List[int],
    product_name: Optional[str] = None,
    document_id: Optional[str] = None,
) -> List[int]:
    """Return 0-indexed PDF page indices where `product_name` actually lives."""
    if not pdf_path or not os.path.exists(pdf_path):
        return []

    doc = pymupdf.open(pdf_path)
    total = doc.page_count
    doc.close()

    # Primary: name-based text scan. Raw PDF text layer FIRST (in-memory, no DB);
    # only on a miss do we pay the layout-cache read — the image-baked-name
    # minority — so born-digital catalogs never touch the layout table here, and
    # the cache read is memoized per document so even an all-image catalog reads
    # it once rather than per product.
    text_matches: List[int] = []
    if product_name:
        text_matches = _find_pdf_pages_by_text(pdf_path, product_name)
        if not text_matches and document_id:
            text_matches = _find_pages_by_name_in_texts(
                _load_cache_page_texts(document_id), product_name,
            )

    # Fallback: numeric conversion from chunk metadata
    numeric_matches: List[int] = sorted({
        int(p) - 1
        for p in (product_page_range or [])
        if isinstance(p, (int, str)) and str(p).isdigit() and 0 <= int(p) - 1 < total
    })

    if text_matches:
        logger.info(
            f"   🗺  spec vision: text scan found '{product_name}' on PDF pages "
            f"{text_matches} (total={total}) — using these"
        )
        return text_matches

    if numeric_matches:
        logger.info(
            f"   🗺  spec vision: text scan empty, falling back to numeric "
            f"input={sorted(product_page_range)} → 0-indexed {numeric_matches} "
            f"(total={total})"
        )
        return numeric_matches

    logger.info(
        f"   🗺  spec vision: no pages resolvable for '{product_name}' "
        f"(input={sorted(product_page_range) if product_page_range else []})"
    )
    return []


def _select_best_spec_result(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multiple page extractions, preferring the most populated.

    Strategy: field-by-field, keep the first non-null/non-empty value seen
    across all pages. This handles catalogs where different fields live on
    different spec pages (e.g. packing on one, icons on another).
    """
    merged: Dict[str, Any] = {}
    for result in results:
        if not isinstance(result, dict):
            continue
        for key, value in result.items():
            # Don't overwrite a real value with null/empty
            existing = merged.get(key)
            if existing in (None, [], "") and value not in (None, [], ""):
                merged[key] = value
            # For lists, merge uniquely
            elif isinstance(existing, list) and isinstance(value, list):
                seen = {repr(x) for x in existing}
                for v in value:
                    if repr(v) not in seen:
                        existing.append(v)
                        seen.add(repr(v))
    return merged


def extract_specs_from_pdf_pages(
    pdf_path: str,
    product_page_range: List[int],
    product_name: Optional[str] = None,
    *,
    job_id: Optional[str] = None,
    product_id: Optional[str] = None,
    document_id: Optional[str] = None,
    model: Optional[str] = None,
    category: Optional[str] = None,
    skip_pages: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Extract a product's specifications from its PDF spec pages.

    Args:
        pdf_path: Path to the source PDF on disk.
        product_page_range: 1-indexed PDF page numbers for this product.
        product_name: REQUIRED in practice — embedded in the prompt so Claude
                      filters multi-product pages down to this product's rows
                      only. Pages whose Claude response has
                      `page_contains_target=false` are dropped entirely.

    Returns:
        Merged spec dict (schema defined by the extraction/product_spec_vision prompt) with
        `_status` ('ok' | 'degraded' | 'failed') and `_page_failures`. Empty only when no
        page could be resolved for the product.
    """
    if not os.path.exists(pdf_path):
        logger.warning(f"product_spec_vision_extractor: PDF not found at {pdf_path}")
        return {"_status": "failed", "_page_failures": [{"page": None, "reason": "pdf_not_found"}]}

    pdf_indices = _resolve_pdf_pages_for_product(
        pdf_path, product_page_range, product_name=product_name,
        document_id=document_id,
    )
    if skip_pages:
        # A crowded page that is one of the product's own pages (a fitting that lists the series it fits) stays.
        own_pages = {int(p) - 1 for p in (product_page_range or []) if str(p).isdigit()}
        kept = [i for i in pdf_indices if i not in skip_pages or i in own_pages]
        if len(kept) < len(pdf_indices):
            logger.info(f"   ⏭  spec vision: {product_name} skips catalogue-wide page(s) "
                        f"{sorted(set(pdf_indices) - set(kept))}")
        pdf_indices = kept
    if not pdf_indices:
        logger.info(f"product_spec_vision_extractor: no valid pages for {product_name}")
        return {}

    pdf_indices = pdf_indices[:8]

    product_aware_prompt = _build_spec_prompt(product_name or "", category)
    logger.info(
        f"📸 product_spec_vision_extractor: {product_name or '?'} "
        f"scanning {len(pdf_indices)} pages {pdf_indices}"
    )

    results: List[Dict[str, Any]] = []
    pages_kept = 0
    pages_dropped_other_product = 0
    pages_attempted = 0
    page_failures: List[Dict[str, Any]] = []

    for idx in pdf_indices:
        # Render directly under the 5 MB Claude limit via PyMuPDF (PNG then
        # JPEG fallback at progressively lower DPI). This bypasses PIL
        # entirely, which previously choked on some high-res Harmony
        # spreads with "cannot identify image file".
        pages_attempted += 1
        image_bytes = _render_page_under_limit(pdf_path, idx)
        if image_bytes is None:
            logger.warning(f"   ⚠️ render page {idx} failed at every DPI/format attempt")
            page_failures.append({"page": idx, "reason": "render_failed"})
            continue

        try:
            data = _call_claude_vision(
                image_bytes,
                prompt=product_aware_prompt,
                job_id=job_id,
                product_id=product_id,
                model=model,
            )
        except Exception as e:
            logger.warning(f"   ⚠️ Claude Vision call failed for page {idx}: {e}")
            page_failures.append({"page": idx, "reason": f"call_failed: {str(e)[:200]}"})
            continue

        if not data:
            page_failures.append({"page": idx, "reason": "no_valid_reply"})
            continue

        # Skip pages that explicitly said they don't contain target product data.
        if data.get("page_contains_target") is False:
            pages_dropped_other_product += 1
            logger.info(
                f"   ⏭  page {idx}: Claude reported no '{product_name}' data, skipping"
            )
            continue

        results.append(data)
        pages_kept += 1

        # Early break: once we have both the icon strip values AND the packing
        # block for the target product, scanning further pages only adds noise.
        has_icons = any(
            data.get(k) not in (None, [], "")
            for k in ("slip_resistance", "pei_rating", "water_absorption_class",
                      "v_rating")
        )
        has_packing = all(
            data.get(k) not in (None, [], "")
            for k in ("pieces_per_box", "m2_per_box", "weight_per_box_kg", "boxes_per_pallet")
        )
        if has_icons and has_packing:
            logger.info(
                f"   ✅ page {idx} has full icon strip + packing for '{product_name}', "
                f"stopping scan"
            )
            break

    status = "ok"
    if page_failures:
        status = "failed" if len(page_failures) >= pages_attempted else "degraded"
        logger.warning(
            f"   ⚠️ product_spec_vision_extractor: {len(page_failures)}/{pages_attempted} "
            f"page(s) failed for '{product_name}' ({status})"
        )

    if not results:
        logger.info(
            f"   ℹ️ product_spec_vision_extractor: no pages matched '{product_name}' "
            f"({pages_dropped_other_product} pages belonged to other products)"
        )
        return {"_status": status, "_page_failures": page_failures} if page_failures else {}

    merged = _select_best_spec_result(results)
    # Strip out the envelope flags before returning — callers don't need them.
    merged.pop("page_contains_target", None)
    merged["_status"] = status
    merged["_page_failures"] = page_failures

    populated = sum(1 for k, v in merged.items() if not k.startswith("_") and v not in (None, [], ""))
    logger.info(
        f"   ✅ product_spec_vision_extractor: {populated}/{len(merged)} fields populated "
        f"from {pages_kept} page(s) ({pages_dropped_other_product} other-product pages dropped)"
    )
    return merged


#: Keys the explicit mapping below already places (or that are envelope/audit keys).
_EXPLICITLY_MAPPED = frozenset({
    "finish", "body_type", "thickness_mm", "patterns",
    "slip_resistance", "pei_rating", "water_absorption_class", "water_absorption_pct",
    "fire_rating", "frost_resistance", "installation_method", "joint_width_mm",
    "pieces_per_box", "m2_per_box", "weight_per_box_kg",
    "boxes_per_pallet", "m2_per_pallet", "weight_per_pallet_kg",
    "packaging_per_variant", "grout_recommendations", "variants", "certifications",
    "dimensions_cm", "dimensions_inch", "page_contains_target",
})


def map_vision_specs_to_product_metadata(
    specs: Dict[str, Any],
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """Transform the flat vision result into the nested product.metadata shape.

    Keys outside the explicit mapping go through the field registry: a key that resolves
    to a field applying to `category` lands under its registry name in its registry
    section; anything else is kept, flagged, under `unregistered_spec_fields`.
    """
    out: Dict[str, Any] = {}

    # Material properties
    mp = {}
    if specs.get("finish"):           mp["finish"] = specs["finish"]
    if specs.get("body_type"):        mp["body_type"] = specs["body_type"]
    if specs.get("thickness_mm") is not None:
        mp["thickness_mm"] = specs["thickness_mm"]
    if specs.get("patterns"):         mp["pattern"] = specs["patterns"]
    if mp:
        out["material_properties"] = mp

    # Performance (the spec icon block)
    perf = {}
    for k in ("slip_resistance", "pei_rating", "water_absorption_class",
              "water_absorption_pct", "fire_rating", "frost_resistance"):
        if specs.get(k) not in (None, [], ""):
            perf[k] = specs[k]
    if perf:
        out["performance"] = perf

    # Application
    app = {}
    if specs.get("installation_method"):   app["installation_method"] = specs["installation_method"]
    if specs.get("joint_width_mm") is not None:
        app["joint_width_mm"] = specs["joint_width_mm"]
    if app:
        out["application"] = app

    # Packaging — scalar (per product) fields
    pkg = {}
    for k in ("pieces_per_box", "m2_per_box", "weight_per_box_kg",
              "boxes_per_pallet", "m2_per_pallet", "weight_per_pallet_kg"):
        if specs.get(k) is not None:
            pkg[k] = specs[k]
    # Per-variant packaging rows (when the catalog's packing table lists
    # different pcs/box or weight per format). UI renders as a table.
    per_variant = specs.get("packaging_per_variant")
    if isinstance(per_variant, list) and per_variant:
        cleaned = [row for row in per_variant if isinstance(row, dict) and any(
            row.get(k) not in (None, "", []) for k in row.keys()
        )]
        if cleaned:
            pkg["per_variant"] = cleaned
    if pkg:
        out["packaging"] = pkg

    # Commercial — grout recommendations have their own shape
    commercial = {}
    if specs.get("grout_recommendations"):
        commercial["grout_color_codes"] = {"details": specs["grout_recommendations"]}
    if specs.get("variants"):
        commercial["vision_variants"] = specs["variants"]
    if commercial:
        out["commercial"] = commercial

    # Compliance
    compl = {}
    if specs.get("certifications"):
        compl["certifications"] = specs["certifications"]
    if compl:
        out["compliance"] = compl

    # Dimensions — if vision got them, promote to top-level (pair with existing)
    if specs.get("dimensions_cm"):
        out["dimensions_cm_from_vision"] = specs["dimensions_cm"]
    if specs.get("dimensions_inch"):
        out["dimensions_inch_from_vision"] = specs["dimensions_inch"]

    category_key = None
    if category and field_registry.is_loaded:
        category_key = field_registry.resolve_category(category)
    for key, value in specs.items():
        if key in _EXPLICITLY_MAPPED or key.startswith("_") or value in (None, [], "", {}):
            continue
        spec = None
        if field_registry.is_loaded:
            hit = field_registry.resolve_field(key, category_key)
            spec = field_registry.spec_for(hit[0]) if hit else None
            if spec is not None and hit[1] != 1.0:
                value = scale_value(value, hit[1])
                spec = spec if value is not None else None
        if spec is not None and (category_key is None or spec.applies_to(category_key)):
            out.setdefault(spec.section or "other", {}).setdefault(spec.name, value)
        else:
            out.setdefault("unregistered_spec_fields", {})[key] = value

    return out
