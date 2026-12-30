"""Stage 1: Document-level structural pass (PaddleOCR-VL, physical-page-aware)."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf
from PIL import Image

from app.services.pdf.table_reader import reads_per_document, reread_flagged_tables
from app.services.pdf.table_repair import verify_ocr_tables
from app.services.pdf.text_layer_extractor import (
    LAYOUT_PROCESSING_VERSIONS,
    MAX_LOST_NUMBER_SHARE,
    MIN_NUMBERS_FOR_STRUCTURE_CHECK,
    OCR_VERSION,
    ROUTE_OCR,
    ROUTE_OCR_WITH_REFERENCE,
    ROUTE_TEXT_LAYER,
    TEXT_LAYER_VERSION,
    RouteDecision,
    assess_text_layer,
    elements_from_content,
    extract_page_content,
    extract_tables,
    lost_number_share,
    route_page,
)

_REPAIR_CALLS_PER_DOCUMENT = 40


# Single canonical stage name surfaced to the UI through
# background_jobs.stage_history. Keep stable so the frontend can match.
STAGE_NAME = "stage_1_5_layout_precompute"

# Cache statuses that mean "the OCR pass returned a verdict for this page".
_OCR_PRODUCTIVE_STATUSES = frozenset({"success", "paddleocr_no_text", "empty_page"})


class LayoutPrecomputeFatalError(RuntimeError):
    """Raised when the structural pass hits a condition that must ABORT the job
    (endpoint misconfigured, or circuit-breaker tripped with zero successes) —
    as opposed to a best-effort/transient failure the orchestrator may swallow
    to fall back to PyMuPDF text. The orchestrator re-raises this specific type
    so a genuinely dead/misconfigured PaddleOCR endpoint fails the job instead of
    silently processing the whole catalog on inferior text (SPN-3)."""


def _emit_stage_event(
    supabase: Any,
    job_id: Optional[str],
    status: str,
    data: Dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Append a Stage 1.5 event to background_jobs.stage_history.

    Audit fix #23: previously a single failed RPC silently lost the event.
    Now retries once before logging at ERROR. Still never propagates —
    observability must not break the pipeline — but the retry catches
    transient network blips and the ERROR level surfaces persistent issues.
    """
    if not job_id:
        return
    payload = {
        "p_job_id": job_id,
        "p_event": {
            "stage": STAGE_NAME,
            "status": status,
            "completed_at": datetime.utcnow().isoformat(),
            "data": data,
            "source": "stage_1_5_layout_precompute",
        },
    }
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            supabase.client.rpc("append_stage_history", payload).execute()
            return
        except Exception as hist_err:
            last_err = hist_err
    logger.error(
        f"❌ [STAGE 1.5] stage_history append failed twice for {job_id} "
        f"(audit-log gap): {last_err}"
    )


# Render DPI for the PaddleOCR structural pass. 250 keeps small typography
# legible while capping per-page memory at ~3-5 MB for letter-sized sheets.
LAYOUT_RENDER_DPI = 250

# Default OCR prompt for Stage 1.5; named explicitly here so the per-page
# call site doesn't have to know about prompt internals.
DEFAULT_OCR_PROMPT_FOR_STAGE_1_5 = (
    "Extract all text from this image. Return a JSON array where each entry is "
    '{"text": <fragment>, "x": <int>, "y": <int>, "w": <int>, "h": <int>}. '
    "Output JSON only - no commentary, no markdown."
)

# pdf-points → pixel scale for the render DPI above. pymupdf uses 72 dpi
# baseline. PDF_POINTS_TO_PIXEL_ZOOM = LAYOUT_RENDER_DPI / 72.
PDF_POINTS_TO_PIXEL_ZOOM = LAYOUT_RENDER_DPI / 72.0


def _clip_rect_for_position(page: "pymupdf.Page", position: str) -> Optional["pymupdf.Rect"]:
    """Return the pymupdf.Rect to clip to for a physical page's `position`.

    `position` values come from `PDFLayoutAnalysis.physical_to_pdf_map`:
        single / full → full page (no clip)
        left          → left half of a spread
        right         → right half of a spread

    Anything else returns None (caller falls back to full page).
    """
    if position in ("left", "right"):
        rect = page.rect
        mid_x = rect.width / 2.0
        if position == "left":
            return pymupdf.Rect(0, 0, mid_x, rect.height)
        return pymupdf.Rect(mid_x, 0, rect.width, rect.height)
    # single / full / unknown → full page; caller passes None to skip clip.
    return None


def _render_physical_page(
    doc: "pymupdf.Document",
    pdf_idx: int,
    position: str,
) -> Tuple[Image.Image, "pymupdf.Rect"]:
    """Render the half-page (or full sheet) for one physical page.

    Returns the PIL image AND the pymupdf.Rect that bounded the render
    in pdf-point space. The rect is needed by `_pymupdf_spans_in_clip`
    to scope text-extraction to the same area.
    """
    page = doc[pdf_idx]
    clip = _clip_rect_for_position(page, position)
    matrix = pymupdf.Matrix(PDF_POINTS_TO_PIXEL_ZOOM, PDF_POINTS_TO_PIXEL_ZOOM)
    if clip is not None:
        pix = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        bound_rect = clip
    else:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        bound_rect = page.rect

    img = Image.open(io.BytesIO(pix.tobytes("png")))
    pix = None  # free C-side buffer immediately
    return img, bound_rect


def _rendered_page_is_blank(image: "Image.Image") -> bool:
    """True when the RENDER itself carries no ink — a genuinely empty page."""
    try:
        lo, hi = image.convert("L").getextrema()
        return lo == hi
    except Exception:
        # Never let a blankness heuristic decide a page is done. If we cannot tell,
        # assume there is content, which routes to the retryable marker.
        return False


def _pymupdf_spans_in_clip(
    page: "pymupdf.Page",
    clip: Optional["pymupdf.Rect"],
) -> List[Dict[str, Any]]:
    """Extract PyMuPDF spans intersecting `clip`, in pixel-space bboxes.

    Spans go through the same coordinate scaling as the rendered image
    (PDF_POINTS_TO_PIXEL_ZOOM) so they line up with the layout regions, which
    are reported in pixel coordinates. For spread layouts we also
    translate x by -clip.x0 so each half-page span is in the half's own
    coordinate frame (matching the rendered image's origin).
    """
    spans: List[Dict[str, Any]] = []
    text_dict = page.get_text("dict")  # blocks → lines → spans
    x_offset = clip.x0 if clip is not None else 0.0
    y_offset = clip.y0 if clip is not None else 0.0

    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                bbox = span.get("bbox")
                text = (span.get("text") or "").strip()
                if not text or not bbox or len(bbox) < 4:
                    continue
                sx0, sy0, sx1, sy1 = bbox
                # Skip spans entirely outside the clip
                if clip is not None:
                    if sx1 < clip.x0 or sx0 > clip.x1 or sy1 < clip.y0 or sy0 > clip.y1:
                        continue
                spans.append({
                    "text": text,
                    "x": int((sx0 - x_offset) * PDF_POINTS_TO_PIXEL_ZOOM),
                    "y": int((sy0 - y_offset) * PDF_POINTS_TO_PIXEL_ZOOM),
                    "w": int(max(1, sx1 - sx0) * PDF_POINTS_TO_PIXEL_ZOOM),
                    "h": int(max(1, sy1 - sy0) * PDF_POINTS_TO_PIXEL_ZOOM),
                })
    return spans


def _text_layer_enabled() -> bool:
    return os.environ.get("STAGE_1_5_TEXT_LAYER", "1") != "0"


def _table_repair_enabled() -> bool:
    return _text_layer_enabled() and os.environ.get("STAGE_1_5_TABLE_REPAIR", "1") != "0"


def _plan_page(
    doc: "pymupdf.Document", physical_page: int, pdf_idx: int, position: str,
) -> Tuple[Any, Dict[str, Any], Optional["pymupdf.Rect"], Optional[List[Dict[str, Any]]]]:
    page = doc[pdf_idx]
    clip = _clip_rect_for_position(page, position)
    if page.rotation:
        return RouteDecision(ROUTE_OCR, ["rotated_page"], {"rotation": page.rotation}), {"words": []}, clip, None
    content = extract_page_content(page, clip, include_tables=False)
    verdict = assess_text_layer(content["words"], content["image_coverage"])
    if verdict.usable:
        content["tables"], content["table_error"] = extract_tables(page, clip)
    decision = route_page(
        verdict, content["words"], [tuple(t["bbox"]) for t in content["tables"]],
        content["blocks"], content["page_width"], content["largest_image"],
    )
    if content.get("table_error"):
        decision.stats["table_error"] = content["table_error"]
    elements = None
    if decision.route == ROUTE_TEXT_LAYER:
        origin = (clip.x0, clip.y0) if clip is not None else (0.0, 0.0)
        elements = elements_from_content(content, physical_page, PDF_POINTS_TO_PIXEL_ZOOM, origin)
        share, total = lost_number_share(content["words"], elements)
        decision.stats["lost_number_share"] = round(share, 4)
        if total >= MIN_NUMBERS_FOR_STRUCTURE_CHECK and share > MAX_LOST_NUMBER_SHARE:
            decision = RouteDecision(ROUTE_OCR_WITH_REFERENCE, ["elements_lost_numbers"], decision.stats)
            elements = None
    return decision, content, clip, elements


async def precompute_document_layout(
    document_id: str,
    pdf_path: str,
    supabase: Any,
    logger: logging.Logger,
    total_physical_pages_hint: Optional[int] = None,
    job_id: Optional[str] = None,
    only_physical_pages: Optional[List[int]] = None,
    tracker: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the PaddleOCR structural pass for every uncached physical page; persist.

    Args:
        document_id: documents.id (FK target of document_layout_analysis)
        pdf_path: local path to the page-numbered PDF (Stage 0 output)
        supabase: supabase client (writer)
        logger: scoped logger
        total_physical_pages_hint: optional override; otherwise derived
            from `analyze_pdf_layout(pdf_path).total_physical_pages`.
        job_id: when provided, emits `stage_1_5_layout_precompute` events
            (started / completed / failed) to `background_jobs.stage_history`
            so the async-job UI can render Stage 1.5 progress directly from
            the job row. No-op without job_id (e.g. ad-hoc backfills).

    Returns:
        Dict with keys: pages_total, pages_cached_already, pages_processed,
        pages_persisted, extraction_paths (counter dict).
    """
    started_at = time.time()
    summary: Dict[str, Any] = {
        "pages_total": 0,
        "pages_cached_already": 0,
        "pages_processed": 0,
        "pages_persisted": 0,
        "extraction_paths": {},
    }

    # 1. Layout analysis tells us the physical→PDF mapping. This is the
    #    ONLY way Stage 1.5 stays compatible with downstream consumers
    #    that key everything by physical page number.
    try:
        from app.utils.pdf_to_images import analyze_pdf_layout
        layout = await asyncio.to_thread(analyze_pdf_layout, pdf_path)
    except Exception as e:
        logger.error(f"   ❌ [STAGE 1.5] analyze_pdf_layout failed: {e}")
        _emit_stage_event(
            supabase, job_id, "failed",
            {**summary, "error": f"analyze_pdf_layout failed: {e}",
             "duration_ms": int((time.time() - started_at) * 1000)},
            logger,
        )
        # RAISE, don't return. The layout map is the physical→PDF page mapping every
        # downstream consumer keys on; without it the structural pass cannot run at
        # all. The orchestrator re-raises only LayoutPrecomputeFatalError, so a plain
        # `return summary` here was indistinguishable from success — the whole
        # structural backbone got skipped and the job completed green on PyMuPDF
        # text. "The pass cannot run" is fatal; "a page failed" is not.
        raise LayoutPrecomputeFatalError(f"analyze_pdf_layout failed: {e}") from e

    physical_to_pdf = dict(layout.physical_to_pdf_map or {})
    total_physical = (
        total_physical_pages_hint
        or getattr(layout, "total_physical_pages", 0)
        or len(physical_to_pdf)
    )
    summary["pages_total"] = total_physical
    if total_physical <= 0 or not physical_to_pdf:
        logger.info("⏭️  [STAGE 1.5] No physical pages to process")
        _emit_stage_event(
            supabase, job_id, "completed",
            {**summary, "skipped_reason": "no_physical_pages",
             "duration_ms": int((time.time() - started_at) * 1000)},
            logger,
        )
        return summary

    # 2. Resume-safe: skip pages already in cache EXCEPT for transient-failure
    # rows that should retry on next run. The audit fix #6 originally
    # excluded only `ocr_failed`; `page_failed` (outer-exception path,
    # written at line ~478 below) was documented as "will be retried" but
    # the resume-skip filter never excluded it, so any transient render /
    # structural-pass error permanently skipped that page.
    _RETRY_CACHE_STATUSES = {"ocr_failed", "page_failed"}
    existing_pages: Set[int] = set()
    try:
        resp = (
            supabase.client.table("document_layout_analysis")
            .select("page_number, analysis_metadata")
            .eq("document_id", document_id)
            .execute()
        )
        for row in (resp.data or []):
            meta = row.get("analysis_metadata") or {}
            if meta.get("cache_status") in _RETRY_CACHE_STATUSES:
                # Allow retry on next run.
                continue
            existing_pages.add(row["page_number"])
    except Exception as e:
        logger.warning(f"   ⚠️ [STAGE 1.5] cache-existence query failed: {e}")

    summary["pages_cached_already"] = len(existing_pages)

    # Optional per-product scoping (test-mode): when caller provides
    # `only_physical_pages`, restrict the work to those pages instead of
    # the full document range. Used by `test_single_product=True` to skip
    # ~5-6 min of full-document precompute on 140-page catalogs (job
    # 051e1dda). The full-document path remains the default for normal runs.
    if only_physical_pages:
        candidate_pages = sorted(set(only_physical_pages) & set(physical_to_pdf.keys()))
        logger.info(
            f"🧪 [STAGE 1.5] Page-range scoping: limiting to {len(candidate_pages)} "
            f"of {total_physical} pages (caller passed only_physical_pages)"
        )
    else:
        candidate_pages = list(range(1, total_physical + 1))

    pages_to_process = sorted(
        p for p in candidate_pages
        if p not in existing_pages and p in physical_to_pdf
    )

    # Emit `started` once we know the workload (pages_total + already-cached
    # split). This is the single moment between Stage 0 and Stage 2 the UI
    # needs to surface — earlier than this we don't know the work, later
    # the user can't tell that Stage 1.5 is the active stage.
    _emit_stage_event(
        supabase, job_id, "in_progress",
        {**summary, "pages_to_process": len(pages_to_process)},
        logger,
    )

    if not pages_to_process:
        logger.info(
            f"♻️ [STAGE 1.5] All {total_physical} physical pages already cached — skipping"
        )
        _emit_stage_event(
            supabase, job_id, "completed",
            {**summary, "skipped_reason": "all_cached",
             "duration_ms": int((time.time() - started_at) * 1000)},
            logger,
        )
        return summary

    logger.info(
        f"📐 [STAGE 1.5] Precomputing layout for {len(pages_to_process)} physical page(s); "
        f"{len(existing_pages)} already cached, {total_physical} total"
    )

    # 3. Resolve the PaddleOCR structural-pass manager once, then iterate physical
    #    pages serially. Serial iteration keeps memory flat (one rendered image
    #    at a time). PaddleOCR returns layout regions + OCR text + figure boxes in a
    #    single call, so there is no separate detector, OCR fallback, or merge.
    from app.services.embeddings.endpoint_registry import endpoint_registry
    from app.services.pdf.paddleocr_pipeline import regions_to_layout_elements
    from app.services.pdf.paddleocr_endpoint_manager import (
        PaddleOCRResponseError,
        PaddleOCRConfigError,
    )

    paddleocr_manager = endpoint_registry.get_paddleocr_manager()
    if paddleocr_manager is None:
        logger.error("   ❌ [STAGE 1.5] PaddleOCR manager unavailable — cannot precompute layout")
        _emit_stage_event(
            supabase, job_id, "failed",
            {**summary, "error": "paddleocr_manager_unavailable",
             "duration_ms": int((time.time() - started_at) * 1000)},
            logger,
        )
        # Same reasoning as the analyze_pdf_layout path above: with no manager there
        # is no structural pass at all, which is a fatal precondition rather than a
        # per-page failure. Returning here emitted a `failed` event that nothing
        # acted on and let the job finish green.
        raise LayoutPrecomputeFatalError("PaddleOCR manager unavailable")

    extraction_paths: Dict[str, int] = {
        "paddleocr": 0,
        "paddleocr_no_text": 0,
        "text_layer": 0,
        "none": 0,
    }
    repair_budget: Dict[str, int] = {"left": _REPAIR_CALLS_PER_DOCUMENT}
    claude_budget: Dict[str, int] = {"left": reads_per_document()}
    table_report: Dict[str, int] = {"checked": 0, "complete": 0, "suspect": 0, "truncated": 0, "recovered": 0, "repair_attempts": 0,
                                    "claude_reads": 0, "claude_adopted": 0, "claude_failed": 0, "claude_skipped_budget": 0}
    persisted = 0

    # Circuit breaker: if the first pages all fail with HTTP/endpoint errors, the
    # endpoint is down/misconfigured — abort the whole job instead of grinding
    # every page × retries against a dead endpoint (that was the request-flood).
    CIRCUIT_BREAKER_THRESHOLD = 3

    # ── Bounded-parallel page processing (perf: was strictly serial). ──────────
    # pymupdf is NOT thread-safe across one handle, so each task opens its OWN
    # lightweight handle for just its render. Concurrency is bounded by chunk
    # size (caps concurrent renders → flat-ish memory) and matches Modal's
    # autoscale ceiling so PaddleOCR serves the fan-out.
    import os as _os_s15
    PARALLELISM = max(1, int(_os_s15.environ.get("STAGE_1_5_CONCURRENCY", "6")))
    # `persisted` counts ROWS WRITTEN; `ocr_ok` counts pages the OCR pass actually
    # produced a verdict for. They are not the same number, and conflating them is
    # what made the circuit breaker below unable to fire: a failed page is
    # DELIBERATELY upserted with cache_status="ocr_failed" (so it can be retried),
    # so `persisted` is >= 1 from the first page even with the endpoint completely
    # down. The breaker's `persisted == 0` condition was therefore false always.
    _state = {"persisted": 0, "ocr_ok": 0, "http_failures": 0, "config_error": None}
    _state_lock = asyncio.Lock()

    async def _process_one_page(physical_page: int) -> None:
        pdf_idx, position = physical_to_pdf[physical_page]
        extraction_path = "none"
        layout_elements_payload: List[Dict[str, Any]] = []
        cache_status = "empty_page"
        processing_version = OCR_VERSION
        page_notes: Dict[str, Any] = {}
        page_tables: Dict[str, int] = {}
        page_doc = None
        try:
            page_doc = await asyncio.to_thread(pymupdf.open, pdf_path)
            reference: Optional[Dict[str, Any]] = None
            use_text_layer = False
            if _text_layer_enabled():
                try:
                    decision, content, clip, planned = await asyncio.to_thread(
                        _plan_page, page_doc, physical_page, pdf_idx, position
                    )
                except Exception as plan_err:
                    decision = None
                    page_notes["route"] = "ocr"
                    page_notes["route_error"] = f"{type(plan_err).__name__}: {plan_err}"
                if decision is not None:
                    page_notes["route"] = decision.route
                    page_notes["route_reasons"] = decision.reasons
                    page_notes["text_layer_stats"] = decision.stats
                    origin = (clip.x0, clip.y0) if clip is not None else (0.0, 0.0)
                    if decision.route == ROUTE_TEXT_LAYER and planned is not None:
                        use_text_layer = True
                        layout_elements_payload = planned
                        has_text = any((el.get("text_content") or "").strip() for el in layout_elements_payload)
                        cache_status = "success" if has_text else "empty_page"
                        extraction_path = "text_layer" if has_text else "none"
                        processing_version = TEXT_LAYER_VERSION
                    elif decision.route == ROUTE_OCR_WITH_REFERENCE:
                        reference = {"words": content["words"], "origin": origin}
            if not use_text_layer:
                image, _bound_rect = await asyncio.to_thread(
                    _render_physical_page, page_doc, pdf_idx, position
                )
                page_w_px, page_h_px = image.size
                try:
                    paddle_result = await asyncio.to_thread(
                        paddleocr_manager.run_structural_pass,
                        image, "stage_1_5_layout_precompute",
                        physical_page, job_id, document_id,
                    )
                    regions = paddle_result.get("regions") or []
                    layout_elements_payload = regions_to_layout_elements(
                        regions, page_w_px, page_h_px, physical_page
                    )
                    if layout_elements_payload:
                        has_text = any(
                            (el.get("text_content") or "").strip()
                            for el in layout_elements_payload
                        )
                        cache_status = "success" if has_text else "paddleocr_no_text"
                        extraction_path = "paddleocr" if has_text else "paddleocr_no_text"
                        try:
                            page_tables = await asyncio.to_thread(
                                verify_ocr_tables, paddleocr_manager, image,
                                layout_elements_payload, reference,
                                physical_page, job_id, document_id,
                                PDF_POINTS_TO_PIXEL_ZOOM, _table_repair_enabled(), repair_budget,
                            ) if _text_layer_enabled() else {}
                            if _table_repair_enabled():
                                page_tables.update(await reread_flagged_tables(
                                    image, layout_elements_payload, reference,
                                    PDF_POINTS_TO_PIXEL_ZOOM, job_id, claude_budget,
                                ))
                        except Exception as verify_err:
                            page_tables = {"error": f"{type(verify_err).__name__}: {verify_err}"}
                            logger.warning(
                                f"   ⚠️ [STAGE 1.5] table verification failed on physical "
                                f"page {physical_page}: {verify_err}"
                            )
                    else:
                        # Zero regions. Only call it an empty page if the RENDER is
                        # blank; otherwise the VLM returned nothing for a page that
                        # visibly has content, which is a failure and must stay
                        # retryable. "empty_page" is terminal (not in
                        # _RETRY_CACHE_STATUSES), so getting this wrong permanently
                        # stores a dense page as blank.
                        if _rendered_page_is_blank(image):
                            cache_status = "empty_page"
                            extraction_path = "none"
                        else:
                            cache_status = "ocr_failed"
                            extraction_path = "none"
                            async with _state_lock:
                                _state["http_failures"] += 1
                            logger.warning(
                                f"   ⚠️ [STAGE 1.5] physical page {physical_page} rendered "
                                f"with content but PaddleOCR returned 0 regions — marking "
                                f"retryable (was silently cached as blank)"
                            )
                except PaddleOCRConfigError as cfg_err:
                    cache_status = "ocr_failed"
                    async with _state_lock:
                        _state["config_error"] = cfg_err
                except PaddleOCRResponseError as sre:
                    cache_status = "ocr_failed"
                    async with _state_lock:
                        _state["http_failures"] += 1
                    logger.warning(
                        f"   ⚠️ [STAGE 1.5] PaddleOCR exhausted retries on physical "
                        f"page {physical_page}: {sre}"
                    )
                except Exception as se:
                    cache_status = "ocr_failed"
                    async with _state_lock:
                        _state["http_failures"] += 1
                    logger.warning(
                        f"   ⚠️ [STAGE 1.5] PaddleOCR HTTP/endpoint error on physical "
                        f"page {physical_page}: {se}"
                    )
                try:
                    image.close()
                except Exception:
                    pass
        except Exception as e:
            cache_status = "page_failed"
            logger.warning(f"   ⚠️ [STAGE 1.5] page {physical_page} failed: {e}")
        finally:
            if page_doc is not None:
                try:
                    page_doc.close()
                except Exception:
                    pass

        # S1-3: the top-level `reading_order` column was a parallel copy of data
        # already in layout_elements[].reading_order and NO consumer read it (every
        # reader sorts on the per-element field). Dropped the redundant write; the
        # column is nullable with a '[]' default.
        payload = {
            "document_id": document_id,
            "page_number": physical_page,
            "layout_elements": layout_elements_payload,
            "structure_confidence": 0.85,
            "processing_version": processing_version,
            "analysis_metadata": {
                "stage_1_5": True,
                "extraction_path": extraction_path,
                "cache_status": cache_status,
                "pdf_idx": pdf_idx,
                "position": position,
                "region_count": len(layout_elements_payload),
                "has_text_content": any(
                    (el.get("text_content") or "").strip()
                    for el in layout_elements_payload
                ),
                **page_notes,
                "table_checks": page_tables,
                "needs_review": bool(
                    page_tables.get("suspect") or page_tables.get("truncated") or page_tables.get("error")
                    or any(
                        (el.get("metadata") or {}).get("needs_review")
                        for el in layout_elements_payload
                    )
                ),
            },
        }
        try:
            await asyncio.to_thread(
                lambda: supabase.client.table("document_layout_analysis")
                    .upsert(payload, on_conflict="document_id,page_number")
                    .execute()
            )
            async with _state_lock:
                _state["persisted"] += 1
                # Only a page the OCR pass returned a real verdict for counts as
                # evidence the endpoint is alive. "ocr_failed" / "page_failed" rows
                # are written precisely so they can be retried — they are the
                # opposite of a success and must never keep the breaker open.
                if cache_status in _OCR_PRODUCTIVE_STATUSES and extraction_path != "text_layer":
                    _state["ocr_ok"] += 1
                extraction_paths[extraction_path] = (
                    extraction_paths.get(extraction_path, 0) + 1
                )
                for key in table_report:
                    table_report[key] += int(page_tables.get(key, 0) or 0)
        except Exception as e:
            logger.warning(
                f"   ⚠️ [STAGE 1.5] cache write failed for physical "
                f"page {physical_page}: {e}"
            )

    # Register this stage as a long-running op so the auto-recovery cron's
    # stuck-job detector doesn't false-positive on large catalogs. Layout
    # precompute on 200+ page documents routinely runs past the default
    # stuck-threshold (5 min) — without this flag the cron would re-dispatch
    # the job mid-stage and Stage 1.5 would start over from the resume point.
    # Budget: 30s/page (worst case with PaddleOCR retries), floor 300s.
    _slow_op_key = f'stage_1_5_layout_precompute:{len(pages_to_process)}_pages'
    _slow_op_budget = max(300, len(pages_to_process) * 30)
    _stage_1_5_slow_op_set = False
    if tracker is not None:
        try:
            await tracker.set_slow_operation(
                operation=_slow_op_key,
                expected_max_seconds=_slow_op_budget,
            )
            _stage_1_5_slow_op_set = True
        except Exception as _slow_err:
            logger.debug(f"   tracker.set_slow_operation failed (non-fatal): {_slow_err}")
    elif job_id:
        try:
            slow_op_payload = {
                'current_slow_operation': {
                    'operation': _slow_op_key,
                    'started_at': datetime.utcnow().isoformat(),
                    'expected_max_seconds': _slow_op_budget,
                },
                'updated_at': datetime.utcnow().isoformat(),
            }
            # supabase-py is sync; run the update in a thread so we don't block
            # the event loop while the PaddleOCR fan-out runs.
            await asyncio.to_thread(
                lambda: supabase.client.table('background_jobs')
                    .update(slow_op_payload)
                    .eq('id', job_id)
                    .execute()
            )
            _stage_1_5_slow_op_set = True
        except Exception as _slow_err:
            logger.debug(f"   set_slow_operation (fallback) failed (non-fatal): {_slow_err}")

    # The push sits here, immediately before the try whose `finally` clears it, so
    # there is no window in which the marker can leak. Audit #12: it used to run
    # ~190 lines earlier, before the PaddleOCR manager was resolved — and that
    # resolution raises LayoutPrecomputeFatalError when the manager is
    # unavailable, leaving the marker set on a dead job.
    try:
        # STREAMING fan-out (not chunk-barriered). Bound concurrency with a
        # semaphore so exactly PARALLELISM pages are in flight AT ALL TIMES: as
        # one finishes the next starts immediately. The previous
        # gather-per-chunk-of-PARALLELISM made every chunk wait for its SLOWEST
        # page (dense pages take 15s vs ~2s sparse), which collapsed throughput
        # back toward serial and let Modal scale its GPUs down between chunks.
        _sem = asyncio.Semaphore(PARALLELISM)
        _abort = asyncio.Event()

        async def _bounded(physical_page: int) -> None:
            if _abort.is_set():
                return
            async with _sem:
                if _abort.is_set():
                    return
                await _process_one_page(physical_page)
                # Latch abort on a fatal endpoint condition so no NEW pages enter;
                # in-flight pages drain, then we re-raise below.
                if _state["config_error"] is not None:
                    _abort.set()
                elif (
                    _state["http_failures"] >= CIRCUIT_BREAKER_THRESHOLD
                    and _state["ocr_ok"] == 0
                ):
                    _abort.set()

        await asyncio.gather(*[_bounded(_p) for _p in pages_to_process])

        if _state["config_error"] is not None:
            _cfg = _state["config_error"]
            logger.error(
                f"   ❌ [STAGE 1.5] PaddleOCR endpoint misconfigured — aborting job: {_cfg}"
            )
            _emit_stage_event(
                supabase, job_id, "failed",
                {**summary, "error": f"paddleocr_config_error: {_cfg}",
                 "duration_ms": int((time.time() - started_at) * 1000)},
                logger,
            )
            raise LayoutPrecomputeFatalError(f"PaddleOCR endpoint misconfigured: {_cfg}")
        if _state["http_failures"] >= CIRCUIT_BREAKER_THRESHOLD and _state["ocr_ok"] == 0:
            _msg = (
                f"PaddleOCR endpoint failed {_state['http_failures']} pages with zero "
                f"successes — aborting job (endpoint down/too slow)."
            )
            logger.error(f"   ❌ [STAGE 1.5] {_msg}")
            _emit_stage_event(
                supabase, job_id, "failed",
                {**summary, "error": f"paddleocr_circuit_breaker: {_msg}",
                 "duration_ms": int((time.time() - started_at) * 1000)},
                logger,
            )
            raise LayoutPrecomputeFatalError(_msg)
    finally:
        # Always clear the slow-op marker once Stage 1.5 finishes — even on
        # exception — so the next stage can set its own marker without colliding.
        if _stage_1_5_slow_op_set:
            if tracker is not None:
                try:
                    await tracker.clear_slow_operation(operation=_slow_op_key)
                except Exception as _clear_err:
                    logger.debug(f"   tracker.clear_slow_operation failed (non-fatal): {_clear_err}")
            elif job_id:
                try:
                    await asyncio.to_thread(
                        lambda: supabase.client.table('background_jobs')
                            .update({
                                'current_slow_operation': None,
                                'updated_at': datetime.utcnow().isoformat(),
                            })
                            .eq('id', job_id)
                            .execute()
                    )
                except Exception as _clear_err:
                    logger.debug(f"   clear_slow_operation (fallback) failed (non-fatal): {_clear_err}")

    persisted = _state["persisted"]
    ocr_ok = _state["ocr_ok"]

    summary["pages_processed"] = len(pages_to_process)
    summary["pages_persisted"] = persisted
    # The number that actually says whether this stage did its job. `pages_persisted`
    # counts rows and reads 140/140 even when every page failed, which is how a fully
    # dead endpoint used to produce a reassuring "✅ Cached 140/140" line.
    summary["pages_ocr_ok"] = ocr_ok
    summary["extraction_paths"] = extraction_paths
    summary["table_checks"] = table_report

    if ocr_ok + extraction_paths.get("text_layer", 0) < persisted:
        logger.warning(
            f"⚠️ [STAGE 1.5] Cached {persisted}/{len(pages_to_process)} rows but only "
            f"{ocr_ok} carry OCR output — {persisted - ocr_ok} page(s) stored a retry "
            f"marker. Extraction paths: {extraction_paths}"
        )
    else:
        logger.info(
            f"✅ [STAGE 1.5] Cached {persisted}/{len(pages_to_process)} pages — "
            f"extraction paths: {extraction_paths}"
        )
    # A stage that persisted NOTHING has not completed, whatever the loop thought.
    # Every `document_layout_analysis` upsert failure is swallowed per-page (it is
    # logged as a warning so one bad page cannot kill a 200-page catalog), so a
    # total write failure — bad credentials, table gone, schema drift — used to
    # arrive here with persisted == 0 and emit `completed` anyway.
    if pages_to_process and persisted == 0:
        _msg = (
            f"Stage 1.5 persisted 0 of {len(pages_to_process)} pages to "
            f"document_layout_analysis — every cache write failed"
        )
        logger.error(f"   ❌ [STAGE 1.5] {_msg}")
        _emit_stage_event(
            supabase, job_id, "failed",
            {**summary, "error": "layout_persisted_zero",
             "duration_ms": int((time.time() - started_at) * 1000)},
            logger,
        )
        raise LayoutPrecomputeFatalError(_msg)

    _emit_stage_event(
        supabase, job_id, "completed",
        {**summary, "duration_ms": int((time.time() - started_at) * 1000)},
        logger,
    )
    return summary


def page_text_from_layout_regions(regions: List[Dict[str, Any]]) -> str:
    """Join one page's cached layout regions into reading-order plain text.

    Operates on an already-loaded ``layout_elements`` list (the per-page value of
    ``layout_regions_by_page``) so callers that already hold the cache don't
    re-query the DB. This is the canonical PaddleOCR-VL text the VLM produced for
    the page — present even for image-only / scanned pages whose PDF text layer is
    empty. Returns ``""`` when no region carries ``text_content``.
    """
    if not regions:
        return ""
    ordered = sorted(
        (e for e in regions if (e.get("text_content") or "").strip()),
        key=lambda e: (
            e.get("reading_order") if e.get("reading_order") is not None else 1_000_000
        ),
    )
    return "\n".join((e.get("text_content") or "").strip() for e in ordered).strip()


def load_page_texts_from_cache(
    supabase: Any,
    document_id: Optional[str],
    physical_pages: Optional[List[int]] = None,
    logger: Optional[logging.Logger] = None,
    zero_indexed: bool = False,
) -> Dict[int, str]:
    """Canonical reader for the PaddleOCR-VL text cache → ``{page: reading-order text}``."""
    if not document_id:
        return {}
    try:
        query = (
            supabase.client.table("document_layout_analysis")
            .select("page_number, layout_elements, processing_version")
            .eq("document_id", document_id)
        )
        if physical_pages:
            query = query.in_("page_number", sorted({int(p) for p in physical_pages}))
        resp = query.execute()
    except Exception as e:
        if logger:
            logger.debug(f"   layout cache text read failed (non-fatal): {e}")
        return {}

    out: Dict[int, str] = {}
    for row in (resp.data or []):
        if row.get("processing_version") not in LAYOUT_PROCESSING_VERSIONS:
            continue
        try:
            pn = int(row["page_number"])  # 1-based physical page
        except (TypeError, ValueError, KeyError):
            continue
        txt = page_text_from_layout_regions(row.get("layout_elements") or [])
        if txt.strip():
            out[(pn - 1) if zero_indexed else pn] = txt
    return out


def build_page_text_from_layout_cache(
    document_id: str,
    supabase: Any,
    logger: logging.Logger,
) -> Optional[str]:
    """Build discovery's page-marked text from the PaddleOCR structural cache."""
    page_texts = load_page_texts_from_cache(supabase, document_id, logger=logger)
    if not page_texts:
        return None
    parts: List[str] = [
        f"\n\n--- # Page {pn} ---\n\n{page_texts[pn]}"
        for pn in sorted(page_texts)
    ]
    return "\n\n".join(parts) if parts else None


async def get_layout_from_document_cache(
    document_id: str,
    physical_pages: List[int],
    supabase: Any,
    logger: logging.Logger,
) -> Dict[int, List[Dict[str, Any]]]:
    """Backward-compatible thin wrapper — same shape as before.

    Returns `{physical_page: [regions]}` for pages whose cache row has
    non-empty regions. Use `get_layout_from_document_cache_with_status`
    when the caller needs to distinguish "no cache row" from
    "cached row with empty regions".
    """
    full = await get_layout_from_document_cache_with_status(
        document_id, physical_pages, supabase, logger
    )
    return {p: v["regions"] for p, v in full.items() if v["regions"]}


async def get_layout_from_document_cache_with_status(
    document_id: str,
    physical_pages: List[int],
    supabase: Any,
    logger: logging.Logger,
) -> Dict[int, Dict[str, Any]]:
    """Read cached merged regions WITH cache_status semantics (audit fix #24)."""
    if not document_id or not physical_pages:
        return {}

    try:
        resp = (
            supabase.client.table("document_layout_analysis")
            .select("page_number, layout_elements, analysis_metadata, processing_version")
            .eq("document_id", document_id)
            .in_("page_number", physical_pages)
            .execute()
        )
    except Exception as e:
        logger.debug(f"   document_layout_analysis read failed: {e}")
        return {}

    rows = resp.data or []
    out: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        # Gate on processing_version — same as the canonical text reader
        # (load_page_texts_from_cache). Prevents a stale pre-cutover row (e.g.
        # Surya-era) from feeding the chunker as if it were PaddleOCR output.
        if row.get("processing_version") not in LAYOUT_PROCESSING_VERSIONS:
            continue
        regions = row.get("layout_elements") or []
        if not isinstance(regions, list):
            regions = []
        meta = row.get("analysis_metadata") or {}
        out[row["page_number"]] = {
            "regions": regions,
            "cache_status": meta.get("cache_status"),
            "extraction_path": meta.get("extraction_path"),
            "needs_review": bool(meta.get("needs_review")),
        }

    non_empty = sum(1 for v in out.values() if v["regions"])
    if non_empty:
        logger.info(
            f"   ♻️ Loaded {sum(len(v['regions']) for v in out.values())} merged regions "
            f"from document_layout_analysis cache "
            f"({non_empty}/{len(physical_pages)} physical pages)"
        )
    return out
