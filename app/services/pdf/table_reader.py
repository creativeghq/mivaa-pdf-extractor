"""Second reader for tables the structural pass left truncated or suspect.

Only tables `verify_ocr_tables` already flagged reach Claude, and only within a per-document
budget. Claude's grid is adopted by the same test as a band re-run (`should_adopt`), so a
second reader can only replace a reading it measurably beats against the PDF's own numbers.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Any, Dict, List, Optional

from app.services.pdf.ocr_completeness import COMPLETE, SUSPECT, TRUNCATED, assess_table, ink_profile_of, text_line_bands
from app.services.pdf.table_repair import _take_budget, letter_zeros_fixed, should_adopt
from app.services.pdf.text_layer_extractor import reference_numbers, rows_to_html

logger = logging.getLogger(__name__)

TASK = "table_transcription"
MAX_TOKENS = 16000
MAX_LONG_EDGE_PX = 2576
SCHEMA: Dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["rows", "complete"],
    "properties": {
        "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "complete": {"type": "boolean"},
    },
}


def reader_enabled() -> bool:
    return os.environ.get("STAGE_1_5_CLAUDE_TABLE_READER", "1") != "0"


def reads_per_document() -> int:
    return max(0, int(os.environ.get("STAGE_1_5_CLAUDE_TABLE_READS", "20")))


def _png(crop: Any) -> bytes:
    img = crop
    long_edge = max(img.width, img.height)
    if long_edge > MAX_LONG_EDGE_PX:
        scale = MAX_LONG_EDGE_PX / long_edge
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def rows_from_answer(answer: Dict[str, Any]) -> List[List[str]]:
    rows = answer.get("rows") if isinstance(answer, dict) else None
    if not isinstance(rows, list):
        return []
    return [[str(c) for c in r] for r in rows if isinstance(r, list) and any(str(c).strip() for c in r)]


async def _ask(crop: Any, prompt: str, job_id: Optional[str]) -> Dict[str, Any]:
    from app.services.core.claude_models import SONNET
    from app.services.core.claude_tool_call import call_with_schema
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": base64.b64encode(_png(crop)).decode()}},
        {"type": "text", "text": prompt},
    ]
    res = await call_with_schema(task=TASK, model=SONNET, max_tokens=MAX_TOKENS, job_id=job_id,
                                 messages=[{"role": "user", "content": content}],
                                 output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                 required=["rows"])
    return res.data


async def reread_flagged_tables(
    image: Any,
    elements: List[Dict[str, Any]],
    reference: Optional[Dict[str, Any]],
    zoom: float,
    job_id: Optional[str],
    budget: Optional[Dict[str, int]],
) -> Dict[str, int]:
    """Give each still-flagged TABLE one Claude reading; adopt it only when it measures better."""
    report = {"claude_reads": 0, "claude_adopted": 0, "claude_failed": 0, "claude_skipped_budget": 0}
    flagged = [el for el in elements if el.get("region_type") == "TABLE"
               and (el.get("metadata") or {}).get("needs_review")
               and (el.get("metadata") or {}).get("completeness") in (TRUNCATED, SUSPECT)]
    if not flagged or not reader_enabled():
        return report
    from app.services.utilities.prompt_registry import PromptError, load_prompt
    try:
        prompt = await load_prompt("extraction", "table_transcription", stage="table_reading")
    except PromptError as exc:
        for el in flagged:
            el["metadata"]["claude_reader"] = f"not_run: {type(exc).__name__}"
        return report
    words = reference["words"] if reference else None
    ox, oy = reference["origin"] if reference else (0.0, 0.0)
    for el in flagged:
        meta = el["metadata"]
        if not _take_budget(budget):
            meta["claude_reader"] = "not_run: document_budget_spent"
            report["claude_skipped_budget"] += 1
            continue
        b = el["bbox"]
        box = (max(0, int(b["x"])), max(0, int(b["y"])),
               min(image.width, int(b["x"] + b["width"])), min(image.height, int(b["y"] + b["height"])))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        crop = image.crop(box)
        lines = len(text_line_bands(ink_profile_of(crop)))
        ref = None
        if words:
            ref = reference_numbers(words, (box[0] / zoom + ox, box[1] / zoom + oy, box[2] / zoom + ox, box[3] / zoom + oy)) or None
        before = assess_table(meta.get("html") or el.get("text_content") or "", visible_lines=lines, reference_numbers=ref)
        report["claude_reads"] += 1
        try:
            answer = await _ask(crop, prompt, job_id)
        except Exception as exc:  # noqa: BLE001 — a failed second reading leaves the first one standing
            meta["claude_reader"] = f"failed: {type(exc).__name__}"
            report["claude_failed"] += 1
            continue
        rows = rows_from_answer(answer)
        if isinstance(answer, dict) and answer.get("rows") == [] and not ref:
            # A picture with no printed number, and no table seen in it: the first reader made the table up.
            meta.update({"html": "", "needs_review": False, "claude_reader": "not_a_table"})
            el["text_content"] = ""
            report["claude_adopted"] += 1
            continue
        if not rows:
            meta["claude_reader"] = "failed: no_rows"
            report["claude_failed"] += 1
            continue
        html = letter_zeros_fixed(rows_to_html(rows), ref)
        after = assess_table(html, visible_lines=lines, reference_numbers=ref)
        if should_adopt(before, after):
            meta["html"] = html
            el["text_content"] = html
            meta["recovered_by"] = "claude_reader"
            meta.update(after.as_metadata())
            # The reader's own doubt counts only where the page text cannot confirm the numbers.
            meta["needs_review"] = after.status != COMPLETE or (answer.get("complete") is False and after.missing_share != 0)
            meta["claude_reader"] = "adopted"
            report["claude_adopted"] += 1
        else:
            meta["claude_reader"] = f"kept_ocr: claude_{after.status}"
    return report
