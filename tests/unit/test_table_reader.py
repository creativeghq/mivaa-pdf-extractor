import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
Image = pytest.importorskip("PIL.Image")


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


for _pkg in ("app", "app.services", "app.services.pdf", "app.services.utilities"):
    sys.modules.setdefault(_pkg, types.ModuleType(_pkg))
oc = _load("app.services.pdf.ocr_completeness", "app/services/pdf/ocr_completeness.py")
_load("app.services.pdf.text_layer_extractor", "app/services/pdf/text_layer_extractor.py")
_load("app.services.pdf.table_repair", "app/services/pdf/table_repair.py")
reader = _load("table_reader_under_test", "app/services/pdf/table_reader.py")

LINES, WIDTH = 20, 300


class PromptError(RuntimeError):
    pass


def _prompts(available=True):
    async def load_prompt(*_a, **_k):
        if not available:
            raise PromptError("missing")
        return "transcribe"
    sys.modules["app.services.utilities.prompt_registry"] = types.SimpleNamespace(PromptError=PromptError, load_prompt=load_prompt)


def _image():
    img = Image.new("L", (WIDTH, LINES * 12), 255)
    for i in range(LINES):
        for y in range(i * 12, i * 12 + 8):
            for x in range(20, 280):
                img.putpixel((x, y), 0)
    return img


def _flagged(rows):
    html = "<table>" + "".join(f"<tr><td>r{i}</td><td>{i}</td></tr>" for i in range(rows))
    return {"region_type": "TABLE", "bbox": {"x": 0, "y": 0, "width": WIDTH, "height": LINES * 12},
            "text_content": html, "metadata": {"html": html, "needs_review": True, "completeness": oc.TRUNCATED}}


def _run(el, answer, budget=None):
    async def ask(*_a, **_k):
        if isinstance(answer, Exception):
            raise answer
        return answer
    reader._ask = ask
    return asyncio.run(reader.reread_flagged_tables(_image(), [el], None, 1.0, None, budget))


def test_a_fuller_claude_reading_replaces_a_truncated_table():
    _prompts()
    el = _flagged(8)
    report = _run(el, {"rows": [[f"r{i}", str(i)] for i in range(LINES)], "complete": True})
    assert report["claude_adopted"] == 1 and el["metadata"]["recovered_by"] == "claude_reader"
    assert el["metadata"]["claude_reader"] == "adopted" and el["text_content"].count("<tr>") == LINES


def test_a_reading_that_gains_nothing_keeps_the_ocr_table():
    _prompts()
    el = _flagged(8)
    before = el["metadata"]["html"]
    _run(el, {"rows": [["r0", "0"]], "complete": True})
    assert el["metadata"]["html"] == before and el["metadata"]["claude_reader"].startswith("kept_ocr")


def test_a_failed_call_leaves_the_table_flagged_and_says_why():
    _prompts()
    el = _flagged(8)
    report = _run(el, RuntimeError("refusal"))
    assert report["claude_failed"] == 1 and el["metadata"]["needs_review"] is True
    assert el["metadata"]["claude_reader"] == "failed: RuntimeError"


def test_no_prompt_row_means_no_call_and_a_stated_reason():
    _prompts(available=False)
    el = _flagged(8)
    report = _run(el, {"rows": [], "complete": True})
    assert report["claude_reads"] == 0 and el["metadata"]["claude_reader"] == "not_run: PromptError"


def test_the_document_budget_caps_the_spend():
    _prompts()
    el = _flagged(8)
    report = _run(el, {"rows": [], "complete": True}, budget={"left": 0})
    assert report["claude_reads"] == 0 and report["claude_skipped_budget"] == 1


def test_a_complete_table_is_never_sent():
    _prompts()
    el = _flagged(8)
    el["metadata"].update(needs_review=False, completeness=oc.COMPLETE)
    assert _run(el, RuntimeError("must not be called"))["claude_reads"] == 0


def test_the_reply_shape_is_constrained_by_the_server():
    source = (_ROOT / "app/services/pdf/table_reader.py").read_text(encoding="utf-8")
    assert "call_with_schema(" in source and '"type": "json_schema"' in source


def test_a_photo_the_first_reader_turned_into_a_table_is_emptied_not_kept():
    _prompts()
    el = _flagged(8)
    _run(el, {"rows": [], "complete": True})
    assert el["text_content"] == "" and el["metadata"]["claude_reader"] == "not_a_table" and not el["metadata"]["needs_review"]
