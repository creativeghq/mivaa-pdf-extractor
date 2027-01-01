import ast
import importlib.util
import sys
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MODAL = _ROOT / "modal_app/paddleocr_vl.py"


def _modal_namespace():
    tree = ast.parse(_MODAL.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_iou", "detector_score"}]
    keep += [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SCORE_MATCH_IOU" for t in n.targets)]
    ns = {"os": __import__("os")}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(_MODAL), "exec"), ns)
    return ns


def _pipeline():
    stub = types.ModuleType("app.services.pdf.paddleocr_endpoint_manager")
    stub.PaddleOCRResponseError = type("PaddleOCRResponseError", (RuntimeError,), {})
    sys.modules.setdefault("app.services.pdf.paddleocr_endpoint_manager", stub)
    spec = importlib.util.spec_from_file_location("paddleocr_pipeline_outputs_under_test", _ROOT / "app/services/pdf/paddleocr_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_chart_and_photo_text_are_switched_on_explicitly():
    """paddlex's PaddleOCR-VL-1.6.yaml defaults both to False, so leaving them unset reads neither."""
    source = _MODAL.read_text(encoding="utf-8")
    assert "use_chart_recognition=USE_CHART_RECOGNITION" in source
    assert "use_ocr_for_image_block=USE_OCR_FOR_IMAGE_BLOCK" in source
    assert 'os.environ.get("PADDLEOCR_CHART_RECOGNITION", "1")' in source
    assert 'os.environ.get("PADDLEOCR_OCR_IMAGE_BLOCKS", "1")' in source


def test_paddlex_is_pinned_because_the_pipeline_lives_there():
    assert 'f"paddlex[genai-client,ocr]=={PADDLEX_VERSION}"' in _MODAL.read_text(encoding="utf-8")


def test_a_block_takes_its_own_detector_score_and_a_merge_takes_the_lowest():
    score = _modal_namespace()["detector_score"]
    boxes = [
        {"label": "text", "score": 0.91, "coordinate": [0, 0, 100, 20]},
        {"label": "text", "score": 0.42, "coordinate": [0, 30, 100, 50]},
        {"label": "image", "score": 0.88, "coordinate": [0, 0, 100, 20]},
    ]
    assert score([0, 0, 100, 20], "text", boxes) == (0.91, "detector")
    assert score([0, 0, 100, 50], "text", boxes) == (0.42, "detector_merged")
    assert score([500, 500, 600, 600], "text", boxes) == (None, None)


def test_a_measured_score_becomes_the_confidence_and_a_default_says_so():
    p = _pipeline()
    payload = {"width": 200, "height": 100, "regions": [
        {"bbox": [0, 0, 100, 50], "label": "text", "content": "a", "order": 0, "score": 0.37, "score_source": "detector",
         "polygon": [[0, 0], [100, 0], [100, 50], [0, 50]]},
        {"bbox": [0, 50, 100, 100], "label": "text", "content": "b", "order": 1},
    ]}
    measured, unmatched = [p.region_to_layout_element(r, 400, 200, 1) for r in p.parse_parse_response(payload)]
    assert measured["confidence"] == 0.37 and measured["metadata"]["confidence_source"] == "detector"
    assert measured["metadata"]["polygon"] == [[0, 0], [200, 0], [200, 100], [0, 100]]
    assert unmatched["confidence"] == p.DEFAULT_REGION_CONFIDENCE
    assert unmatched["metadata"]["confidence_source"] == "default" and unmatched["metadata"]["polygon"] is None


def test_text_read_inside_a_photo_reaches_the_page_text_and_the_photo_stays_a_crop():
    p = _pipeline()
    photo = p.PaddleRegion("image", (0, 0, 1, 1), "SABOYA Crema 33x33", 0)
    blank = p.PaddleRegion("image", (0, 0, 1, 1), "", 1)
    assert photo.is_crop_source and photo.is_text_bearing and not blank.is_text_bearing
    assert p.region_to_layout_element(photo, 10, 10, 1)["text_content"] == "SABOYA Crema 33x33"
    assert "SABOYA" in p.regions_to_reading_text([photo, blank])


def test_doclayoutv3_labels_that_were_unmapped_are_mapped():
    p = _pipeline()
    for label, kind in {"display_formula": "TEXT", "inline_formula": "TEXT", "reference_content": "TEXT", "vision_footnote": "CAPTION"}.items():
        assert p.PADDLE_LABEL_TO_REGION_TYPE[label] == kind


def test_phase_3_stores_the_structural_pass_text_for_a_photo_without_a_skip_reason():
    """build_ocr_context_block ranks a skip reason above text, so one here would hide what was read."""
    source = (_ROOT / "app/api/pdf_processing/stage_3_images.py").read_text(encoding="utf-8")
    start = source.index('region_text = (metadata.get("region_text") or "").strip()')
    branch = source[start:source.index('if extraction_layer == "full_render":', start)]
    assert '"ocr_text": region_text' in branch and '"ocr_skipped_reason": None' in branch
    assert "extract_text_from_image" not in branch


def test_text_the_reader_invents_is_dropped_and_printed_text_stays():
    p = _pipeline()
    page = "Malla Hexagonal 32,5x22,5 Rodapie Romo Disponible en todos los formatos"
    assert p.drop_invented_text("The image is too blurry to recognize any text content.", page) == ""
    assert p.drop_invented_text("二\n二\n\nMalla Tris 30x30(5x5)", page) == "Malla Tris 30x30(5x5)"
    assert p.drop_invented_text("<table><tr><td>性别</td><td>年龄</td></tr></table>", page) == ""
    assert p.drop_invented_text("[图像中为一个菱形] Rodapie", page) == "Rodapie"
    assert p.drop_invented_text("Επιφάνεια ματ", page) == "Επιφάνεια ματ"
    assert p.drop_invented_text("瓷砖 60x60", "瓷砖 规格") == "瓷砖 60x60"
