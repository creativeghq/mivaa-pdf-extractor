"""Generated furniture is a GLB mesh on fal: SAM 3D by default, Rodin 2.5 only for paid Premium on a packshot. No splats.

The source checks run in CI (pytest only, the app cannot be imported there); the behaviour checks run
wherever the app stack is installed.
"""

import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]


def _blank_comments():
    spec = importlib.util.spec_from_file_location("comment_budget", _ROOT / "scripts" / "comment_budget.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.blank_comments


_SRC = _blank_comments()((_ROOT / "app" / "api" / "object3d_routes.py").read_text(encoding="utf-8"))


def test_no_idol_or_splat_path_left():
    for gone in ("idol", "to_spz", "clean_splat", ".spz", "modal"):
        assert gone not in _SRC.lower(), gone


def test_calls_sam3d_or_rodin_on_fal_and_stores_glb_only():
    assert 'Engine("sam-3d-objects", "fal-ai/sam-3/3d-objects"' in _SRC
    assert 'Engine("rodin-v25", "fal-ai/hyper3d/rodin/v2.5"' in _SRC
    assert "tripo" not in _SRC.lower() and "hunyuan" not in _SRC.lower()
    assert 'out_path.endswith(".glb")' in _SRC
    assert '"model/gltf-binary"' in _SRC


def test_every_run_is_priced_and_logged():
    run = _SRC[_SRC.index("async def _run("):]
    assert run.index("unit_cost_usd(engine)") < run.index("run_fal(")
    assert run.count("_log_run(") == 2


def test_failure_refunds_and_marks_failed_without_a_fallback():
    handler = _SRC[_SRC.index('logger.warning("object3d %s %s failed'):]
    assert "_refund(" in handler and '"failed"' in handler
    assert not re.search(r"\bfallback\b", _SRC, re.IGNORECASE)


def test_a_failed_premium_upgrade_keeps_the_model_it_replaced():
    handler = _SRC[_SRC.index('logger.warning("object3d %s %s failed'):]
    assert handler.index("if body.previous_path") < handler.index('{"status": "failed"')
    assert '"status": "ready", "storage_path": body.previous_path' in handler
    assert '"model_storage_path": body.previous_path' in handler


def test_a_failed_remake_of_a_room_piece_keeps_the_model_it_had():
    handler = _SRC[_SRC.index('logger.warning("object3d %s %s failed'):]
    room = handler[handler.index("elif body.previous_path:"):]
    assert room.index('"model_status": "ready", "model_storage_path": body.previous_path') < room.index('"model_status": "failed"')


def _routes():
    return pytest.importorskip("app.api.object3d_routes")


def test_mask_wins_over_prompt():
    body = _routes().fal_input("https://x/img.png", "https://x/mask.png", "sofa")
    assert body["mask_urls"] == ["https://x/mask.png"]
    assert "prompt" not in body
    assert body["export_textured_glb"] is True


def test_prompt_used_without_mask():
    assert _routes().fal_input("https://x/img.png", None, " bed ")["prompt"] == "bed"


def test_neither_mask_nor_prompt_is_refused():
    with pytest.raises(ValueError):
        _routes().fal_input("https://x/img.png", None, "  ")


@pytest.mark.parametrize("url,ok", [
    ("https://v3b.fal.media/files/a/model.glb", True),
    ("https://fal.media/files/a/model.glb", True),
    ("http://v3b.fal.media/files/a/model.glb", False),
    ("https://evil.example/fal.media/model.glb", False),
    ("https://fal.media.evil.example/model.glb", False),
])
def test_only_fal_https_files_are_downloaded(url, ok):
    assert _routes().is_fal_file_url(url) is ok


def test_only_a_product_model_takes_a_stated_size():
    assert '**(stated_size(body.size_m) if body.target == "product" else {})' in _SRC


def test_clean_shot_is_selected_by_its_foreground_box():
    mod = pytest.importorskip("app.api.object3d_routes")
    from PIL import Image
    import io as _io

    img = Image.new("RGB", (200, 100), (255, 255, 255))
    for x in range(40, 160):
        for y in range(30, 80):
            img.putpixel((x, y), (120, 100, 80))
    buf = _io.BytesIO()
    img.save(buf, "PNG")
    box = mod.foreground_box(buf.getvalue())
    assert box == {"x_min": 40, "y_min": 30, "x_max": 159, "y_max": 79}
    body = mod.fal_input("https://x/i.png", None, "tv unit", box)
    assert body["box_prompts"] == [box] and "prompt" not in body
    assert mod.fal_input("https://x/i.png", "https://x/m.png", "tv unit", box)["mask_urls"] == ["https://x/m.png"]


def test_sam_unless_premium_and_premium_never_quietly_becomes_sam():
    choose = _SRC[_SRC.index("def choose_engine("):_SRC.index("class ModelRefused(")]
    assert choose.index("if not body.premium:\n        return SAM3D") < choose.index("return PREMIUM")
    assert choose.count("return SAM3D") == 1
    assert choose.count("raise PremiumNotPossible(") == 3


def _png(fill, size=(200, 160), box=(40, 30, 160, 130), bg=(255, 255, 255)):
    from PIL import Image
    import io as _io

    img = Image.new("RGB", size, bg)
    img.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), fill), box[:2])
    buf = _io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_premium_runs_rodin_on_a_packshot_and_refuses_anything_else():
    mod = _routes()
    packshot, scene = _png((120, 100, 80)), _png((120, 100, 80), bg=(90, 110, 130))
    assert mod.is_clean_shot(packshot) and not mod.is_clean_shot(scene)
    kw = dict(row_id="r", image_path="a.png", out_path="a.glb", prompt="sofa")
    standard = mod.GenerateBody(target="product", **kw)
    premium = mod.GenerateBody(target="product", premium=True, **kw)
    room = mod.GenerateBody(target="scene_object", premium=True, clean_background=True, **kw)
    assert mod.choose_engine(standard, packshot) is mod.SAM3D
    assert mod.choose_engine(premium, packshot) is mod.PREMIUM
    for body, image in ((premium, scene), (room, packshot)):
        with pytest.raises(mod.PremiumNotPossible):
            mod.choose_engine(body, image)
    body = mod.premium_input("https://x/i.png", {"width": 2.4, "depth": 0.9, "height": 0.85}, "sofa")
    assert body["image_urls"] == ["https://x/i.png"] and body["material"] == "PBR" and body["geometry_file_format"] == "glb"
    assert body["bbox_condition"] == {"width": 240, "height": 85, "length": 90}
    assert "bbox_condition" not in mod.premium_input("https://x/i.png", None, None)


def test_a_mesh_is_gated_and_finished_before_it_is_stored():
    run = _SRC[_SRC.index("async def _run("):]
    assert run.index("finish_glb, raw") < run.index("store.upload")
    assert 'raise ModelRefused(wrong)' in _SRC
    assert '"model_quality": quality' in run


def _glb(js_doc, binary):
    import json as _json
    import struct as _struct

    js = _json.dumps(js_doc).encode()
    js += b" " * ((-len(js)) % 4)
    binary += bytes((-len(binary)) % 4)
    head = b"glTF" + _struct.pack("<II", 2, 28 + len(js) + len(binary))
    return head + _struct.pack("<I", len(js)) + b"JSON" + js + _struct.pack("<I", len(binary)) + b"BIN" + bytes(1) + binary


def test_slim_glb_shrinks_an_opaque_texture_and_keeps_the_mesh_bytes():
    mod = _routes()
    import json as _json
    import os as _os
    import struct as _struct
    from PIL import Image
    import io as _io

    tex = Image.frombytes("RGB", (1024, 1024), _os.urandom(1024 * 1024 * 3))
    buf = _io.BytesIO()
    tex.save(buf, "PNG")
    png, mesh = buf.getvalue(), bytes(range(256)) * 4
    glb = _glb({
        "asset": {"version": "2.0"}, "buffers": [{"byteLength": len(mesh) + len(png)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(mesh)},
                        {"buffer": 0, "byteOffset": len(mesh), "byteLength": len(png)}],
        "images": [{"bufferView": 1, "mimeType": "image/png"}],
    }, mesh + png)
    out = mod.slim_glb_textures(glb, max_px=512)
    assert len(out) < len(glb) and out[:4] == b"glTF"
    assert _struct.unpack("<I", out[8:12])[0] == len(out)
    jlen = _struct.unpack("<I", out[12:16])[0]
    new = _json.loads(out[20:20 + jlen])
    assert new["images"][0]["mimeType"] == "image/jpeg"
    b0 = 20 + jlen + 8
    v0, v1 = new["bufferViews"]
    assert out[b0 + v0["byteOffset"]:b0 + v0["byteOffset"] + v0["byteLength"]] == mesh
    assert Image.open(_io.BytesIO(out[b0 + v1["byteOffset"]:b0 + v1["byteOffset"] + v1["byteLength"]])).size == (512, 512)
    assert mod.slim_glb_textures(b"not a glb") == b"not a glb"
