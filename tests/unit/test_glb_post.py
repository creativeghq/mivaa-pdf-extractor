"""The GLB finishing step on synthetic files: not-metal defaults, the shape gate, and colour correction."""

import io
import json
import struct

import pytest

pytestmark = pytest.mark.unit

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
post = pytest.importorskip("app.services.generation.glb_post")


def _glb(doc, binary):
    js = json.dumps(doc).encode()
    js += b" " * ((-len(js)) % 4)
    binary += bytes((-len(binary)) % 4)
    head = b"glTF" + struct.pack("<II", 2, 28 + len(js) + len(binary))
    return head + struct.pack("<I", len(js)) + b"JSON" + js + struct.pack("<I", len(binary)) + b"BIN" + bytes(1) + binary


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), "RGB").save(buf, "PNG")
    return buf.getvalue()


def _quads(texture, size=(1.0, 1.0, 1.0), material=None, rotation=None):
    """Two quads facing +Z: a big one on the left of the texture (the body), a small one on the right (a leg)."""
    w, h, d = size
    pos = np.array([
        [-w / 2, 0, d / 2], [w / 4, 0, d / 2], [w / 4, h, d / 2], [-w / 2, h, d / 2],
        [w / 3, 0, d / 2], [w / 2, 0, d / 2], [w / 2, h / 4, d / 2], [w / 3, h / 4, d / 2],
        [0, 0, -d / 2], [0, 0.01, -d / 2], [0.01, 0, -d / 2],
    ], np.float32)
    uv = np.array([
        [0, 1], [0.7, 1], [0.7, 0], [0, 0],
        [0.8, 1], [1, 1], [1, 0], [0.8, 0],
        [0.75, 0.5], [0.75, 0.5], [0.75, 0.5],
    ], np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10], np.uint16)
    png = _png(texture)
    blobs = [idx.tobytes() + b"\0\0", pos.tobytes(), uv.tobytes(), png]
    views, off = [], 0
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
        off += len(b)
    node = {"mesh": 0}
    if rotation:
        node["rotation"] = rotation
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [node],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "TEXCOORD_0": 2}, "indices": 0, "material": 0}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
        ],
        "bufferViews": views, "buffers": [{"byteLength": off}],
        "images": [{"bufferView": 3, "mimeType": "image/png"}], "textures": [{"source": 0}],
        "materials": [material or {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    }
    return post.Glb.from_glb(_glb(doc, b"".join(blobs)))


def _texture(body, leg=(20, 20, 20)):
    t = np.zeros((64, 64, 3))
    t[:, :48] = body
    t[:, 48:] = leg
    return t


def _photo(body, leg=(20, 20, 20)):
    p = np.full((120, 160, 3), 255.0)
    p[20:90, 20:140] = body
    p[90:110, 30:40] = leg
    p[90:110, 120:130] = leg
    return _png(p)


def test_an_unstated_metallic_factor_becomes_not_metal_and_a_stated_one_is_kept():
    glb = _quads(_texture((200, 190, 170)))
    assert post.settle_materials(glb) == 1
    pbr = glb.doc["materials"][0]["pbrMetallicRoughness"]
    assert pbr["metallicFactor"] == 0.0 and pbr["roughnessFactor"] == 0.8
    stated = _quads(_texture((200, 190, 170)), material={"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 1.0}})
    assert post.settle_materials(stated) == 0 and stated.doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] == 1.0
    mapped = _quads(_texture((200, 190, 170)), material={"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}})
    assert post.settle_materials(mapped) == 0 and "metallicFactor" not in mapped.doc["materials"][0]["pbrMetallicRoughness"]


def test_extent_follows_the_node_rotation():
    q = (0.0, 0.0, 0.7071068, 0.7071068)
    x, y, z = post.mesh_extent(_quads(_texture((1, 1, 1)), size=(2.0, 0.5, 0.3), rotation=list(q)))
    assert abs(x - 0.5) < 1e-3 and abs(y - 2.0) < 1e-3 and abs(z - 0.3) < 1e-3


def test_a_plank_is_refused_for_a_lamp_and_a_true_shape_passes():
    lamp = {"width_m": 0.38, "depth_m": 0.38, "height_m": 1.6}
    assert post.shape_mismatch((0.08, 1.6, 0.30), lamp) is not None
    assert post.shape_mismatch((0.30, 1.4, 0.33), lamp) is None
    assert post.shape_mismatch((1.0, 0.36, 0.35), {"width_m": 2.4, "depth_m": 0.9, "height_m": 0.85}) is None
    rug = {"width_m": 2.0, "depth_m": 3.0, "height_m": 0.01}
    assert post.shape_mismatch((2.0, 0.08, 3.0), rug) is None


def test_a_drifted_body_colour_is_moved_to_the_photo_and_the_legs_stay_black():
    sage, beige = (122, 135, 112), (196, 186, 160)
    glb = _quads(_texture(beige))
    report = post.correct_colour(glb, post.source_pixels(_photo(sage)))
    assert report["measured"] and report["corrected"]
    assert report["delta_e_before"] > post.COLOUR_CORRECT_AT and report["delta_e_after"] < 3
    assert report["warning"] is None
    tex = np.asarray(Image.open(io.BytesIO(glb.views[3])).convert("RGB")).astype(int)
    body, leg = post.srgb_to_lab(tex[:, :40].reshape(-1, 3)).mean(0), tex[:, 52:].reshape(-1, 3).mean(0)
    assert post.delta_e2000(body, post.srgb_to_lab(np.array([sage]))[0]) < 3
    assert np.abs(leg - 20).max() <= 3


def test_a_close_colour_is_left_alone():
    glb = _quads(_texture((122, 135, 112)))
    before = bytes(glb.views[3])
    report = post.correct_colour(glb, post.source_pixels(_photo((124, 136, 114))))
    assert report["measured"] and not report["corrected"] and glb.views[3] == before


def test_a_colour_that_cannot_be_reached_is_flagged_not_hidden():
    glb = _quads(_texture((40, 40, 200)))
    report = post.correct_colour(glb, post.source_pixels(_photo((230, 200, 30))))
    assert report["corrected"] and report["delta_e_after"] > post.COLOUR_WARN_AT
    assert report["warning"] == post.COLOUR_WARNING


def test_lab_round_trip():
    rgb = np.array([[0, 0, 0], [255, 255, 255], [122, 135, 112], [200, 30, 60]])
    assert np.abs(post.lab_to_srgb(post.srgb_to_lab(rgb)).astype(int) - rgb).max() <= 1


def test_the_route_refuses_a_wrong_shape_before_storing():
    routes = pytest.importorskip("app.api.object3d_routes")
    glb = _quads(_texture((200, 190, 170)), size=(0.08, 1.6, 0.3)).write()
    with pytest.raises(routes.ModelRefused):
        routes.finish_glb(glb, {"width": 0.38, "depth": 0.38, "height": 1.6}, None, None, None)
    out, report = routes.finish_glb(glb, None, None, None, None)
    assert out[:4] == b"glTF" and report["colour"]["measured"] is False
