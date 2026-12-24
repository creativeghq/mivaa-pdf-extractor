"""What happens to a generated GLB between the 3D engine and storage: material defaults, the shape gate,
colour correction against the source photo, and texture slimming.

numpy + Pillow only, so it runs anywhere the route does and is testable without the app.
"""

from __future__ import annotations

import io
import json
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SHAPE_MAX_RATIO = 2.0
SHAPE_MIN_AXIS_M = 0.05
COLOUR_CORRECT_AT = 6.0
COLOUR_WARN_AT = 10.0
COLOUR_WARNING = "Colours may differ from the photo."
_MAX_L_SHIFT = 25.0
_MAX_AB_SHIFT = 40.0
_STD_SCALE = (0.75, 1.33)
_K = 3
_L_WEIGHT = np.array([0.2, 1.0, 1.0])
_SAME_REGION = 6.0
_RENDER_PX = 192

_COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    """A parsed GLB: the JSON document plus each bufferView's bytes, rewritable."""

    def __init__(self, doc: Dict[str, Any], views: List[bytes]):
        self.doc = doc
        self.views = views

    @classmethod
    def from_glb(cls, glb: bytes) -> Optional["Glb"]:
        if glb[:4] != b"glTF" or len(glb) < 20:
            return None
        jlen = struct.unpack("<I", glb[12:16])[0]
        doc = json.loads(glb[20:20 + jlen])
        pos = 20 + jlen
        bin_ = b""
        if pos + 8 <= len(glb):
            blen = struct.unpack("<I", glb[pos:pos + 4])[0]
            bin_ = glb[pos + 8:pos + 8 + blen]
        views = [bin_[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in doc.get("bufferViews") or []]
        return cls(doc, views)

    def write(self) -> bytes:
        chunks, offset = [], 0
        for v, data in zip(self.doc.get("bufferViews") or [], self.views):
            pad = (-offset) % 4
            chunks.append(b"\0" * pad)
            offset += pad
            v["byteOffset"], v["byteLength"], v["buffer"] = offset, len(data), 0
            chunks.append(data)
            offset += len(data)
        new_bin = b"".join(chunks)
        new_bin += b"\0" * ((-len(new_bin)) % 4)
        self.doc["buffers"] = [{"byteLength": len(new_bin)}]
        js = json.dumps(self.doc, separators=(",", ":")).encode()
        js += b" " * ((-len(js)) % 4)
        total = 12 + 8 + len(js) + 8 + len(new_bin)
        return b"".join([
            b"glTF", struct.pack("<II", 2, total),
            struct.pack("<I", len(js)), b"JSON", js,
            struct.pack("<I", len(new_bin)), b"BIN\0", new_bin,
        ])

    def accessor(self, index: int) -> Optional[np.ndarray]:
        """An accessor's values as an (n, width) float array; None when compressed or sparse."""
        acc = (self.doc.get("accessors") or [])[index]
        if acc.get("sparse") or acc.get("bufferView") is None:
            return None
        view_def = self.doc["bufferViews"][acc["bufferView"]]
        if "extensions" in view_def:
            return None
        dtype = np.dtype(_COMPONENTS[acc["componentType"]])
        width = _WIDTH[acc["type"]]
        count = acc["count"]
        data = self.views[acc["bufferView"]]
        start = acc.get("byteOffset", 0)
        stride = view_def.get("byteStride") or dtype.itemsize * width
        rows = np.frombuffer(data, dtype=np.uint8, count=stride * (count - 1) + dtype.itemsize * width, offset=start)
        rows = np.lib.stride_tricks.as_strided(rows, shape=(count, dtype.itemsize * width), strides=(stride, 1))
        out = np.ascontiguousarray(rows).view(dtype).reshape(count, width).astype(np.float64)
        if acc.get("normalized") and dtype.kind in "iu":
            out /= float(np.iinfo(dtype).max)
        return out


def _node_matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def mesh_extent(glb: Glb) -> Optional[Tuple[float, float, float]]:
    """The model's world-space bounding box size (x, y, z), from the POSITION bounds glTF requires."""
    doc = glb.doc
    nodes, meshes, accessors = doc.get("nodes") or [], doc.get("meshes") or [], doc.get("accessors") or []
    scenes = doc.get("scenes") or []
    roots = scenes[doc.get("scene", 0)].get("nodes", []) if scenes else list(range(len(nodes)))
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    stack = [(i, np.eye(4)) for i in roots]
    while stack:
        i, parent = stack.pop()
        node = nodes[i]
        m = parent @ _node_matrix(node)
        if "mesh" in node:
            for prim in meshes[node["mesh"]].get("primitives", []):
                pa = prim.get("attributes", {}).get("POSITION")
                if pa is None:
                    continue
                acc = accessors[pa]
                if "min" in acc and "max" in acc:
                    a, b = np.array(acc["min"][:3]), np.array(acc["max"][:3])
                else:
                    pts = glb.accessor(pa)
                    if pts is None or not len(pts):
                        continue
                    a, b = pts.min(0), pts.max(0)
                corners = np.array([[x, y, z, 1] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
                w = (m @ corners.T).T[:, :3]
                lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        stack.extend((c, m) for c in node.get("children", []))
    if not np.isfinite(lo).all():
        return None
    size = hi - lo
    return float(size[0]), float(size[1]), float(size[2])


def shape_mismatch(extent: Sequence[float], size_m: Dict[str, float]) -> Optional[str]:
    """Why a mesh is the wrong shape for its stated size, or None. Axes: x = width, y = height, z = depth.

    The client fits a mesh by stretching each axis, so a lamp modelled as a plank would be drawn as a
    stretched plank; past SHAPE_MAX_RATIO on any axis the model is refused instead.
    """
    stated = (size_m.get("width_m"), size_m.get("height_m"), size_m.get("depth_m"))
    if any(v is None for v in stated):
        return None
    pairs = [(s, max(e, 1e-6), name) for s, e, name in zip(stated, extent, ("width", "height", "depth")) if s >= SHAPE_MIN_AXIS_M]
    if len(pairs) < 2:
        return None
    k = [s / e for s, e, _ in pairs]
    g = math.exp(sum(math.log(v) for v in k) / len(k))
    worst = max(range(len(k)), key=lambda i: max(k[i] / g, g / k[i]))
    off = max(k[worst] / g, g / k[worst])
    if off <= SHAPE_MAX_RATIO:
        return None
    cm = " x ".join(f"{round(v * 100)}" for v in (stated[0], stated[2], stated[1]))
    mesh = " x ".join(f"{v * g * 100:.0f}" for v in (extent[0], extent[2], extent[1]))
    return (
        f"The generated model is the wrong shape for a {cm} cm piece (it came out about {mesh} cm, "
        f"its {pairs[worst][2]} {off:.1f}x off), so it was not used rather than stretched to fit."
    )


def settle_materials(glb: Glb) -> int:
    """glTF reads an absent metallicFactor as 1 (bare metal); a generated file that never states one is not metal."""
    fixed = 0
    for mat in glb.doc.get("materials") or []:
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if "metallicRoughnessTexture" in pbr:
            continue
        if "metallicFactor" not in pbr:
            pbr["metallicFactor"] = 0.0
            fixed += 1
        pbr.setdefault("roughnessFactor", 0.8)
    return fixed


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124564, 0.2126729, 0.0193339], [0.3575761, 0.7151522, 0.1191920], [0.1804375, 0.0721750, 0.9503041]])
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], axis=1)
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27)) * np.array([0.95047, 1.0, 1.08883])
    c = xyz @ np.array([[3.2404542, -0.9692660, 0.0556434], [-1.5371385, 1.8760108, -0.2040259], [-0.4985314, 0.0415560, 1.0572252]])
    c = np.clip(c, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.clip(np.round(c * 255), 0, 255).astype(np.uint8)


def delta_e2000(a: Sequence[float], b: Sequence[float]) -> float:
    l1, a1, b1 = a
    l2, a2, b2 = b
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    cm = (c1 + c2) / 2
    g = 0.5 * (1 - math.sqrt(cm ** 7 / (cm ** 7 + 25 ** 7)))
    a1p, a2p = a1 * (1 + g), a2 * (1 + g)
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    dl, dc = l2 - l1, c2p - c1p
    dh = 0.0 if c1p * c2p == 0 else (h2p - h1p if abs(h2p - h1p) <= 180 else h2p - h1p - 360 if h2p > h1p else h2p - h1p + 360)
    dhh = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(dh / 2))
    lm, cpm = (l1 + l2) / 2, (c1p + c2p) / 2
    if c1p * c2p == 0:
        hm = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hm = (h1p + h2p) / 2
    else:
        hm = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    t = 1 - 0.17 * math.cos(math.radians(hm - 30)) + 0.24 * math.cos(math.radians(2 * hm)) \
        + 0.32 * math.cos(math.radians(3 * hm + 6)) - 0.20 * math.cos(math.radians(4 * hm - 63))
    sl = 1 + 0.015 * (lm - 50) ** 2 / math.sqrt(20 + (lm - 50) ** 2)
    sc, sh = 1 + 0.045 * cpm, 1 + 0.015 * cpm * t
    rt = -2 * math.sqrt(cpm ** 7 / (cpm ** 7 + 25 ** 7)) * math.sin(math.radians(60 * math.exp(-(((hm - 275) / 25) ** 2))))
    return math.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dhh / sh) ** 2 + rt * (dc / sc) * (dhh / sh))


def clusters(lab: np.ndarray, k: int = _K) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k-means in Lab with lightness down-weighted, so one fabric in light and shade stays ONE region while a
    black leg is another; seeded on lightness quantiles so it is deterministic. Returns (sample, centroids, labels).
    """
    if len(lab) > 40000:
        lab = lab[np.linspace(0, len(lab) - 1, 40000).astype(int)]
    k = max(1, min(k, len(lab)))
    x = lab * _L_WEIGHT
    order = np.argsort(x[:, 0])
    cent = np.stack([x[order[int((i + 0.5) * len(x) / k)]] for i in range(k)])
    for _ in range(20):
        labels = np.argmin(((x[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        new = np.stack([x[labels == i].mean(0) if (labels == i).any() else cent[i] for i in range(k)])
        if np.allclose(new, cent, atol=0.02):
            break
        cent = new
    labels = np.argmin(((x[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
    return lab, cent / _L_WEIGHT, labels


def _merge_close(cent: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fold regions that are the same colour into one: k is fixed, the number of materials is not."""
    groups = list(range(len(cent)))
    for i in range(len(cent)):
        for j in range(i):
            if np.linalg.norm((cent[i] - cent[j]) * _L_WEIGHT) < _SAME_REGION:
                groups[i] = groups[j]
                break
    remap = {g: n for n, g in enumerate(sorted(set(groups)))}
    return np.array([remap[groups[i]] for i in labels]), np.array([remap[g] for g in groups])


def _regions(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sample, cent, labels = clusters(lab)
    merged, _ = _merge_close(cent, labels)
    means = np.stack([sample[merged == g].mean(0) for g in range(merged.max() + 1)])
    return sample, means, merged


def matched_dominant(src: np.ndarray, model: np.ndarray) -> Dict[str, Any]:
    """The model's largest colour region and the photo region nearest to it in chroma.

    Nearest, not dominant-to-dominant: the bedding can be most of the photo and the frame most of the model,
    and pairing those would repaint a frame white. Lightness counts for little, so a drift in shade or tint
    still finds its own region.
    """
    s_lab, s_means, s_lab_i = _regions(src)
    m_lab, m_means, m_lab_i = _regions(model)
    dom = int(np.bincount(m_lab_i).argmax())
    pair = int(np.argmin(np.sqrt((((s_means - m_means[dom]) * _L_WEIGHT) ** 2).sum(1))))
    s_part, m_part = s_lab[s_lab_i == pair], m_lab[m_lab_i == dom]
    return {
        "src_mu": s_part.mean(0), "src_sd": s_part.std(0) + 1e-3,
        "model_mu": m_part.mean(0), "model_sd": m_part.std(0) + 1e-3,
        "centroids": m_means, "dominant": dom,
    }


def source_pixels(image: bytes, mask: Optional[bytes] = None, box: Optional[Dict[str, int]] = None, white: int = 235) -> np.ndarray:
    """The object's pixels in the photo the model was made from: under the mask, else the non-white ones (in the box)."""
    from PIL import Image

    img = Image.open(io.BytesIO(image))
    img.load()
    alpha = np.asarray(img.getchannel("A")) if img.mode in ("RGBA", "LA") else None
    rgb = np.asarray(img.convert("RGB"))
    keep = np.ones(rgb.shape[:2], bool) if alpha is None else alpha > 127
    if mask is not None:
        m = Image.open(io.BytesIO(mask)).convert("L").resize((rgb.shape[1], rgb.shape[0]))
        keep &= np.asarray(m) > 127
    else:
        keep &= rgb.min(axis=2) < white
        if box:
            region = np.zeros_like(keep)
            region[box["y_min"]:box["y_max"] + 1, box["x_min"]:box["x_max"] + 1] = True
            keep &= region
    return rgb[keep]


def _base_textures(glb: Glb) -> List[Tuple[int, int, int, List[float]]]:
    """(material index, image index, texcoord set, baseColorFactor) for every material with a colour texture."""
    out = []
    textures = glb.doc.get("textures") or []
    for mi, mat in enumerate(glb.doc.get("materials") or []):
        pbr = mat.get("pbrMetallicRoughness") or {}
        ref = pbr.get("baseColorTexture")
        if not ref or ref.get("index") is None or ref["index"] >= len(textures):
            continue
        src = textures[ref["index"]].get("source")
        if src is None:
            continue
        out.append((mi, src, ref.get("texCoord", 0), (pbr.get("baseColorFactor") or [1, 1, 1, 1])[:3]))
    return out


def _decode(glb: Glb, image_index: int):
    from PIL import Image

    im = (glb.doc.get("images") or [])[image_index]
    if im.get("bufferView") is None:
        return None
    img = Image.open(io.BytesIO(glb.views[im["bufferView"]]))
    img.load()
    return img


def _world_primitives(glb: Glb):
    """(world positions, uv or None, triangle indices, material index) for every triangle primitive."""
    doc = glb.doc
    nodes, meshes = doc.get("nodes") or [], doc.get("meshes") or []
    scenes = doc.get("scenes") or []
    roots = scenes[doc.get("scene", 0)].get("nodes", []) if scenes else list(range(len(nodes)))
    stack = [(i, np.eye(4)) for i in roots]
    while stack:
        i, parent = stack.pop()
        node = nodes[i]
        m = parent @ _node_matrix(node)
        for prim in (meshes[node["mesh"]].get("primitives", []) if "mesh" in node else []):
            attrs = prim.get("attributes", {})
            if prim.get("mode", 4) != 4 or attrs.get("POSITION") is None:
                continue
            pos = glb.accessor(attrs["POSITION"])
            mat = prim.get("material")
            tc = 0
            if mat is not None:
                ref = ((doc.get("materials") or [])[mat].get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}
                tc = ref.get("texCoord", 0)
            uv = glb.accessor(attrs[f"TEXCOORD_{tc}"]) if f"TEXCOORD_{tc}" in attrs else None
            idx = glb.accessor(prim["indices"]) if "indices" in prim else (np.arange(len(pos))[:, None] if pos is not None else None)
            if pos is None or idx is None:
                raise ValueError("compressed geometry")
            world = (m @ np.c_[pos[:, :3], np.ones(len(pos))].T).T[:, :3]
            tris = idx.astype(np.int64).ravel()
            yield world, uv, tris[: len(tris) // 3 * 3].reshape(-1, 3), mat
        stack.extend((c, m) for c in node.get("children", []))


def render_lab(glb: Glb, size: int = _RENDER_PX, yaws: Sequence[float] = (-30.0, 30.0), pitch: float = 15.0) -> Optional[np.ndarray]:
    """Lab of what a camera in front of the model sees (front = +Z, as the scene places it), like the photo did.

    A painter's-order flat render: each triangle takes the texel under its centroid. Crude, but it weighs
    colour by visible area, so a black back panel the photo never showed does not count.
    """
    from PIL import Image, ImageDraw

    tex = {mi: (np.asarray(_decode(glb, ii).convert("RGB")).astype(np.float64) * np.array(f)) for mi, ii, _tc, f in _base_textures(glb) if _decode(glb, ii) is not None}
    flat = {mi: np.array(((m.get("pbrMetallicRoughness") or {}).get("baseColorFactor") or [1, 1, 1, 1])[:3]) * 255
            for mi, m in enumerate(glb.doc.get("materials") or [])}
    tris, cols = [], []
    for world, uv, idx, mat in _world_primitives(glb):
        tris.append(world[idx])
        if mat in tex and uv is not None:
            t = tex[mat]
            c = uv[idx].mean(1)
            px = np.clip((c[:, 0] % 1.0) * t.shape[1], 0, t.shape[1] - 1).astype(int)
            py = np.clip((c[:, 1] % 1.0) * t.shape[0], 0, t.shape[0] - 1).astype(int)
            cols.append(t[py, px])
        else:
            cols.append(np.tile(flat.get(mat, np.full(3, 204.0)), (len(idx), 1)))
    if not tris:
        return None
    tri, col = np.concatenate(tris), np.clip(np.concatenate(cols), 0, 255).astype(np.uint8)
    if len(tri) > 400000:
        keep = np.linspace(0, len(tri) - 1, 400000).astype(int)
        tri, col = tri[keep], col[keep]
    tri = tri - (tri.reshape(-1, 3).min(0) + tri.reshape(-1, 3).max(0)) / 2
    out = []
    for yaw in yaws:
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        rot = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.eye(3)
        rot = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ rot
        v = tri @ rot.T
        span = max(np.ptp(v[..., 0]), np.ptp(v[..., 1]), 1e-6)
        xy = (v[..., :2] / span * 0.9 + 0.5) * size
        xy[..., 1] = size - xy[..., 1]
        order = np.argsort(v[..., 2].mean(1))
        canvas = Image.new("RGB", (size, size), (255, 0, 255))
        hit = Image.new("L", (size, size), 0)
        draw, dh = ImageDraw.Draw(canvas), ImageDraw.Draw(hit)
        for i in order:
            pts = [tuple(p) for p in xy[i]]
            c = tuple(int(x) for x in col[i])
            draw.polygon(pts, fill=c)
            dh.polygon(pts, fill=255)
        rgb = np.asarray(canvas).reshape(-1, 3)
        out.append(rgb[np.asarray(hit).ravel() > 0])
    seen = np.concatenate(out)
    return srgb_to_lab(seen) if len(seen) else None


def model_lab(glb: Glb) -> Optional[np.ndarray]:
    try:
        return render_lab(glb)
    except (ValueError, KeyError, IndexError):
        return None


def transfer(lab: np.ndarray, tex_mu, tex_sd, src_mu, src_sd, centroids: np.ndarray, dominant: int) -> np.ndarray:
    """Move the dominant colour cluster onto the photo's; texels nearer another cluster (legs, seams) stay put."""
    shift = np.clip(src_mu - tex_mu, [-_MAX_L_SHIFT, -_MAX_AB_SHIFT, -_MAX_AB_SHIFT], [_MAX_L_SHIFT, _MAX_AB_SHIFT, _MAX_AB_SHIFT])
    scale = np.ones(3)
    scale[1:] = np.clip(src_sd[1:] / tex_sd[1:], *_STD_SCALE)
    d = np.sqrt((((lab[:, None, :] - centroids[None]) * _L_WEIGHT) ** 2).sum(-1))
    d_dom = d[:, dominant]
    d_other = np.delete(d, dominant, axis=1).min(1) if len(centroids) > 1 else np.full(len(lab), np.inf)
    w = np.clip(d_other / (d_dom + d_other + 1e-9) * 2 - 0.5, 0, 1)[:, None]
    moved = (lab - tex_mu) * scale + tex_mu + shift
    return lab + (moved - lab) * w


def correct_colour(glb: Glb, source_rgb: np.ndarray) -> Dict[str, Any]:
    """Measure ΔE2000 between the photo's dominant colour and the model's, and repaint the texture when it drifted."""
    if len(source_rgb) < 200:
        return {"measured": False, "reason": "too little of the object is visible in the photo to read its colour"}
    tex = model_lab(glb)
    if tex is None or len(tex) < 200:
        return {"measured": False, "reason": "the model has no colour texture to compare"}
    pair = matched_dominant(srgb_to_lab(source_rgb.reshape(-1, 3)), tex)
    src_mu, src_sd, tex_mu, tex_sd = pair["src_mu"], pair["src_sd"], pair["model_mu"], pair["model_sd"]
    cent, dom = pair["centroids"], pair["dominant"]
    before = delta_e2000(src_mu, tex_mu)
    report: Dict[str, Any] = {"measured": True, "delta_e_before": round(before, 1), "corrected": False}
    after = before
    if before > COLOUR_CORRECT_AT:
        for _mi, ii, _tc, factor in _base_textures(glb):
            img = _decode(glb, ii)
            if img is None:
                continue
            has_alpha = img.mode in ("RGBA", "LA", "PA")
            rgba = np.asarray(img.convert("RGBA"))
            f = np.clip(np.array(factor, dtype=np.float64), 1e-3, None)
            flat = rgba[..., :3].reshape(-1, 3)
            out = np.empty_like(flat)
            for s in range(0, len(flat), 1 << 20):
                seen = np.clip(flat[s:s + (1 << 20)] * f, 0, 255)
                moved = lab_to_srgb(transfer(srgb_to_lab(seen), tex_mu, tex_sd, src_mu, src_sd, cent, dom))
                out[s:s + (1 << 20)] = np.clip(moved / f, 0, 255).astype(np.uint8)
            _store_image(glb, ii, out.reshape(rgba.shape[0], rgba.shape[1], 3), rgba[..., 3] if has_alpha else None)
        after = delta_e2000(src_mu, matched_dominant(srgb_to_lab(source_rgb.reshape(-1, 3)), model_lab(glb))["model_mu"])
        report["corrected"] = True
    report["delta_e_after"] = round(after, 1)
    report["warning"] = COLOUR_WARNING if after > COLOUR_WARN_AT else None
    return report


def _store_image(glb: Glb, image_index: int, rgb: np.ndarray, alpha: Optional[np.ndarray]) -> None:
    from PIL import Image

    im = glb.doc["images"][image_index]
    out = io.BytesIO()
    if alpha is not None and alpha.min() < 255:
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(out, "PNG", optimize=True)
        im["mimeType"] = "image/png"
    else:
        Image.fromarray(rgb, "RGB").save(out, "PNG")
        im["mimeType"] = "image/png"
    glb.views[im["bufferView"]] = out.getvalue()


def slim_textures(glb: Glb, max_px: int = 2048, quality: int = 88) -> int:
    """Re-encode opaque embedded textures as JPEG at most `max_px` wide: a premium engine ships 4K PNGs."""
    from PIL import Image

    done: set = set()
    for im in glb.doc.get("images") or []:
        bv = im.get("bufferView")
        if bv is None or bv in done:
            continue
        raw = glb.views[bv]
        img = Image.open(io.BytesIO(raw))
        img.load()
        if img.mode in ("RGBA", "LA", "PA") and img.getchannel("A").getextrema()[0] < 255:
            continue
        img = img.convert("RGB")
        if max(img.size) > max_px:
            img.thumbnail((max_px, max_px), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, "JPEG", quality=quality, optimize=True)
        if out.tell() < len(raw):
            glb.views[bv] = out.getvalue()
            im["mimeType"] = "image/jpeg"
            done.add(bv)
    return len(done)
