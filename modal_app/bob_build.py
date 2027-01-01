"""Bob (github.com/Bndrwe/bob, MIT): builds a 3D model from a short script, for pieces no library has.

The scripts are written by a model, so they run only here: no network, CPU only, a fresh folder per call.
Auth: `Authorization: Bearer <PADDLEOCR_API_KEY>`, the bearer every Modal app of ours shares.
"""

from pathlib import Path

import modal

BOB_URL = "https://github.com/Bndrwe/bob/releases/download/v2.0/bob-linux-x86_64"
BOB_SHA256 = "71af3b9499a7317d2fe7a54bc8fb4265aeacd762840e30ea9346f1578d1b3aae"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .run_commands(
        f"curl -fsSL -o /usr/local/bin/bob {BOB_URL}",
        f"echo '{BOB_SHA256}  /usr/local/bin/bob' | sha256sum -c -",
        "chmod +x /usr/local/bin/bob",
    )
    .pip_install("fastapi==0.115.6", "pillow==12.3.0", "numpy==2.2.6")
    .add_local_dir(str(Path(__file__).parent / "bob_textures"), "/textures")
)

app = modal.App("bob-build")

# Front is -y in a Bob script; every view is drawn from the exported file, which is what a room shows.
VIEWS = {"front_left": (-0.62, -1.0, 0.42), "front_right": (0.62, -1.0, 0.42), "front": (0.0, -1.0, 0.06), "above": (0.35, -0.75, 1.0)}
FOV = 30


def run_bob(script: str) -> dict:
    """Build the script, then draw the exported GLB from four sides. `glb` is None when the script does not build."""
    import base64
    import io
    import json
    import math
    import os
    import shutil
    import subprocess
    import tempfile

    from PIL import Image

    def bob(cmd: list, keep: int = 6000) -> str:
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": work}
        try:
            r = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            return "error: the build took longer than 45 seconds"
        return (r.stdout + r.stderr)[:keep]

    work = tempfile.mkdtemp()
    try:
        for name in os.listdir("/textures"):
            shutil.copy(f"/textures/{name}", work)
        with open(f"{work}/piece.pipe", "w", encoding="utf-8") as f:
            f.write(script)
        log = bob(["bob", "eval", "--scene", "--out", "piece.glb", "piece.pipe"])
        if not os.path.exists(f"{work}/piece.glb"):
            return {"log": log, "glb": None, "views": {}, "measured": None}
        with open(f"{work}/piece.glb", "rb") as f:
            glb = lay_grain(f.read())
        with open(f"{work}/piece.glb", "wb") as f:
            f.write(glb)
        parts = list(json.loads(bob(["bob", "inspect", "--json", "piece.glb"], 200_000).split("\n")[0])["parts"].values())
        lo = [min(p["bbox_min"][i] for p in parts) for i in range(3)]
        hi = [max(p["bbox_max"][i] for p in parts) for i in range(3)]
        measured = {
            "width_m": round(hi[0] - lo[0], 4), "depth_m": round(hi[1] - lo[1], 4), "height_m": round(hi[2] - lo[2], 4),
            "triangles": sum(p["tris"] for p in parts), "open_parts": sum(1 for p in parts if not p["watertight"]),
        }
        mid = [(a + b) / 2 for a, b in zip(lo, hi)]
        reach = math.dist(lo, hi) / 2 / math.tan(math.radians(FOV / 2)) * 1.02
        views = {}
        for name, d in VIEWS.items():
            n = math.sqrt(sum(v * v for v in d))
            at = ",".join(f"{m + v / n * reach:.4f}" for m, v in zip(mid, d))
            look = ",".join(f"{m:.4f}" for m in mid)
            bob(["bob", "eval", "--render", f"{name}.png", _view(f"camera(({at}),({look}),fov={FOV})\nrender(size=(640,640),spp=32)", work)])
            if os.path.exists(f"{work}/{name}.png"):
                out = io.BytesIO()
                Image.open(f"{work}/{name}.png").convert("RGB").save(out, "JPEG", quality=85)
                views[name] = base64.b64encode(out.getvalue()).decode()
        return {"log": log, "glb": base64.b64encode(glb).decode(), "views": views, "measured": measured}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def lay_grain(glb: bytes) -> bytes:
    """Textured parts get their UVs again: 1 m per repeat, grain along the longest side of each board.

    The wood pictures have their grain running up. Bob packs its UVs like an atlas, so the grain of a board could run either way and at any scale.
    """
    import json
    import struct

    import numpy as np

    size = struct.unpack_from("<I", glb, 12)[0]
    doc = json.loads(glb[20:20 + size])
    blob = bytearray(glb[20 + size + 8:])
    kinds = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}

    def read(i: int) -> "np.ndarray":
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dt = np.dtype(kinds[a["componentType"]])
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride") or n * dt.itemsize
        rows = [np.frombuffer(blob, dt, n, start + k * stride) for k in range(a["count"])] if stride != n * dt.itemsize else None
        return np.array(rows) if rows else np.frombuffer(bytes(blob[start:start + a["count"] * n * dt.itemsize]), dt).reshape(-1, n)

    def write(values: "np.ndarray", kind: str, target: int) -> int:
        while len(blob) % 4:
            blob.append(0)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": values.nbytes, "target": target})
        blob.extend(values.tobytes())
        a = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(values), "type": kind}
        if kind == "VEC3":
            a.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        doc["accessors"].append(a)
        return len(doc["accessors"]) - 1

    for mesh in doc.get("meshes", []):
        for prim in mesh["primitives"]:
            material = doc["materials"][prim["material"]] if "material" in prim else {}
            if "baseColorTexture" not in material.get("pbrMetallicRoughness", {}):
                continue
            pos = read(prim["attributes"]["POSITION"]).astype(np.float32)
            tri = (read(prim["indices"]).ravel() if "indices" in prim else np.arange(len(pos))).reshape(-1, 3).astype(np.int64)
            board = _boards(pos, tri)
            corner = pos[tri]
            facing = np.abs(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])).argmax(1)
            uv = np.zeros((len(tri), 3, 2), np.float32)
            for b in np.unique(board):
                mine = board == b
                pts = corner[mine].reshape(-1, 3)
                order = np.argsort(-(pts.max(0) - pts.min(0)), kind="stable")
                for axis in range(3):
                    at = mine & (facing == axis)
                    along, across = [a for a in order if a != axis]
                    uv[at] = corner[at][:, :, [across, along]] + 0.37 * (b % 7)
            flat = tri.ravel()
            attributes = {"POSITION": write(pos[flat], "VEC3", 34962), "TEXCOORD_0": write(uv.reshape(-1, 2), "VEC2", 34962)}
            if "NORMAL" in prim["attributes"]:
                attributes["NORMAL"] = write(read(prim["attributes"]["NORMAL"]).astype(np.float32)[flat], "VEC3", 34962)
            prim["attributes"] = attributes
            prim.pop("indices", None)
    for sampler in doc.get("samplers", []):
        sampler.pop("wrapS", None)
        sampler.pop("wrapT", None)
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"][0]["byteLength"] = len(blob)
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    total = 12 + 8 + len(head) + 8 + len(blob)
    return struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)


def _boards(pos, tri):
    """Which separate solid each triangle belongs to: parts that share no point are different boards."""
    import numpy as np

    _, point = np.unique(np.round(pos, 5), axis=0, return_inverse=True)
    faces = point.ravel()[tri]
    label = np.arange(faces.max() + 1)
    while True:
        low = label[faces].min(1)
        new = label.copy()
        for k in range(3):
            np.minimum.at(new, faces[:, k], low)
        if (new == label).all():
            return label[faces[:, 0]]
        label = new


def _view(lines: str, work: str) -> str:
    with open(f"{work}/view.pipe", "w", encoding="utf-8") as f:
        f.write(f'load("piece.glb", parts=true)\n{lines}\n')
    return "view.pipe"


@app.function(image=image, cpu=4, memory=2048, timeout=240, block_network=True, max_containers=10, scaledown_window=2)
def build(script: str) -> dict:
    return run_bob(script)


@app.function(image=image, cpu=0.25, memory=512, timeout=300, max_containers=2, scaledown_window=5, secrets=[modal.Secret.from_name("paddleocr-api-key")])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    """The door: checks the bearer, then hands the script to `build`, which has no network and no secret."""
    import hmac
    import os

    from fastapi import Body, FastAPI, Header, HTTPException

    api = FastAPI(title="bob-build")
    key = os.environ["PADDLEOCR_API_KEY"]

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.post("/build")
    async def run(script: str = Body(embed=True, max_length=40_000), authorization: str = Header("")):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {key}".encode()):
            raise HTTPException(status_code=401, detail="invalid bearer")
        return await build.remote.aio(script)

    return api
