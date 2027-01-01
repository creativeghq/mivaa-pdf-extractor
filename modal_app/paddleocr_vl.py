"""Modal deployment: PaddleOCR-VL as the catalog pipeline's structural-pass host."""

import base64
import io
import os

import modal

# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #
GPU = os.environ.get("PADDLEOCR_GPU", "A10G")               # 24 GB; VLM ~2-4 GB + small detector
CUDA_TAG = os.environ.get("PADDLEOCR_CUDA_TAG", "12.6.3-devel-ubuntu22.04")  # matches cu126 wheel
SCALEDOWN_WINDOW = int(os.environ.get("PADDLEOCR_SCALEDOWN_WINDOW", "180"))  # idle → $0; cheapest of 60-600 on a replay of a 590-page job (longest quiet gap 134s)
MIN_CONTAINERS = int(os.environ.get("PADDLEOCR_MIN_CONTAINERS", "0"))        # 0 = scale-to-zero
MAX_CONTAINERS = int(os.environ.get("PADDLEOCR_MAX_CONTAINERS", "8"))        # autoscale ceiling
# A GPU container runs inferences SERIALLY (one VLM), so to parallelise Stage 1.5
# across GPUs Modal must SPREAD load to new containers — that only happens when a
# container's in-flight count hits max_inputs. Keep this LOW (2) so N concurrent
# /parse calls fan out to ~N/2 containers instead of queueing on one GPU. 2 (not 1)
# leaves a slot so a /health probe never waits a full parse behind in-flight work.
MAX_CONCURRENT = int(os.environ.get("PADDLEOCR_MAX_CONCURRENT", "2"))
PADDLE_VERSION = os.environ.get("PADDLEOCR_PADDLE_VERSION", "3.2.1")
# Below paddlex's own 4096 on purpose: a larger cap let page 33 loop. Long tables are repaired
# downstream (band re-run, then the Claude table reader), not by a bigger cap.
PARSE_MAX_NEW_TOKENS = int(os.environ.get("PADDLEOCR_MAX_NEW_TOKENS", "2048"))
# Both default to False in paddlex's PaddleOCR-VL-1.6.yaml: a chart region came back EMPTY, and a photo
# block is never sent to the VLM, so a product name printed across a photo was read by nothing.
USE_CHART_RECOGNITION = os.environ.get("PADDLEOCR_CHART_RECOGNITION", "1") != "0"
USE_OCR_FOR_IMAGE_BLOCK = os.environ.get("PADDLEOCR_OCR_IMAGE_BLOCKS", "1") != "0"
SCORE_MATCH_IOU = 0.5
CAP_SUSPECT_CHARS_PER_TOKEN = 2.7
CAP_SUSPECT_SHARE = 0.9


def truncation_suspected(content, cap=PARSE_MAX_NEW_TOKENS):
    return len(content or "") >= cap * CAP_SUSPECT_CHARS_PER_TOKEN * CAP_SUSPECT_SHARE


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detector_score(bbox, label, det_boxes):
    """(score, source) for one parsed block from the PP-DocLayoutV3 boxes it came from.

    `parsing_res_list` carries no score; `layout_det_res.boxes` does. A block that merge_blocks
    built from several boxes takes the LOWEST of them, so a merge never reads surer than its parts.
    None means unmatched, never a default.
    """
    same = [d for d in det_boxes if str(d.get("label")) == label and d.get("score") is not None]
    best = max(same, key=lambda d: _iou(bbox, d["coordinate"]), default=None)
    if best is not None and _iou(bbox, best["coordinate"]) >= SCORE_MATCH_IOU:
        return float(best["score"]), "detector"
    inside = [
        d for d in same
        if bbox[0] <= (d["coordinate"][0] + d["coordinate"][2]) / 2 <= bbox[2]
        and bbox[1] <= (d["coordinate"][1] + d["coordinate"][3]) / 2 <= bbox[3]
    ]
    if inside:
        return min(float(d["score"]) for d in inside), "detector_merged"
    return None, None


# The `paddleocr` package version, PINNED. This used to be unpinned, which meant
# the model actually serving traffic was "whatever PyPI resolved the last time
# Modal rebuilt this image" — and since the resolved layer is cached and the
# weights live in a persistent volume, nothing here or in MIVAA could answer
# "which version is in production?". Every other dependency in this image was
# already pinned; the model was the one that floated.
PADDLEOCR_VERSION = os.environ.get("PADDLEOCR_PKG_VERSION", "3.6.0")
# paddleocr 3.6.0 requires `paddlex>=3.6.0,<3.7.0`, and the pipeline itself lives in paddlex, so the
# model code still floated with the paddleocr pin in place.
PADDLEX_VERSION = os.environ.get("PADDLEOCR_PADDLEX_VERSION", "3.6.1")

# The PaddleOCR-VL model generation, stated EXPLICITLY rather than inherited from
# the package default. Accepted: "v1" | "v1.5" | "v1.6". v1.6 scores 96.33 on
# OmniDocBench v1.6 vs v1.5's 94.5, and is the same architecture at the same cost
# (0.9B, NaViT + ERNIE-4.5-0.3B) — the gain is data engine + post-training, so
# nothing downstream changes: same region boxes, same labels, same reading order.
PIPELINE_VERSION = os.environ.get("PADDLEOCR_PIPELINE_VERSION", "v1.6")

# Build: CUDA devel base + standalone Python, paddlepaddle-gpu from Paddle's cu126
# index, then paddleocr[doc-parser] (the PaddleOCR-VL pipeline) from PyPI.
def _settings():
    return {
        "max_new_tokens": PARSE_MAX_NEW_TOKENS,
        "chart_recognition": USE_CHART_RECOGNITION,
        "ocr_image_blocks": USE_OCR_FOR_IMAGE_BLOCK,
        "paddlex_version": PADDLEX_VERSION,
    }


image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_TAG}", add_python="3.11")
    .entrypoint([])
    .apt_install("libgl1", "libglib2.0-0", "libgomp1", "ccache")
    .pip_install(
        f"paddlepaddle-gpu=={PADDLE_VERSION}",
        index_url="https://www.paddlepaddle.org.cn/packages/stable/cu126/",
    )
    # paddle needs numpy 1.x, so the pins resolve WITH paddleocr: a later layer that
    # downgraded numpy left pandas 3.x (needs numpy>=2) unimportable and crash-looped
    # every container at startup.
    .pip_install(
        f"paddleocr[doc-parser]=={PADDLEOCR_VERSION}",
        f"paddlex[genai-client,ocr]=={PADDLEX_VERSION}",
        "fastapi[standard]",
        "pillow",
        "numpy==1.26.4",
        "scipy==1.11.4",
        "pandas==2.2.3",
    )
    # PaddleX caches downloaded models under ~/.paddlex; point it at the volume.
    .env({"PADDLE_PDX_CACHE_HOME": "/root/.paddlex"})
)

# Persist the downloaded PP-DocLayoutV3 + PaddleOCR-VL weights across cold starts.
weights = modal.Volume.from_name("paddleocr-weights", create_if_missing=True)

app = modal.App("paddleocr-vl")


@app.cls(
    image=image,
    gpu=GPU,
    scaledown_window=SCALEDOWN_WINDOW,
    min_containers=MIN_CONTAINERS,
    max_containers=MAX_CONTAINERS,
    timeout=600,
    volumes={"/root/.paddlex": weights},
    secrets=[modal.Secret.from_name("paddleocr-api-key")],
)
@modal.concurrent(max_inputs=MAX_CONCURRENT)
class PaddleService:
    @modal.enter()
    def load(self):
        """Load the full PaddleOCR-VL pipeline once per container (layout + VLM).

        CRITICAL: force the GPU. PaddleOCR pipelines default to CPU unless
        ``device="gpu"`` is set — a 0.9B VLM on CPU is minutes/page. We set the
        paddle device globally AND pass device to the pipeline, and log the GPU
        state so a silent CPU fallback is visible.
        """
        import paddle
        import paddleocr
        from paddleocr import PaddleOCRVL

        # Recorded here and served by /health so the running version is an
        # observable fact rather than a guess about a cached image layer.
        self.pkg_version = getattr(paddleocr, "__version__", "unknown")
        self.pipeline_version = PIPELINE_VERSION
        print(
            f"PADDLEOCR pkg={self.pkg_version} (pinned {PADDLEOCR_VERSION}) "
            f"pipeline_version={self.pipeline_version}"
        )

        print(
            f"PADDLE cuda_compiled={paddle.is_compiled_with_cuda()} "
            f"device={paddle.device.get_device()} "
            f"gpu_count={paddle.device.cuda.device_count()}"
        )
        try:
            paddle.set_device("gpu")
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ paddle.set_device(gpu) failed: {e}")
        print(f"PADDLE device after set = {paddle.device.get_device()}")

        # use_queues=False: the default 3-thread pipeline's VLM worker deadlocks at startup here.
        # This does NOT cure the other cold-start hang: a native op inside the VLM decode that never
        # returns (a GPU stall; see the warm-up recycle below).
        self.pipeline = PaddleOCRVL(
            device="gpu",
            use_queues=False,
            pipeline_version=PIPELINE_VERSION,
        )

        # Cold-start warmup. The first predict() is slow (>60s measured) and a recycle costs a ~9 min
        # Modal crash-loop back-off, so the budget is long; only a call that never returns recycles.
        # A wedged predict cannot recover in-process, so a longer budget only delays the same recycle.
        import threading as _th, time as _t, tempfile
        from PIL import Image, ImageDraw
        WARMUP_BUDGET = int(os.environ.get("PADDLEOCR_WARMUP_BUDGET", "90"))
        WARMUP_MAX_NEW_TOKENS = int(os.environ.get("PADDLEOCR_WARMUP_MAX_NEW_TOKENS", "48"))
        _w = {"ok": False, "err": None, "secs": None}

        def _run_warmup():
            try:
                im = Image.new("RGB", (400, 200), "white")
                ImageDraw.Draw(im).text((20, 80), "WARMUP 123", fill="black")
                with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tf:
                    im.save(tf.name, format="PNG")
                    t0 = _t.time()
                    _ = list(self.pipeline.predict(tf.name, use_queues=False, max_new_tokens=WARMUP_MAX_NEW_TOKENS))
                _w["secs"] = _t.time() - t0
                _w["ok"] = True
            except Exception as e:  # noqa: BLE001
                _w["err"] = repr(e)

        # A wedged predict dumps every thread's stack to the container log, so the hang is located
        # rather than guessed at; the GPU line says which node the start landed on.
        import faulthandler, subprocess, sys
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id,memory.used", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()
        except Exception as e:  # noqa: BLE001
            gpu = f"nvidia-smi failed: {e!r}"
        print(f"WARMUP gpu={gpu}", flush=True)
        faulthandler.dump_traceback_later(25, repeat=True, file=sys.stderr)
        wt = _th.Thread(target=_run_warmup, daemon=True)
        wt.start()
        wt.join(timeout=WARMUP_BUDGET)
        faulthandler.cancel_dump_traceback_later()
        if _w["ok"]:
            print(f"✅ warmup ok in {_w['secs']:.1f}s — PaddleOCR-VL ready", flush=True)
        elif _w["err"] is not None:
            # predict raised fast (not a wedge) — model loaded, stay up.
            print(f"⚠️ warmup raised (continuing): {_w['err']}", flush=True)
        else:
            raise RuntimeError(
                f"VLM warmup wedged >{WARMUP_BUDGET}s on this container — recycling"
            )

    def _parse_image(self, image_bytes: bytes):
        """Run the pipeline on one image; return (regions, width, height)."""
        import tempfile

        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        width, height = img.size

        # Pass a real file path — the most robust input form for the pipeline
        # (avoids RGB/BGR ndarray ambiguity that would corrupt OCR).
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tf:
            img.save(tf.name, format="PNG")
            outputs = list(self.pipeline.predict(
                tf.name, use_queues=False, max_new_tokens=PARSE_MAX_NEW_TOKENS,
                use_chart_recognition=USE_CHART_RECOGNITION,
                use_ocr_for_image_block=USE_OCR_FOR_IMAGE_BLOCK,
            ))

        regions = []
        for res in outputs:
            data = res.json if hasattr(res, "json") else res
            # Unwrap the {"res": {...}} envelope the pipeline emits.
            payload = data.get("res", data) if isinstance(data, dict) else {}
            try:
                det_boxes = [
                    {"label": b.get("label"), "score": b.get("score"),
                     "coordinate": [float(v) for v in b.get("coordinate")[:4]]}
                    for b in (res["layout_det_res"]["boxes"] or [])
                ]
            except Exception:  # noqa: BLE001 — scores are additive; a missing key leaves them None
                det_boxes = []
            for blk in payload.get("parsing_res_list", []) or []:
                bbox = blk.get("block_bbox") or blk.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                # Robust to keys that EXIST with a None value (dict.get returns
                # None, not the default, in that case) — that was a 500-bug.
                order = blk.get("block_order")
                if order is None:
                    order = blk.get("block_id")
                if order is None:
                    order = len(regions)
                content = blk.get("block_content") or blk.get("content") or ""
                label = str(blk.get("block_label") or blk.get("label") or "text")
                bbox_f = [float(v) for v in bbox]
                score, score_source = detector_score(bbox_f, label, det_boxes)
                polygon = blk.get("block_polygon_points")
                regions.append({
                    "bbox": bbox_f,   # pixel x0 y0 x1 y1
                    "label": label,
                    "score": score,
                    "score_source": score_source,
                    "polygon": [[float(x), float(y)] for x, y in polygon] if polygon else None,
                    "content": content,
                    "order": int(order),
                    "truncation_suspected": truncation_suspected(content),
                })
        regions.sort(key=lambda r: r["order"])
        return regions, width, height

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, Header, HTTPException
        from pydantic import BaseModel

        api_key = os.environ["PADDLEOCR_API_KEY"]
        api = FastAPI(title="paddleocr-vl")

        class ParseBody(BaseModel):
            image_b64: str
            mode: str = "page"  # "page" (structural pass) | "block" (per-crop OCR)

        def _auth(authorization):
            if authorization != f"Bearer {api_key}":
                raise HTTPException(status_code=401, detail="invalid bearer")

        @api.get("/health")
        def health():
            # `model` stays a constant for the existing MIVAA warmup probe;
            # the version fields are ADDITIVE so nothing downstream breaks.
            # Before this, /health answered with a hardcoded string, so the one
            # place that could have reported the running model version reported
            # a literal instead — the version was unknowable from outside.
            return {
                "status": "ok",
                "model": "paddleocr-vl",
                "pkg_version": getattr(self, "pkg_version", "unknown"),
                "pipeline_version": getattr(self, "pipeline_version", PIPELINE_VERSION),
                "settings": _settings(),
            }

        @api.post("/parse")
        def parse(body: ParseBody, authorization: str = Header(None)):
            _auth(authorization)
            try:
                image_bytes = base64.b64decode(body.image_b64)
            except Exception:
                raise HTTPException(status_code=400, detail="image_b64 not valid base64")
            regions, width, height = self._parse_image(image_bytes)
            if body.mode == "block":
                # Per-crop OCR: concatenate recognized text in reading order.
                text = "\n".join(r["content"] for r in regions if r.get("content")).strip()
                return {"text": text, "regions": regions, "width": width, "height": height}
            return {"regions": regions, "width": width, "height": height,
                    "max_new_tokens": PARSE_MAX_NEW_TOKENS, "settings": _settings()}

        return api
