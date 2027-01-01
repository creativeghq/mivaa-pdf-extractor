"""Object → 3D: turn an object photo into a textured GLB mesh on fal and store it.

Every model is SAM 3D Objects unless the caller paid for Premium Generation, which runs Rodin 2.5
(sharper, ~20x the cost) and only on a product photo on white, since it cannot be told WHICH object to build.
Every GLB then passes `glb_post`: not-metal defaults, the shape gate, colour correction, slimmer textures.
The edge function `object-3d` owns auth, credits and the claim on the library row; this route only runs the
model and writes the result back onto that row.
"""

import asyncio
import base64
import hashlib
import io
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Dict, Literal, Optional
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config.ai_pricing import AIPricingConfig
from app.dependencies import require_trusted_service
from app.modules._core.cost_logger import CostAttribution, log_external_call
from app.services.core.supabase_client import get_supabase_client
from app.services.generation import described_model, glb_post
from app.services.integrations.platform_secret_resolver import require_secret

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/internal/object3d", tags=["object-3d"])

BUCKET = "generation-images"
FAL_QUEUE = "https://queue.fal.run"
DEADLINE_S = 780
POLL_S = 4
MAX_GLB_BYTES = 80 * 1024 * 1024
PREMIUM_MAX_INPUT_BYTES = 6 * 1024 * 1024
PREMIUM_MESH = "150K Triangle"
_TASKS: set = set()


@dataclass(frozen=True)
class Engine:
    model_key: str
    endpoint: str
    label: str


SAM3D = Engine("sam-3d-objects", "fal-ai/sam-3/3d-objects", "SAM 3D")
PREMIUM = Engine("rodin-v25", "fal-ai/hyper3d/rodin/v2.5", "Rodin 3D")


class GenerateBody(BaseModel):
    target: Literal["product", "variant", "scene_object"]
    row_id: str
    image_path: str
    out_path: str
    mask_path: Optional[str] = None
    prompt: Optional[str] = None
    product_id: Optional[str] = None
    size_m: Optional[Dict[str, float]] = None
    fit_size_m: Optional[Dict[str, float]] = None
    refund: Optional[Dict[str, Any]] = None
    link_object_id: Optional[str] = None
    model_finish: Optional[str] = None
    clean_background: bool = False
    premium: bool = False
    previous_path: Optional[str] = None


def fal_input(image_url: str, mask_url: Optional[str], prompt: Optional[str], box: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The SAM 3D body: a mask, else a box, else a prompt. fal segments "car" when given none, so that is refused."""
    body: Dict[str, Any] = {"image_url": image_url, "seed": 42, "export_textured_glb": True}
    if mask_url:
        body["mask_urls"] = [mask_url]
    elif box:
        body["box_prompts"] = [box]
    elif prompt and prompt.strip():
        body["prompt"] = prompt.strip()[:120]
    else:
        raise ValueError("A 3D model needs either a mask or a prompt naming the object.")
    return body


def premium_input(image_url: str, size: Optional[Dict[str, float]], prompt: Optional[str]) -> Dict[str, Any]:
    """Rodin 2.5 with PBR at 150k triangles. `bbox_condition` is an object in whole units (cm here; x = width,
    y = height, z = length), and it is what holds the piece to its stated proportions.
    """
    body: Dict[str, Any] = {
        "image_urls": [image_url], "geometry_file_format": "glb", "material": "PBR",
        "tier": "Gen-2.5-High", "quality_mesh_option": PREMIUM_MESH,
    }
    if prompt and prompt.strip():
        body["prompt"] = prompt.strip()[:200]
    dims = stated_size(size)
    if dims:
        body["bbox_condition"] = {
            "width": max(1, min(2048, round(dims["width_m"] * 100))),
            "height": max(1, min(2048, round(dims["height_m"] * 100))),
            "length": max(1, min(2048, round(dims["depth_m"] * 100))),
        }
    return body


def foreground_box(image_bytes: bytes, white: int = 235) -> Optional[Dict[str, int]]:
    """Pixel box around everything that is not the white studio background of a clean shot."""
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    fg = img.point(lambda v: 255 if v < white else 0)
    bbox = fg.getbbox()
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    return {"x_min": x0, "y_min": y0, "x_max": x1 - 1, "y_max": y1 - 1}


def is_clean_shot(image_bytes: bytes, white: int = 235, band: float = 0.04, share: float = 0.92) -> bool:
    """A packshot: the frame's outer band is studio white, so the photo holds the one object and nothing else."""
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    w, h = img.size
    bw, bh = max(1, int(w * band)), max(1, int(h * band))
    strips = [img.crop((0, 0, w, bh)), img.crop((0, h - bh, w, h)), img.crop((0, 0, bw, h)), img.crop((w - bw, 0, w, h))]
    total = sum(s.size[0] * s.size[1] for s in strips)
    bright = sum(sum(s.point(lambda v: 1 if v >= white else 0).histogram()[1:2]) for s in strips)
    has_object = foreground_box(image_bytes, white) is not None
    return has_object and bright / total >= share


class PremiumNotPossible(ValueError):
    """Premium was paid for and cannot be honoured; the run fails and is refunded rather than silently made with SAM."""


def choose_engine(body: GenerateBody, image_bytes: Optional[bytes]) -> Engine:
    """SAM 3D unless the caller paid for Premium, which is Rodin and only works on one product on white."""
    if not body.premium:
        return SAM3D
    if body.target == "scene_object" or body.mask_path or not image_bytes:
        raise PremiumNotPossible("Premium Generation works from a product photo, not from a piece of a room.")
    if len(image_bytes) > PREMIUM_MAX_INPUT_BYTES:
        raise PremiumNotPossible("Premium Generation takes a product photo up to 6 MB; this one is larger.")
    if not (body.clean_background or is_clean_shot(image_bytes)):
        raise PremiumNotPossible("Premium Generation needs a product photo on a plain white background; this photo has a scene behind the product. Use Make 3D instead.")
    return PREMIUM


class ModelRefused(RuntimeError):
    """The engine returned a mesh that must not be shown: the run fails, is refunded and the earlier piece stays."""


def finish_glb(raw: bytes, size: Optional[Dict[str, float]], photo: Optional[bytes], mask: Optional[bytes],
               box: Optional[Dict[str, int]]) -> tuple[bytes, Dict[str, Any]]:
    """Gate, correct and slim a generated GLB. Returns the bytes to store and what was measured on the way."""
    glb = glb_post.Glb.from_glb(raw)
    if glb is None:
        raise ModelRefused("The 3D engine returned a file that is not a GLB mesh.")
    report: Dict[str, Any] = {}
    extent = glb_post.mesh_extent(glb)
    if extent:
        report["extent_m"] = [round(v, 4) for v in extent]
        dims = stated_size(size)
        wrong = glb_post.shape_mismatch(extent, dims) if dims else None
        if wrong:
            raise ModelRefused(wrong)
    report["metal_defaults_fixed"] = glb_post.settle_materials(glb)
    if photo is not None:
        try:
            report["colour"] = glb_post.correct_colour(glb, glb_post.source_pixels(photo, mask, box))
        except Exception as e:  # noqa: BLE001
            report["colour"] = {"measured": False, "reason": f"colour check failed: {str(e)[:160]}", "warning": glb_post.COLOUR_WARNING}
    else:
        report["colour"] = {"measured": False, "reason": "no photo of the object alone to read its colour from"}
    glb_post.slim_textures(glb)
    return glb.write(), report


def slim_glb_textures(glb: bytes, max_px: int = 2048, quality: int = 88) -> bytes:
    """Re-encode opaque embedded textures as JPEG at most `max_px` wide; anything not a GLB is returned unchanged."""
    parsed = glb_post.Glb.from_glb(glb)
    if parsed is None or not glb_post.slim_textures(parsed, max_px, quality):
        return glb
    return parsed.write()


def stated_size(size: Optional[Dict[str, float]]) -> Dict[str, float]:
    """The product's real size in metres when a person stated one; a mesh from one photo has proportions, not scale."""
    try:
        dims = {f"{k}_m": float((size or {})[k]) for k in ("width", "depth", "height")}
    except (KeyError, TypeError, ValueError):
        return {}
    return dims if all(0.01 < v <= 20 for v in dims.values()) else {}


def is_fal_file_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return urlparse(url).scheme == "https" and (host == "fal.media" or host.endswith(".fal.media") or host.endswith(".fal.run"))


def unit_cost_usd(engine: Engine) -> float:
    row = AIPricingConfig._db_lookup(engine.model_key)
    if not row:
        raise RuntimeError(f"ai_model_pricing has no active '{engine.model_key}' row; the run cannot be priced.")
    return float(row["cost_per_unit"])


async def run_fal(client: httpx.AsyncClient, key: str, engine: Engine, payload: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    headers = {"Authorization": f"Key {key}"}
    sub = await client.post(f"{FAL_QUEUE}/{engine.endpoint}", json=payload, headers=headers)
    if sub.status_code != 200:
        raise RuntimeError(f"{engine.label} refused the job (HTTP {sub.status_code}): {sub.text[:300]}")
    job = sub.json()
    started = time.time()
    while True:
        st = await client.get(job["status_url"], headers=headers)
        if st.status_code not in (200, 202):
            raise RuntimeError(f"{engine.label} status check failed (HTTP {st.status_code}): {st.text[:300]}")
        if st.json().get("status") == "COMPLETED":
            break
        if time.time() - started > DEADLINE_S:
            raise RuntimeError(f"{engine.label} did not finish within {DEADLINE_S // 60} minutes.")
        await asyncio.sleep(POLL_S)
    res = await client.get(job["response_url"], headers=headers)
    if res.status_code != 200:
        raise RuntimeError(f"{engine.label} failed (HTTP {res.status_code}): {res.text[:300]}")
    return job.get("request_id", ""), res.json()


async def fetch_glb(client: httpx.AsyncClient, engine: Engine, out: Dict[str, Any]) -> bytes:
    url = ((out.get("model_glb") or out.get("model_mesh") or {}).get("url")) or ""
    if not is_fal_file_url(url):
        raise RuntimeError(f"{engine.label} returned no mesh file.")
    res = await client.get(url, follow_redirects=False)
    if res.status_code != 200:
        raise RuntimeError(f"The mesh could not be downloaded (HTTP {res.status_code}).")
    data = res.content
    if len(data) > MAX_GLB_BYTES or data[:4] != b"glTF":
        raise RuntimeError(f"{engine.label} returned a file that is not a usable GLB mesh.")
    return data


def _mark(target: str, row_id: str, fields: Dict[str, Any]) -> None:
    sb = get_supabase_client().client
    if target == "product":
        sb.table("product_3d_models").update(fields).eq("id", row_id).execute()
    elif target == "variant":
        sb.table("product_3d_model_variants").update(fields).eq("id", row_id).execute()
    else:
        sb.table("floor_plan_objects").update(fields).eq("id", row_id).execute()


def _refund(refund: Optional[Dict[str, Any]], reason: str, target: str, row_id: str) -> None:
    if not refund or not refund.get("user_id") or not refund.get("credits"):
        return
    try:
        get_supabase_client().client.rpc("refund_credits", {
            "p_user_id": refund["user_id"],
            "p_amount": refund["credits"],
            "p_operation_type": "object_3d_refund",
            "p_description": f"3D generation failed: {reason[:120]}",
            "p_metadata": {"target": target, "row_id": row_id, "refunds_transaction_id": refund.get("transaction_id")},
            "p_workspace_id": refund.get("workspace_id"),
        }).execute()
    except Exception as e:  # noqa: BLE001
        logger.error("object3d refund failed for %s %s: %r", target, row_id, e)


def _log_run(body: GenerateBody, engine: Engine, cost: float, success: bool, wall_s: float, request_id: str, error: Optional[str],
             charged: Optional[bool] = None) -> None:
    refund = body.refund or {}
    log_external_call(
        module_slug="scene-studio",
        operation_type="object_3d_generation",
        model_name=engine.model_key,
        raw_cost_usd=cost,
        attribution=CostAttribution(
            subject_key="object_3d_row_id", subject_id=body.row_id,
            user_id=refund.get("user_id"), workspace_id=refund.get("workspace_id"), product_id=body.product_id,
        ),
        latency_ms=int(wall_s * 1000),
        extra_metadata={"target": body.target, "fal_request_id": request_id},
        success=success,
        error_message=error,
        provider_charged=success if charged is None else charged,
    )


async def _run(body: GenerateBody) -> None:
    started = time.time()
    request_id = ""
    cost = 0.0
    charged = False
    engine = PREMIUM if body.premium else SAM3D
    try:
        key = require_secret("FAL_KEY")
        store = get_supabase_client().client.storage.from_(BUCKET)
        image = await asyncio.to_thread(store.download, body.image_path)
        mask = await asyncio.to_thread(store.download, body.mask_path) if body.mask_path else None
        engine = choose_engine(body, image)
        cost = unit_cost_usd(engine)
        image_url = store.get_public_url(body.image_path)
        size = body.size_m or body.fit_size_m
        packshot = not body.mask_path and (body.clean_background or is_clean_shot(image))
        box = foreground_box(image) if packshot else None
        if engine is PREMIUM:
            payload = premium_input(image_url, size, body.prompt)
        else:
            payload = fal_input(image_url, store.get_public_url(body.mask_path) if body.mask_path else None, body.prompt, box)
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0)) as client:
            request_id, out = await run_fal(client, key, engine, payload)
            raw = await fetch_glb(client, engine, out)
        charged = True
        photo = image if (mask is not None or packshot) else None
        glb, checks = await asyncio.to_thread(finish_glb, raw, size, photo, mask, box)
        await asyncio.to_thread(store.upload, body.out_path, glb, {"content-type": "model/gltf-binary", "upsert": "true"})
        wall_s = round(time.time() - started, 1)
        _log_run(body, engine, cost, True, wall_s, request_id, None)
        quality = {
            "bytes": len(glb), "raw_bytes": len(raw), "fal_request_id": request_id,
            "objects": len(out.get("metadata") or []), "wall_s": wall_s, **checks,
        }
        now = datetime.now(timezone.utc).isoformat()
        if body.target in ("product", "variant"):
            _mark(body.target, body.row_id, {
                "status": "ready", "storage_path": body.out_path, "file_size_bytes": len(glb),
                "generator": engine.model_key, "generator_version": engine.endpoint, "quality": quality, "error": None,
                **(stated_size(body.size_m) if body.target == "product" else {}),
            })
            if body.link_object_id:
                _mark("scene_object", body.link_object_id, {
                    "model_status": "ready", "model_storage_path": body.out_path, "model_error": None,
                    "model_finish": body.model_finish, "model_updated_at": now, "model_quality": quality,
                })
        else:
            _mark("scene_object", body.row_id, {
                "model_status": "ready", "model_storage_path": body.out_path, "model_error": None,
                "model_finish": body.model_finish, "model_updated_at": now, "model_quality": quality,
            })
        logger.info("object3d %s %s ready via %s %s", body.target, body.row_id, engine.model_key, quality)
    except Exception as e:  # noqa: BLE001
        logger.warning("object3d %s %s failed: %r", body.target, body.row_id, e)
        msg = str(e)[:500]
        _log_run(body, engine, cost, False, time.time() - started, request_id, msg, charged)
        _refund(body.refund, msg, body.target, body.row_id)
        if body.previous_path and body.target in ("product", "variant"):
            _mark(body.target, body.row_id, {"status": "ready", "storage_path": body.previous_path, "error": msg})
            if body.link_object_id:
                _mark("scene_object", body.link_object_id, {
                    "model_status": "ready", "model_storage_path": body.previous_path, "model_error": msg,
                    "model_updated_at": datetime.now(timezone.utc).isoformat(),
                })
        elif body.target in ("product", "variant"):
            _mark(body.target, body.row_id, {"status": "failed", "error": msg})
            if body.link_object_id:
                _mark("scene_object", body.link_object_id, {"model_status": "failed", "model_error": msg})
        elif body.previous_path:
            _mark("scene_object", body.row_id, {
                "model_status": "ready", "model_storage_path": body.previous_path, "model_error": msg,
                "model_updated_at": datetime.now(timezone.utc).isoformat(),
            })
        else:
            _mark("scene_object", body.row_id, {"model_status": "failed", "model_error": msg})


def _safe_path(path: Optional[str]) -> bool:
    return path is None or (bool(path) and ".." not in path and not path.startswith("/"))


@router.post("/generate", status_code=202)
async def generate(body: GenerateBody, _caller: Optional[Dict[str, Any]] = Depends(require_trusted_service)):
    if not body.image_path or not all(_safe_path(p) for p in (body.image_path, body.out_path, body.mask_path, body.previous_path)):
        raise HTTPException(status_code=400, detail="bad path")
    if not body.out_path.endswith(".glb"):
        raise HTTPException(status_code=400, detail="out_path must be a .glb")
    task = asyncio.create_task(_run(body))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return {"accepted": True}


class DescribedBody(BaseModel):
    row_id: str
    description: str = Field(min_length=3, max_length=600)
    kind: str
    size_mm: Dict[Literal["width", "depth", "height"], float]
    colour_hex: Optional[str] = None
    out_path: str
    model_finish: Optional[str] = None
    previous_path: Optional[str] = None
    refund: Optional[Dict[str, Any]] = None


def _offer_to_library(made: "described_model.Made", kind: str, size_mm: Dict[str, float]) -> None:
    """A generic piece waits, switched off, for the operator to let every workspace use it."""
    sb = get_supabase_client().client
    piece = str(uuid.uuid4())
    prefix = f"scene-library/index/generated/{piece}/"
    store = sb.storage.from_(BUCKET)
    store.upload(f"{prefix}model.glb", made.glb, {"content-type": "model/gltf-binary"})
    store.upload(f"{prefix}preview.jpg", base64.b64decode(made.views["front_right"]), {"content-type": "image/jpeg"})
    url = store.get_public_url(f"{prefix}model.glb").split("?")[0]
    sb.table("scene_library_models").insert({
        "id": piece, "source": "generated", "source_id": piece, "revision": hashlib.sha1(made.glb, usedforsecurity=False).hexdigest(), "kinds": [kind],
        "label": made.label or kind.replace("_", " ").title(), "main_hex": made.main_hex,
        "width_mm": round(size_mm["width"]), "depth_mm": round(size_mm["depth"]), "height_mm": round(size_mm["height"]),
        "true_size": True, "turn_deg": 0, "triangles": made.measured["triangles"], "model_url": url, "source_url": url,
        "preview_url": store.get_public_url(f"{prefix}preview.jpg").split("?")[0], "storage_prefix": prefix,
        "license": "Made-Here", "authors": ["Made from a description"], "is_active": False,
    }).execute()


async def _run_described(body: DescribedBody) -> None:
    from app.services.utilities.prompt_registry import load_prompt

    started = time.time()
    workspace_id = (body.refund or {}).get("workspace_id")
    now = lambda: datetime.now(timezone.utc).isoformat()  # noqa: E731
    try:
        made = await described_model.make(
            body.description, body.size_mm, body.colour_hex,
            writer_prompt=await load_prompt("generation", "described_model", subcategory="write"),
            judge_prompt=await load_prompt("generation", "described_model", subcategory="judge"),
            ask=partial(described_model.ask_claude, workspace_id), build=described_model.build_piece,
        )
        if made.status != "made" or not made.glb:
            raise ModelRefused(made.reason or "The piece did not pass its check.")
        store = get_supabase_client().client.storage.from_(BUCKET)
        await asyncio.to_thread(store.upload, body.out_path, made.glb, {"content-type": "model/gltf-binary", "upsert": "true"})
        quality = {
            "bytes": len(made.glb), "wall_s": round(time.time() - started, 1), "made_from": "description", "description": body.description,
            "triangles": made.measured["triangles"], "tries": made.tries,
        }
        _mark("scene_object", body.row_id, {
            "model_status": "ready", "model_storage_path": body.out_path, "model_error": None,
            "model_finish": body.model_finish, "model_updated_at": now(), "model_quality": quality,
        })
        logger.info("described model %s ready after %d tries", body.row_id, len(made.tries))
    except Exception as e:  # noqa: BLE001
        logger.warning("described model %s failed: %r", body.row_id, e)
        msg = str(e)[:500]
        _refund(body.refund, msg, "scene_object", body.row_id)
        _mark("scene_object", body.row_id, {
            "model_status": "ready" if body.previous_path else "failed", "model_error": msg, "model_updated_at": now(),
            **({"model_storage_path": body.previous_path} if body.previous_path else {}),
        })
        return
    if made.generic and body.kind not in ("other", "appliance"):
        try:
            await asyncio.to_thread(_offer_to_library, made, body.kind, body.size_mm)
        except Exception as e:  # noqa: BLE001
            logger.error("described model %s was not offered to the library: %r", body.row_id, e)


@router.post("/described", status_code=202)
async def described(body: DescribedBody, _caller: Optional[Dict[str, Any]] = Depends(require_trusted_service)):
    if not body.out_path.endswith(".glb") or not _safe_path(body.out_path) or not _safe_path(body.previous_path):
        raise HTTPException(status_code=400, detail="bad path")
    if set(body.size_mm) != {"width", "depth", "height"} or not all(10 < v <= 20_000 for v in body.size_mm.values()):
        raise HTTPException(status_code=400, detail="size_mm needs width, depth and height")
    task = asyncio.create_task(_run_described(body))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return {"accepted": True}
