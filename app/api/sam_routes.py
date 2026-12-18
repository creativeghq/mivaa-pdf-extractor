"""SAM (Segment Anything) Mask Generation Routes"""

import base64
import io
import logging
import os
import asyncio
from datetime import datetime
from typing import List, Literal, Optional, Tuple

import httpx
from typing import Any, Dict
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from app.services.core.supabase_client import get_supabase_client
from app.utils.ssrf_guard import (
    MAX_IMAGE_BYTES,
    SSRFError,
    assert_safe_url,
    safe_fetch_bytes,
)
from app.dependencies import get_current_user, resolve_workspace_id
from app.utils.credit_metering import meter_operation as _meter, refund_operation as _refund
from app.services.utilities.prompt_registry import load_prompt, render
from app.services.utilities.replicate_requests import replicate_create_request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/segment", tags=["Segmentation"])


# ── Request / Response schemas ────────────────────────────────────────────────

class BboxHint(BaseModel):
    """Normalized bbox (0.0–1.0)."""
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    w: float = Field(..., ge=0.0, le=1.0)
    h: float = Field(..., ge=0.0, le=1.0)


class PointHint(BaseModel):
    """Normalized point (0.0–1.0). Generates a small default region around the click."""
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    radius: float = Field(default=0.15, ge=0.01, le=0.5, description="Radius as fraction of image size")


class SAMMaskRequest(BaseModel):
    image_url: Optional[str] = Field(default=None, description="Publicly accessible image URL (preferred — no base64 download)")
    image_base64: Optional[str] = Field(default=None, description="Base64-encoded source image (PNG or JPEG) — fallback if image_url not provided")
    hint_type: Literal["bbox", "point"] = Field(default="bbox")
    bbox: Optional[BboxHint] = None
    point: Optional[PointHint] = None
    image_width: Optional[int] = Field(default=None, description="Output mask width in px; defaults to source image width")
    image_height: Optional[int] = Field(default=None, description="Output mask height in px; defaults to source image height")
    workspace_id: Optional[str] = None


class SAMMaskResponse(BaseModel):
    mask_base64: str = Field(..., description="Base64-encoded PNG mask (white=replace, black=keep)")
    mask_width: int
    mask_height: int
    method: str = Field(..., description="'sam2', 'bbox_fallback', or 'bbox' — indicates which method generated the mask")
    confidence: float = Field(..., description="Confidence of the mask (1.0 for bbox, variable for SAM 2)")


# ── SAM 2 via Replicate ───────────────────────────────────────────────────────

async def _generate_sam2_mask(
    image_url: str,
    bbox: BboxHint,
    img_w: int,
    img_h: int,
    replicate_token: str,
) -> Optional[str]:
    """
    Every mask meta/sam-2 finds in the image, reduced to the ones inside the zone's box, as a
    base64 PNG. The Replicate model is the AUTOMATIC mask generator — it takes no box prompt
    (schema read 2026-09-13: `image`, `points_per_side`, thresholds) — so the selection happens
    here. Returns None on failure, and the caller falls back to the plain box.
    """
    box_x1 = max(0, int(bbox.x * img_w))
    box_y1 = max(0, int(bbox.y * img_h))
    box_x2 = min(img_w, int((bbox.x + bbox.w) * img_w))
    box_y2 = min(img_h, int((bbox.y + bbox.h) * img_h))

    sam_input: Dict[str, Any] = {
        "image": image_url,
        "points_per_side": 32,
    }

    headers = {
        "Authorization": f"Bearer {replicate_token}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        create_resp = await _create_prediction(client, headers, "meta/sam-2", sam_input)
        if create_resp.status_code not in (200, 201):
            logger.warning("SAM 2 prediction create failed: %s", create_resp.text)
            return None

        prediction_id = create_resp.json()["id"]
        logger.info("SAM 2 prediction created [id=%s, bbox=(%d,%d,%d,%d)]",
                    prediction_id, box_x1, box_y1, box_x2, box_y2)

        # Poll up to 60s
        for _ in range(20):
            await asyncio.sleep(3)
            poll_resp = await client.get(
                f"https://api.replicate.com/v1/predictions/{prediction_id}",
                headers=headers,
            )
            if poll_resp.status_code != 200:
                continue
            result = poll_resp.json()
            status = result.get("status")

            if status == "succeeded":
                mask_urls = _sam_mask_urls(result.get("output"))
                if not mask_urls:
                    logger.warning("SAM 2 returned no mask URLs")
                    return None
                chosen = await _mask_for_box(client, mask_urls, (box_x1, box_y1, box_x2, box_y2), img_w, img_h)
                if chosen is None:
                    logger.warning("SAM 2 found no mask inside the zone box")
                return chosen

            elif status == "failed":
                logger.warning("SAM 2 prediction failed: %s", result.get("error"))
                return None

    logger.warning("SAM 2 timed out")
    return None


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/sam", response_model=SAMMaskResponse)
async def generate_sam_mask(request: SAMMaskRequest, user: Dict[str, Any] = Depends(get_current_user)) -> SAMMaskResponse:
    """
    Generate a binary inpainting mask from an image + zone hint.

    White pixels = area to replace (inpaint).
    Black pixels = area to preserve.

    Primary: SAM 2 (Replicate meta/sam-2) when `image_url` is provided + REPLICATE_API_TOKEN is set.
    Fallback: Pillow bbox/ellipse (instant, no external call).
    """
    # Authorize the caller for the requested workspace (invariant 1); the route
    # does not filter by it, so this is the check, not a value.
    await resolve_workspace_id(user, request.workspace_id)
    try:
        from PIL import Image
        import numpy as np

        # Pentest #250 E1/E6: block SSRF — a user-supplied image_url must not resolve to an
        # internal/metadata address (e.g. 169.254.169.254). Validate once up-front so it
        # can't reach our dimension fetch OR be forwarded to Replicate.
        if request.image_url:
            try:
                assert_safe_url(request.image_url)
            except SSRFError as _e:
                raise HTTPException(status_code=400, detail=f"Invalid image_url: {_e}")

        replicate_token = os.getenv("REPLICATE_API_TOKEN", "")

        # ── Determine image dimensions ─────────────────────────────────────
        if request.image_url and (request.image_width is None or request.image_height is None):
            # The comment here used to say "just enough bytes to decode dimensions
            # without full download" while doing `head.content` — an unbounded read of a
            # request-body URL. `assert_safe_url` above covers the target; the cap is what
            # was missing, and the guarded fetch supplies it.
            try:
                head = await safe_fetch_bytes(
                    request.image_url, max_bytes=MAX_IMAGE_BYTES, timeout=15,
                )
                img_pil = Image.open(io.BytesIO(head.content))
                src_w, src_h = img_pil.size
            except Exception:
                src_w, src_h = request.image_width or 1024, request.image_height or 768
        elif request.image_base64:
            image_bytes = base64.b64decode(request.image_base64)
            source_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            src_w, src_h = source_image.size
        else:
            src_w, src_h = request.image_width or 1024, request.image_height or 768

        out_w = request.image_width or src_w
        out_h = request.image_height or src_h

        # ── Try SAM 2 first (bbox hint + image_url) ────────────────────────
        if (
            replicate_token
            and request.image_url
            and request.hint_type == "bbox"
            and request.bbox
        ):
            _billed = await _meter(user, "sam-segment", "sam_segment")  # #250 H1: debit before Replicate
            try:
                sam2_b64 = await _generate_sam2_mask(
                    image_url=request.image_url,
                    bbox=request.bbox,
                    img_w=out_w,
                    img_h=out_h,
                    replicate_token=replicate_token,
                )
                if not sam2_b64:
                    _refund(user, _billed, "sam_segment")  # fell back to free Pillow path
                if sam2_b64:
                    # Verify/normalise the mask dimensions
                    mask_img = Image.open(io.BytesIO(base64.b64decode(sam2_b64))).convert("L")
                    mw, mh = mask_img.size
                    logger.info("✅ SAM 2 mask [%dx%d]", mw, mh)
                    return SAMMaskResponse(
                        mask_base64=sam2_b64,
                        mask_width=mw,
                        mask_height=mh,
                        method="sam2",
                        confidence=0.92,
                    )
                logger.warning("SAM 2 returned None — falling back to Pillow bbox")
            except Exception as sam_err:
                logger.warning("SAM 2 failed (%s) — falling back to Pillow bbox", sam_err)
                _refund(user, _billed, "sam_segment")  # #250 H1: no paid work happened

        # ── Pillow fallback ────────────────────────────────────────────────
        mask_array = np.zeros((out_h, out_w), dtype=np.uint8)

        if request.hint_type == "bbox" and request.bbox:
            bbox = request.bbox
            px = max(0, min(int(bbox.x * out_w), out_w - 1))
            py = max(0, min(int(bbox.y * out_h), out_h - 1))
            pw = max(1, min(int(bbox.w * out_w), out_w - px))
            ph = max(1, min(int(bbox.h * out_h), out_h - py))
            mask_array[py:py + ph, px:px + pw] = 255
            method = "bbox_fallback" if replicate_token and request.image_url else "bbox"
            confidence = 1.0

        elif request.hint_type == "point" and request.point:
            pt = request.point
            cx = int(pt.x * out_w)
            cy = int(pt.y * out_h)
            r_w = int(pt.radius * out_w)
            r_h = int(pt.radius * out_h)
            y_coords, x_coords = np.ogrid[:out_h, :out_w]
            ellipse_mask = ((x_coords - cx) / max(r_w, 1)) ** 2 + ((y_coords - cy) / max(r_h, 1)) ** 2 <= 1.0
            mask_array[ellipse_mask] = 255
            method = "bbox_fallback"
            confidence = 0.7

        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either bbox (for hint_type='bbox') or point (for hint_type='point')"
            )

        mask_image = Image.fromarray(mask_array, mode="L")
        buffer = io.BytesIO()
        mask_image.save(buffer, format="PNG")
        mask_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        logger.info("SAM mask generated [method=%s, size=%dx%d]", method, out_w, out_h)

        return SAMMaskResponse(
            mask_base64=mask_b64,
            mask_width=out_w,
            mask_height=out_h,
            method=method,
            confidence=confidence,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("SAM mask generation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Mask generation failed: {str(e)}")


# ── Inpainting endpoint ───────────────────────────────────────────────────────

_INPAINT_MODELS = {
    "flux-fill-pro": "black-forest-labs/flux-fill-pro",
    "flux-fill-dev": "black-forest-labs/flux-fill-dev",
    "sd-inpainting": "stability-ai/stable-diffusion-inpainting:95b7223104132402a9ae91cc677285bc5eb997834bd2349fa486f53910fd68b3",
}

_ANYDOOR_MODEL = "ali-vilab/anydoor"

# `ai_model_pricing.model_key` per inpaint model.
_INPAINT_PRICING_KEYS = {
    "flux-fill-pro": "inpaint-flux-fill-pro",
    "flux-fill-dev": "inpaint-flux-fill-dev",
    "sd-inpainting": "inpaint-sd-inpainting",
}
_ANYDOOR_PRICING_KEY = "inpaint-anydoor"


def _sam_mask_urls(output: Any) -> List[str]:
    """The candidate masks in a meta/sam-2 result: its `individual_masks`; a bare list or one URL is taken as-is."""
    if isinstance(output, dict):
        masks = output.get("individual_masks") or []
        return [u for u in masks if isinstance(u, str)][:48]
    if isinstance(output, list):
        return [u for u in output if isinstance(u, str)][:48]
    return [output] if isinstance(output, str) else []


async def _mask_for_box(
    client: httpx.AsyncClient, mask_urls: List[str], box: Tuple[int, int, int, int], img_w: int, img_h: int,
) -> Optional[str]:
    """The zone's mask as a base64 PNG (white = replace), built from what SAM 2 found. The
    automatic generator returns OBJECTS far more reliably than a floor or a wall (probed
    2026-09-13: 21 masks on a kitchen, none of them the floor), so: a mask that covers a quarter of
    the box with 80% of itself inside is the surface and is kept; otherwise the surface is the box
    minus every object that sits mostly in it — a chair on a floor stays a chair. None when nothing
    was usable, and the caller falls back to the plain box. Every URL is Replicate's: guarded fetch."""
    from PIL import Image
    import numpy as np

    x1, y1, x2, y2 = box
    box_area = max(1, (x2 - x1) * (y2 - y1))
    surface = np.zeros((img_h, img_w), dtype=bool)
    occluders = np.zeros((img_h, img_w), dtype=bool)
    seen = 0
    for url in mask_urls:
        try:
            dl = await safe_fetch_bytes(url, max_bytes=MAX_IMAGE_BYTES, timeout=60.0, client=client)
        except SSRFError as _e:
            logger.warning("SAM 2 mask URL rejected: %s", _e)
            continue
        if not dl.ok:
            continue
        with Image.open(io.BytesIO(dl.content)) as im:
            arr = np.array(im.convert("L").resize((img_w, img_h))) > 127
        area = int(arr.sum())
        if area == 0:
            continue
        seen += 1
        inside = int(arr[y1:y2, x1:x2].sum())
        frac_inside = inside / area
        cover = inside / box_area
        if frac_inside >= 0.8 and cover >= 0.25:
            surface |= arr
        elif frac_inside >= 0.3:
            occluders |= arr
    if seen == 0:
        return None
    if surface.sum() >= 0.2 * box_area:
        result = surface
    else:
        result = np.zeros((img_h, img_w), dtype=bool)
        result[y1:y2, x1:x2] = True
        result &= ~occluders
    buf = io.BytesIO()
    Image.fromarray((result * 255).astype("uint8"), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


_VERSION_CACHE: Dict[str, str] = {}


async def _resolve_version(client: httpx.AsyncClient, headers: Dict[str, str], model_ref: str) -> Optional[str]:
    """A model's latest version id, cached per process. None when the API has no answer."""
    if model_ref in _VERSION_CACHE:
        return _VERSION_CACHE[model_ref]
    meta = await client.get(f"https://api.replicate.com/v1/models/{model_ref}", headers=headers)
    version = ((meta.json() if meta.status_code == 200 else {}).get("latest_version") or {}).get("id")
    if version:
        _VERSION_CACHE[model_ref] = version
    return version


async def _create_prediction(
    client: httpx.AsyncClient, headers: Dict[str, str], model_ref: str, inputs: Dict[str, Any],
) -> httpx.Response:
    """POST a prediction by VERSION whenever the model exposes one. The slug endpoint serves
    official models only (meta/sam-2 and ali-vilab/anydoor answer 404), and a failed create still
    spends the account's create budget — under $5 of credit that is ONE request per burst, so the
    version is resolved with a GET first. One 429 is waited out for `retry_after`, because a mask
    create followed by a fill create is the normal shape of "Replace Material". Probed live 2026-09-13."""
    create_url, payload = replicate_create_request(model_ref, inputs)
    if "version" not in payload:
        version = await _resolve_version(client, headers, model_ref)
        if version:
            create_url, payload = replicate_create_request(version, inputs)
    resp = await client.post(create_url, headers=headers, json=payload)
    if resp.status_code == 429:
        try:
            wait = int((resp.json() or {}).get("retry_after") or 10)
        except Exception:
            wait = 10
        await asyncio.sleep(min(wait, 20) + 1)
        resp = await client.post(create_url, headers=headers, json=payload)
    return resp


async def _whole_image_mask_data_url(image_url: str) -> str:
    """A white mask the size of the reference photo, as the data URL AnyDoor takes for `reference_image_mask`."""
    from PIL import Image

    fetched = await safe_fetch_bytes(image_url, max_bytes=MAX_IMAGE_BYTES)
    with Image.open(io.BytesIO(fetched.content)) as im:
        size = im.size
    buf = io.BytesIO()
    Image.new("L", size, 255).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class InpaintRequest(BaseModel):
    image_url: str = Field(..., description="Source image URL (must be publicly accessible)")
    mask_base64: str = Field(..., description="Base64-encoded PNG mask (white=replace, black=keep)")
    prompt: str = Field(..., description="Inpainting prompt describing the replacement material")
    negative_prompt: str = Field(
        default="blurry, artifacts, distorted, low quality, unrealistic, cartoon, illustration, collage edges",
    )
    model: Literal["flux-fill-pro", "flux-fill-dev", "sd-inpainting"] = Field(default="flux-fill-pro")
    job_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,100}$", description="Parent generation job ID — used for Storage path")
    workspace_id: Optional[str] = None
    reference_image_url: Optional[str] = Field(
        default=None,
        description="Catalog product photo URL — triggers AnyDoor reference-image inpainting instead of FLUX"
    )


class InpaintResponse(BaseModel):
    storage_url: str = Field(..., description="Supabase Storage public URL of the inpainted image")
    replicate_url: str = Field(..., description="Original Replicate output URL (may expire)")
    model_used: str
    processing_time_ms: int


@router.post("/inpaint", response_model=InpaintResponse)
async def inpaint_region(request: InpaintRequest, user: Dict[str, Any] = Depends(get_current_user)) -> InpaintResponse:
    """
    Replace a masked region in an image.

    - If `reference_image_url` is provided → AnyDoor (places the actual product photo).
    - Otherwise → FLUX Fill Pro (text-guided generation).

    Mask must be a base64 PNG where white pixels = replace area, black = keep.
    Result is uploaded to Supabase Storage and a permanent URL is returned.
    """
    # Authorize the caller for the requested workspace (invariant 1); the route
    # does not filter by it, so this is the check, not a value.
    await resolve_workspace_id(user, request.workspace_id)
    import time
    start = time.time()

    # Pentest #250 E1/E6: SSRF guard on both user-supplied image URLs (fetched by us in
    # _upload_to_storage and forwarded to Replicate).
    for _u in (request.image_url, request.reference_image_url):
        if _u:
            try:
                assert_safe_url(_u)
            except SSRFError as _e:
                raise HTTPException(status_code=400, detail=f"Invalid image url: {_e}")

    replicate_token = os.getenv("REPLICATE_API_TOKEN")
    if not replicate_token:
        raise HTTPException(status_code=500, detail="REPLICATE_API_TOKEN not configured")

    mask_data_url = f"data:image/png;base64,{request.mask_base64}"

    # ── AnyDoor path: reference-image inpainting ───────────────────────────
    if request.reference_image_url:
        # Input names are the model's own (schema of version 542c9631…, read 2026-09-13). All four
        # images are required; the reference mask marks the object in the reference photo, and a
        # catalog swatch is all object, so it is the whole frame.
        reference_mask_data_url = await _whole_image_mask_data_url(request.reference_image_url)
        model_ref = _ANYDOOR_MODEL
        inpaint_input: Dict[str, Any] = {
            "bg_image_path": request.image_url,
            "bg_mask_path": mask_data_url,
            "reference_image_path": request.reference_image_url,
            "reference_image_mask": reference_mask_data_url,
            "steps": 30,
        }
        model_label = "anydoor"
        pricing_key = _ANYDOOR_PRICING_KEY

    # ── FLUX Fill Pro path: text-guided inpainting ─────────────────────────
    else:
        model_id = _INPAINT_MODELS.get(request.model, _INPAINT_MODELS["flux-fill-pro"])
        is_flux = request.model.startswith("flux")

        if is_flux:
            inpaint_input = {
                "image": request.image_url,
                "mask": mask_data_url,
                "prompt": request.prompt,
            }
        else:
            inpaint_input = {
                "image": request.image_url,
                "mask": mask_data_url,
                "prompt": request.prompt,
                "negative_prompt": request.negative_prompt,
                "num_inference_steps": 50,
                "guidance_scale": 7.5,
            }
        model_ref = model_id
        model_label = request.model
        # Fall back on the same key the model_id lookup fell back to, so an unknown
        # request.model cannot silently bill at someone else's rate.
        pricing_key = _INPAINT_PRICING_KEYS.get(
            request.model, _INPAINT_PRICING_KEYS["flux-fill-pro"]
        )

    # Debit before Replicate (#250 H1), at the rate for the model actually being run
    # rather than one flat "image-inpaint" key (audit #304 finding 6).
    _billed = await _meter(user, pricing_key, "inpaint")
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            headers = {
                "Authorization": f"Bearer {replicate_token}",
                "Content-Type": "application/json",
            }

            create_resp = await _create_prediction(client, headers, model_ref, inpaint_input)
            if create_resp.status_code not in (200, 201):
                raise HTTPException(status_code=502, detail=f"Replicate API error: {create_resp.text}")

            prediction_id = create_resp.json()["id"]
            logger.info("Inpainting prediction created [id=%s, model=%s]", prediction_id, model_label)

            # Poll for completion (up to 5 minutes)
            for _ in range(90):
                await asyncio.sleep(4)
                poll_resp = await client.get(
                    f"https://api.replicate.com/v1/predictions/{prediction_id}",
                    headers=headers,
                )
                if poll_resp.status_code != 200:
                    continue

                result = poll_resp.json()
                status = result.get("status")

                if status == "succeeded":
                    output = result.get("output")
                    replicate_url = output[0] if isinstance(output, list) else output
                    if not replicate_url:
                        raise HTTPException(status_code=500, detail="Inpainting returned no output URL")

                    storage_url = await _upload_to_storage(client, replicate_url, request.job_id)

                    processing_ms = int((time.time() - start) * 1000)
                    logger.info(
                        "Inpainting complete [job=%s, model=%s, %dms]",
                        request.job_id, model_label, processing_ms
                    )
                    return InpaintResponse(
                        storage_url=storage_url,
                        replicate_url=replicate_url,
                        model_used=model_label,
                        processing_time_ms=processing_ms,
                    )

                elif status == "failed":
                    raise HTTPException(
                        status_code=500,
                        detail=f"Inpainting failed: {result.get('error', 'Unknown error')}"
                    )

            raise HTTPException(status_code=504, detail="Inpainting timed out after 5 minutes")

    except HTTPException:
        _refund(user, _billed, "inpaint")  # #250 H1: no successful inpaint → refund
        raise
    except Exception as e:
        _refund(user, _billed, "inpaint")
        logger.error("Inpainting error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inpainting error: {str(e)}")


# ── Generate inpainting prompt via Claude (3c) ────────────────────────────────

class GeneratePromptRequest(BaseModel):
    zone_label: str = Field(..., description="Label of the zone being replaced (e.g. 'Floor', 'Wall')")
    description: str = Field(..., description="User description of desired material/look")
    zone_context: Optional[dict] = Field(default=None, description="Optional zone metadata (material_type, finish, etc.)")


class GeneratePromptResponse(BaseModel):
    prompt: str = Field(..., description="Claude-generated inpainting prompt")


@router.post("/generate-prompt", response_model=GeneratePromptResponse)
async def generate_inpainting_prompt(request: GeneratePromptRequest, user: Dict[str, Any] = Depends(get_current_user)) -> GeneratePromptResponse:
    """
    Ask Claude Haiku to write an optimised FLUX Fill Pro inpainting prompt
    given a zone label and a user description.
    """

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")

    _billed = await _meter(user, "inpaint-prompt", "inpaint_prompt")  # #250 H1: debit before Claude

    ctx_parts: list[str] = []
    if request.zone_context:
        if request.zone_context.get("material_type"):
            ctx_parts.append(f"current material: {request.zone_context['material_type']}")
        if request.zone_context.get("finish"):
            ctx_parts.append(f"finish: {request.zone_context['finish']}")
    ctx_note = f" ({', '.join(ctx_parts)})" if ctx_parts else ""

    user_message = render(
        await load_prompt("extraction", "inpaint_prompt_writer", stage="image_analysis"),
        zone_label=request.zone_label,
        ctx_note=ctx_note,
        description=request.description,
    )

    from app.services.core.claude_helper import tracked_claude_call_async
    from app.config import get_settings
    try:
        message = await tracked_claude_call_async(
            task="sam_inpainting_prompt_generation",
            model=get_settings().anthropic_model_classification,
            max_tokens=200,
            messages=[{"role": "user", "content": user_message}],
        )
        prompt_text = message.content[0].text.strip()
    except Exception as e:
        _refund(user, _billed, "inpaint_prompt")  # #250 H1
        logger.error("inpaint prompt generation failed: %s", e)
        raise HTTPException(status_code=502, detail="Prompt generation failed")
    return GeneratePromptResponse(prompt=prompt_text)


async def _upload_to_storage(client: httpx.AsyncClient, image_url: str, job_id: str) -> str:
    """Download a Replicate URL and upload to Supabase Storage. Returns the public URL.

    The URL is a provider response value, so it goes through the guarded fetch:
    scheme + resolved address checked on every redirect hop (replicate.delivery
    redirects, so banning redirects would break this rather than secure it), and the
    body capped while streaming instead of read whole.
    """
    try:
        dl_resp = await safe_fetch_bytes(
            image_url, max_bytes=MAX_IMAGE_BYTES, timeout=120.0, client=client,
        )
    except SSRFError as _e:
        raise HTTPException(status_code=400, detail=f"Inpainted image URL rejected: {_e}")
    if not dl_resp.ok:
        raise HTTPException(status_code=502, detail=f"Failed to download inpainted image: {dl_resp.status_code}")

    content_type = dl_resp.content_type or "image/webp"
    ext = "png" if "png" in content_type else "jpg"
    path = f"product-crops/{job_id}/{int(datetime.utcnow().timestamp() * 1000)}.{ext}"

    # The wrapper has no `.storage`; the real client is its `.client`. Found live 2026-09-13, on
    # the first inpaint that ever got this far.
    supabase = get_supabase_client().client
    supabase.storage.from_("generation-images").upload(
        path,
        dl_resp.content,
        file_options={"content-type": content_type, "upsert": "true"},
    )

    url_data = supabase.storage.from_("generation-images").get_public_url(path)
    return url_data
