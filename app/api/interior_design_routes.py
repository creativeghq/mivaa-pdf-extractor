"""
Interior Design Generation API
Generates interior design images and saves progress to database
Frontend polls database for real-time updates
"""
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import asyncio
import random
import os
import httpx
from datetime import datetime
import uuid
from app.services.core.supabase_client import get_supabase_client
from app.services.integrations.credits_integration_service import get_credits_service
from app.dependencies import get_current_user, is_service_caller
from app.utils.credit_metering import refund_operation
from app.schemas.api_responses import InteriorDesignResponse
from app.services.generation.interior_roster import (  # noqa: F401 — re-exported for callers
    ALL_MODELS, IMAGE_TO_IMAGE_MODELS, TEXT_TO_IMAGE_MODELS, _build_model_input,
)

import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Interior Design"])

# Room type → readable English name
_ROOM_NAMES: dict = {
    "living_room": "living room", "bedroom": "bedroom", "kitchen": "kitchen",
    "bathroom": "bathroom", "dining_room": "dining room", "home_office": "home office",
    "hallway": "hallway", "studio": "studio apartment", "outdoor": "outdoor terrace",
    "kids_room": "children's room", "basement": "basement lounge",
    "outdoor_kitchen": "outdoor kitchen",
}

# Style → descriptive vocabulary for image generation models
_STYLE_VOCAB: dict = {
    "modern": "modern, clean lines, sleek surfaces, contemporary furniture, neutral palette",
    "minimalist": "minimalist, ultra-clean, negative space, uncluttered, monochromatic tones",
    "scandinavian": "Scandinavian, Nordic, light oak wood, white walls, cozy hygge atmosphere",
    "industrial": "industrial loft, exposed concrete, raw steel accents, warehouse aesthetic",
    "luxury": "luxury, high-end finishes, marble surfaces, gold accents, designer furniture, opulent",
    "bohemian": "bohemian, eclectic layered textiles, warm earth tones, plants, woven accents",
    "traditional": "traditional, classic rich wood tones, ornate mouldings, symmetrical layout",
    "mediterranean": "Mediterranean, terracotta tiles, arched details, warm plaster walls, natural stone",
    "japandi": "Japandi, wabi-sabi, natural wood, muted pale palette, zen minimalism",
    "art_deco": "Art Deco, geometric patterns, brass accents, velvet upholstery, dramatic lighting",
    "rustic": "rustic, reclaimed wood, exposed beams, stone fireplace, warm cozy atmosphere",
    "coastal": "coastal, light airy, sandy tones, rattan furniture, linen textiles, sea-glass tones",
}


async def _build_generation_prompt(
    prompt: str,
    room_type: Optional[str],
    style: Optional[str],
    is_image_to_image: bool,
) -> str:
    """The spec inside the DB template (`tool/interior_generation_*`), never quality filler."""
    from app.services.utilities.prompt_registry import load_prompt, render

    room = _ROOM_NAMES.get(room_type or "") or (room_type or "interior space").replace("_", " ")
    style_name = (style or "contemporary").replace("_", " ")
    template = (
        await load_prompt("tool", "interior_generation_image_to_image")
        if is_image_to_image
        else await load_prompt("tool", "interior_generation_text_to_image")
    )
    spec = prompt.strip()
    return render(
        template,
        room=room,
        style=style_name,
        spec=spec if spec.endswith(".") else spec + ".",
        style_tags=_STYLE_VOCAB.get(style or "", style_name),
    )

class InteriorRequest(BaseModel):
    prompt: str = Field(..., description="Interior design description")
    image: Optional[str] = Field(None, description="Reference image URL for image-to-image generation")
    room_type: Optional[str] = Field(None, description="Type of room (living_room, bedroom, etc.)")
    style: Optional[str] = Field(None, description="Design style (modern, minimalist, etc.)")
    models: Optional[List[str]] = Field(None, description="Specific model IDs to use, or None for all models")
    exclude_models: Optional[List[str]] = Field(None, description="Model IDs to exclude from generation")
    user_id: str = Field(..., description="User ID")
    workspace_id: Optional[str] = Field(None, description="Workspace ID")
    width: int = Field(1024, description="Image width")
    height: int = Field(1024, description="Image height")


async def generate_with_replicate(model: dict, prompt: str, width: int, height: int, image_url: Optional[str], api_token: str, max_retries: int = 3, room_type: Optional[str] = None, style: Optional[str] = None) -> str:
    """Generate image using Replicate API with retry logic"""

    for attempt in range(max_retries):
        try:
            input_data = _build_model_input(model, prompt, width, height, image_url, room_type, style, api_token)

            # Determine Replicate API endpoint and payload format:
            # - If model has a version hash → POST /v1/predictions with {"version": "<hash>", "input": ...}
            # - If model only has owner/name → POST /v1/models/{owner}/{name}/predictions with {"input": ...}
            model_name = model.get("model", "")
            version_hash = model.get("version", "")

            if not model_name and not version_hash:
                raise Exception(f"Model {model['name']} missing both 'version' and 'model' fields")

            async with httpx.AsyncClient(timeout=300.0) as client:
                if version_hash:
                    prediction_payload = {"version": version_hash, "input": input_data}
                    url = "https://api.replicate.com/v1/predictions"
                else:
                    # Use the model-specific endpoint for latest version
                    prediction_payload = {"input": input_data}
                    url = f"https://api.replicate.com/v1/models/{model_name}/predictions"

                _replicate_start = asyncio.get_event_loop().time()

                # Create prediction
                response = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {api_token}",
                        "Content-Type": "application/json"
                    },
                    json=prediction_payload
                )

                # 429 is a THROTTLE, not a failure: under $5 credit Replicate allows 6
                # requests/minute with a burst of 1, and the grid fans models out behind a
                # semaphore, so tiles collide. Retry in place (jittered so they stop
                # colliding) instead of surfacing the throttle text on the tile.
                for _throttle_try in range(8):
                    if response.status_code != 429:
                        break
                    try:
                        retry_after = int(
                            response.headers.get("retry-after")
                            or response.json().get("retry_after")
                            or 11
                        )
                    except (ValueError, TypeError, KeyError):
                        retry_after = 11
                    wait_s = min(max(retry_after, 1) + 2 + random.uniform(0, 8), 60)
                    print(f"⏳ [{model['name']}] throttled by Replicate; waiting {wait_s:.0f}s")
                    await asyncio.sleep(wait_s)
                    response = await client.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {api_token}",
                            "Content-Type": "application/json"
                        },
                        json=prediction_payload
                    )

                if response.status_code != 201:
                    raise Exception(f"Replicate API error: {response.text}")

                result = response.json()
                prediction_id = result["id"]

                # Poll for completion — 90 attempts × 2s = 180s max
                # erayyavuz/interior-ai takes ~65s compute + Replicate queue time
                max_attempts = 90
                for _ in range(max_attempts):
                    status_response = await client.get(
                        f"https://api.replicate.com/v1/predictions/{prediction_id}",
                        headers={"Authorization": f"Bearer {api_token}"}
                    )

                    if status_response.status_code == 200:
                        result = status_response.json()

                        if result["status"] == "succeeded":
                            # Extract image URL
                            output = result.get("output")
                            # Track per-generation cost (model-specific Replicate pricing)
                            try:
                                from app.services.core.ai_call_logger import AICallLogger
                                _replicate_latency_ms = int((asyncio.get_event_loop().time() - _replicate_start) * 1000)
                                # Use the registry id (which matches REPLICATE_PRICING keys), not the
                                # trailing path segment of the Replicate model slug.
                                _model_key = model.get("id") or model.get("name", "replicate-unknown")
                                await AICallLogger().log_replicate_call(
                                    task="interior_design_generation",
                                    model=_model_key,
                                    latency_ms=_replicate_latency_ms,
                                    confidence_score=None,
                                )
                            except Exception as _log_err:
                                print(f"⚠️ Replicate logging failed (non-fatal): {_log_err}")

                            if isinstance(output, list):
                                return output[0]
                            return output

                        elif result["status"] == "failed":
                            raise Exception(f"Generation failed: {result.get('error', 'Unknown error')}")

                    await asyncio.sleep(2)

                raise Exception("Generation timed out")

        except ValueError:
            # Config/validation error — no point retrying (e.g. missing required image)
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                print(f"⚠️ [{model['name']}] Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                print(f"❌ [{model['name']}] All {max_retries} attempts failed")
                raise


def _registry_id(model: dict) -> str:
    """The `generation_models` row this roster entry stands for."""
    return model.get("registry_id") or model["id"]


def _drop_models_the_registry_says_are_down(models: List[dict]) -> tuple:
    """Filter the hardcoded roster through `public.generation_models`."""
    wanted = {_registry_id(m) for m in models}
    if not wanted:
        return models, []
    try:
        supabase = get_supabase_client()
        rows = (
            supabase.client.table("generation_models")
            .select("id, enabled, status, last_probe_status, last_probe_error")
            .in_("id", sorted(wanted))
            .execute()
        ).data or []
    except Exception as exc:  # noqa: BLE001 — see FAILS OPEN above
        logger.error(
            "[interior_design] generation_models unreadable (%s); keeping the full roster "
            "-- some tiles may fail",
            exc,
        )
        return models, []

    by_id = {r["id"]: r for r in rows}
    runnable, dropped = [], []
    for m in models:
        row = by_id.get(_registry_id(m))
        # A roster entry with NO registry row is kept: the registry is the health signal,
        # not a whitelist, and silently dropping an unregistered model would be the same
        # invisible-shrink failure this function exists to end.
        if row is None:
            runnable.append(m)
            continue
        if row.get("enabled") and row.get("status") == "active":
            runnable.append(m)
        else:
            dropped.append((
                m,
                row.get("last_probe_error")
                or f"registry: status={row.get('status')}, enabled={row.get('enabled')}",
            ))
    return runnable, dropped


def _runs_via_gemini_edge(model: dict) -> bool:
    """
    True when this roster row is served by the generate-interior-gemini edge function.

    Dispatch is on `route`, NOT on `provider`: Grok Aurora is an xAI model that reaches
    us through the same edge function, so a `provider == "gemini"` test would have to
    either miss it or lie about who made the image in `models_queue` — which is what the
    grid labels each tile with.
    """
    return model.get("route") == "gemini_edge" or model.get("provider") == "gemini"


async def generate_with_gemini_edge(
    prompt: str,
    room_type: Optional[str],
    style: Optional[str],
    image_url: Optional[str],
    user_id: str,
    workspace_id: Optional[str],
    model_tier: str = "fast",
) -> str:
    """
    Call the generate-interior-gemini Supabase edge function.
    Returns the permanent public image URL.
    """
    supabase_url = os.getenv("SUPABASE_URL", "")
    service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if not supabase_url or not service_role_key:
        raise Exception("SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not configured")

    body: dict = {
        "mode": "image-edit" if image_url else "text-to-image",
        "prompt": prompt,
        "room_type": room_type,
        "style": style,
        "model_tier": model_tier,
        "user_id": user_id,
        "workspace_id": workspace_id,
    }
    if image_url:
        body["reference_image_url"] = image_url

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{supabase_url}/functions/v1/generate-interior-gemini",
            headers={"Authorization": f"Bearer {service_role_key}", "apikey": service_role_key, "Content-Type": "application/json"},
            json=body,
        )
        if resp.status_code != 200:
            raise Exception(f"Gemini edge function error {resp.status_code}: {resp.text}")
        result = resp.json()
        if not result.get("success"):
            raise Exception(result.get("error", "Gemini generation failed"))
        return result["image_url"]


async def download_and_upload_to_supabase(image_url: str, job_id: str, model_id: str) -> str:
    """Download image from temporary URL and upload to Supabase Storage

    Args:
        image_url: Temporary URL from Replicate/HuggingFace
        job_id: Generation job ID
        model_id: Model identifier

    Returns:
        Public URL of the uploaded image in Supabase Storage
    """
    from app.utils.ssrf_guard import MAX_IMAGE_BYTES, SSRFError, safe_fetch_bytes

    # A generation provider's output URL is not our own config — it is whatever came
    # back in a JSON response, so it is invariant-7 territory. Redirects are followed
    # and re-validated hop by hop rather than banned, because `replicate.delivery`
    # genuinely redirects; a blanket ban here would have broken every generation.
    try:
        fetched = await safe_fetch_bytes(image_url, max_bytes=MAX_IMAGE_BYTES, timeout=60.0)
    except SSRFError:
        # Deliberately NOT the fallback below. Returning the original URL would persist
        # a URL we just refused to fetch, and every later reader of that row would try
        # it themselves — turning one blocked fetch into a stored one. Let the caller
        # record this model as failed.
        raise

    try:
        if not fetched.ok:
            raise Exception(f"Failed to download image: {fetched.status_code}")

        image_data = fetched.content

        # Determine file extension from URL or content-type
        content_type = fetched.content_type or 'image/webp'
        if 'png' in content_type or image_url.endswith('.png'):
            ext = 'png'
        elif 'jpeg' in content_type or 'jpg' in content_type or image_url.endswith(('.jpg', '.jpeg')):
            ext = 'jpg'
        else:
            ext = 'webp'

        # Create unique filename
        filename = f"{job_id}/{model_id}_{uuid.uuid4().hex[:8]}.{ext}"

        # Upload to Supabase Storage
        supabase = get_supabase_client()
        supabase.client.storage.from_('generation-images').upload(
            filename,
            image_data,
            file_options={"content-type": content_type}
        )

        # Get public URL
        public_url = supabase.client.storage.from_('generation-images').get_public_url(filename)

        print(f"✅ Uploaded image to Supabase Storage: {public_url}")
        return public_url

    except Exception as e:
        print(f"❌ Error uploading to Supabase Storage: {e}")
        # Return original URL as fallback
        return image_url


async def atomic_update_model_result(job_id: str, model_id: str, success: bool, image_url: Optional[str] = None, cost: float = 0.0, error: Optional[str] = None):
    """Atomically update a single model result using Supabase RPC"""
    model_result = {
        "model_id": model_id,
        "status": "completed" if success else "failed",
        "generated_at": datetime.utcnow().isoformat(),
        "cost": cost
    }

    if success and image_url:
        model_result["image_urls"] = [image_url]
    elif not success and error:
        model_result["error"] = error
        model_result["image_urls"] = []

    try:
        # Use Supabase RPC function for atomic update
        supabase = get_supabase_client()
        result = supabase.client.rpc(
            'update_model_result',
            {
                'p_job_id': job_id,
                'p_model_id': model_id,
                'p_model_result': model_result
            }
        ).execute()

        if result.data:
            data = result.data[0] if isinstance(result.data, list) else result.data
            print(f"📊 Progress: {data.get('progress_percentage', 0)}% ({data.get('completed_models', 0)}/{data.get('total_models', 0)} models)")
    except Exception as e:
        print(f"❌ Error updating model result: {e}")
        raise


async def process_generation_background(job_id: str, request: InteriorRequest, models_to_use: List[dict], enhanced_prompt: str):
    """Background task with parallel processing, retry logic, timeout, and error handling"""

    try:
        replicate_token = os.getenv("REPLICATE_API_TOKEN")
        if not replicate_token:
            replicate_models = [m for m in models_to_use if m.get("provider") == "replicate"]
            for m in replicate_models:
                await atomic_update_model_result(job_id, m['id'], False, None, 0.0, "REPLICATE_API_TOKEN not configured")
            if not any(_runs_via_gemini_edge(m) for m in models_to_use):
                return
            replicate_token = ""  # allow edge-served runs to proceed

        # Semaphore to limit concurrent requests (3 at a time)
        semaphore = asyncio.Semaphore(3)

        async def process_one_model(model: dict):
            async with semaphore:
                try:
                    print(f"🎨 Starting generation for {model['name']}")

                    if _runs_via_gemini_edge(model):
                        # Gemini path — edge function handles its own credit debit + returns permanent URL
                        permanent_url = await generate_with_gemini_edge(
                            prompt=enhanced_prompt,
                            room_type=request.room_type,
                            style=request.style,
                            image_url=request.image,
                            user_id=request.user_id,
                            workspace_id=request.workspace_id,
                            model_tier=model.get("model_tier", "fast"),
                        )
                        print(f"✅ {model['name']} completed (credits billed by edge function)")
                        await atomic_update_model_result(job_id, model['id'], True, permanent_url, 0.0, None)
                        return

                    # Replicate path
                    # #250 H1/invariant #10: debit this Replicate model call BEFORE it runs;
                    # on insufficient credits do NOT perform the paid work; refund if it fails.
                    cost = 0.0
                    credits_service = get_credits_service()
                    debit_result = await credits_service.debit_credits_for_replicate(
                        user_id=request.user_id,
                        workspace_id=request.workspace_id,
                        operation_type="interior_design",
                        model_name=model['id'],
                        num_generations=1,
                        # job_id intentionally omitted: ai_usage_logs.job_id FKs to background_jobs,
                        # but interior jobs live in generation_3d. Track the id in metadata instead.
                        job_id=None,
                        metadata={
                            'room_type': request.room_type,
                            'style': request.style,
                            'model_display_name': model['name'],
                            'generation_3d_job_id': job_id,
                        }
                    )
                    if not debit_result.get('success'):
                        # Insufficient balance / debit failure — skip the upstream call entirely.
                        print(f"⛔ {model['name']} skipped — credit debit failed: {debit_result.get('error')}")
                        await atomic_update_model_result(
                            job_id, model['id'], False, None, 0.0,
                            f"Credit debit failed: {debit_result.get('error', 'insufficient credits')}",
                        )
                        return
                    cost = debit_result.get('billed_cost_usd', model.get('cost_per_generation', 0.0))
                    credits_debited = debit_result.get('credits_debited', 0.0)
                    print(f"✅ {model['name']} pre-debited (${cost:.3f}, {credits_debited:.1f} credits)")

                    try:
                        temp_image_url = await generate_with_replicate(
                            model, enhanced_prompt, request.width, request.height,
                            request.image, replicate_token, max_retries=3,
                            room_type=request.room_type, style=request.style,
                        )
                    except BaseException:
                        # Paid upstream produced no result — refund the pre-debit.
                        refund_operation(
                            {"user_id": request.user_id, "workspace_id": request.workspace_id},
                            credits_debited, "interior_design",
                        )
                        raise
                    print(f"✅ {model['name']} generation completed, uploading to Supabase Storage...")
                    permanent_url = await download_and_upload_to_supabase(temp_image_url, job_id, model['id'])

                    await atomic_update_model_result(job_id, model['id'], True, permanent_url, cost, None)
                except Exception as e:
                    print(f"❌ {model['name']} failed: {e}")
                    await atomic_update_model_result(job_id, model['id'], False, None, 0.0, str(e))

        # Process all models in parallel with 10-minute timeout
        tasks = [process_one_model(m) for m in models_to_use]
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=600  # 10 minutes
        )

        print(f"✅ Job {job_id} completed (credits debited per-model via shared layer)")

    except asyncio.TimeoutError:
        print(f"⏰ Job {job_id} timed out after 10 minutes")
        supabase = get_supabase_client()
        supabase.client.table('generation_3d').update({
            'generation_status': 'failed',
            'error_message': 'Job timed out after 10 minutes',
            'completed_at': datetime.utcnow().isoformat()
        }).eq('id', job_id).execute()
    except Exception as e:
        print(f"❌ FATAL ERROR in job {job_id}: {e}")
        import traceback
        traceback.print_exc()
        supabase = get_supabase_client()
        supabase.client.table('generation_3d').update({
            'generation_status': 'failed',
            'error_message': f"Background task error: {str(e)}",
            'completed_at': datetime.utcnow().isoformat()
        }).eq('id', job_id).execute()


@router.post("/interior", responses={200: {"model": InteriorDesignResponse}})
async def create_interior_design(
    request: InteriorRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Generate interior design images using multiple AI models.
    Creates job in database and processes in background.
    Frontend polls database for updates.
    """
    # #250 invariant #1 (BOLA): identity comes from the verified credential, never from
    # the request body — with the ONE exception the platform already models, below.
    if is_service_caller(user):
        _uid = (request.user_id or "").strip()
        try:
            uuid.UUID(_uid)
        except (ValueError, AttributeError, TypeError):
            raise HTTPException(
                status_code=400,
                detail="A service-authenticated call must supply a UUID user_id in the body.",
            )
        # workspace_id stays as supplied (may be None); the per-model debit scopes to it.
    else:
        _uid = user.get("sub") or user.get("user_id")
        if not _uid:
            raise HTTPException(status_code=401, detail="Unauthenticated")
        request.user_id = _uid
        request.workspace_id = user.get("workspace_id") or user.get("active_workspace_id")

    # Determine which models to use based on request type
    if request.models:
        # User specified specific models
        models_to_use = [m for m in ALL_MODELS if m["id"] in request.models]
    elif request.image:
        # Image-to-image: all working image-to-image models
        # (Gemini is handled separately by the agent via generate_gemini tool)
        models_to_use = [m for m in IMAGE_TO_IMAGE_MODELS if m.get("status") != "failing"]
    else:
        # Text-to-image: all text-to-image models
        models_to_use = list(TEXT_TO_IMAGE_MODELS)

    # Apply exclusions (e.g. gemini-interior excluded when generate_gemini tool handles it separately)
    if request.exclude_models:
        models_to_use = [m for m in models_to_use if m["id"] not in request.exclude_models]

    # Drop providers that cannot run in THIS environment before the job is sized.
    skip_reasons: dict = {}
    if not os.getenv("REPLICATE_API_TOKEN"):
        for m in models_to_use:
            if m.get("provider") == "replicate":
                skip_reasons[m["id"]] = "skipped: REPLICATE_API_TOKEN not configured in this environment"
        models_to_use = [m for m in models_to_use if m.get("provider") != "replicate"]

    # A configured credential is not a WORKING one. The registry carries the health
    # verdict (a valid Replicate token whose account 402s reads `credit_exhausted`, not
    # `auth_failed`), so ask it rather than re-deriving reachability here.
    models_to_use, registry_dropped = _drop_models_the_registry_says_are_down(models_to_use)
    for m, reason in registry_dropped:
        skip_reasons[m["id"]] = f"skipped: {reason}"

    if not models_to_use:
        # Every requested model belongs to an unconfigured provider. Returning a job here
        # would create a row that can only ever report 0/0 — say so instead.
        raise HTTPException(
            status_code=503,
            detail=(
                "No generation model is available for this request. "
                + (
                    "Skipped: " + "; ".join(f"{k} ({v})" for k, v in skip_reasons.items())
                    if skip_reasons
                    else "The requested model ids matched nothing in the roster."
                )
            ),
        )

    enhanced_prompt = await _build_generation_prompt(
        prompt=request.prompt,
        room_type=request.room_type,
        style=request.style,
        is_image_to_image=bool(request.image),
    )

    # Create job in database
    job_id = str(uuid.uuid4())

    # Prepare models_queue (list of model IDs)
    models_queue = [{"id": m["id"], "name": m["name"], "provider": m["provider"]} for m in models_to_use]

    # Determine request type (use underscores to match DB constraint)
    request_type = 'image_to_image' if request.image else 'text_to_image'

    # Insert job into database using Supabase
    supabase = get_supabase_client()
    supabase.client.table('generation_3d').insert({
        'id': job_id,
        'user_id': request.user_id,
        'workspace_id': request.workspace_id,
        'prompt': enhanced_prompt,
        'room_type': request.room_type,
        'style': request.style,
        'generation_status': 'processing',
        'progress_percentage': 0,
        'request_type': request_type,
        'models_queue': models_queue,  # Supabase handles JSONB automatically
        'models_results': {},  # Empty dict
        'models_errors': dict(skip_reasons),
        'workflow_status': 'processing'  # Use valid constraint value
    }).execute()

    # Start background processing — attach an error callback so task failures
    # are logged and the job status is updated rather than silently disappearing.
    def _on_generation_done(task: asyncio.Task) -> None:
        exc = task.exception() if not task.cancelled() else None
        if exc:
            import logging as _logging
            _logging.getLogger(__name__).error(
                f"[interior_design] Background generation task for job {job_id} failed: {exc}",
                exc_info=exc,
            )

    task = asyncio.create_task(
        process_generation_background(job_id, request, models_to_use, enhanced_prompt)
    )
    task.add_done_callback(_on_generation_done)

    if skip_reasons:
        logger.warning(
            "[interior_design] job %s: %d model(s) not queued — %s",
            job_id,
            len(skip_reasons),
            "; ".join(f"{k}: {v}" for k, v in skip_reasons.items()),
        )

    # Return job info immediately. model_count counts what will ACTUALLY be attempted —
    # the grid sizes itself from this, so an optimistic count is a promise of tiles that
    # never arrive.
    return JSONResponse({
        "success": True,
        "job_id": job_id,
        "model_count": len(models_to_use),
        "models": [{"id": m["id"], "name": m["name"], "provider": m["provider"]} for m in models_to_use],
        "skipped_models": [{"id": k, "reason": v} for k, v in skip_reasons.items()],
        "message": f"Started generating {len(models_to_use)} interior design variations"
    })


# ─────────────────────────────────────────────────────────────────────────────
# PBR material maps (audit #310 item 2)

class PbrMapsRequest(BaseModel):
    product_id: str = Field(..., description="Product to derive maps for and write back to")
    image_url: Optional[str] = Field(
        None,
        description="Albedo source. Defaults to the product's own image when omitted.",
    )
    overwrite: bool = Field(
        False,
        description="Re-derive even when metadata.pbr_maps already exists.",
    )


@router.post("/pbr/derive")
async def derive_product_pbr_maps(
    body: PbrMapsRequest,
    user=Depends(get_current_user),
):
    """Derive normal/roughness/metalness maps for a product and store them on its metadata.

    Writes `products.metadata.pbr_maps = {tileable_url, normal_url, roughness_url, metalness_url}`
    — the exact shape ARPreviewModal already reads.
    """
    from app.services.generation.pbr_map_service import derive_pbr_maps

    supabase = get_supabase_client()

    # #250 invariant #1 (BOLA): this runs on a service-role client with no RLS backstop,
    # so ownership is checked here or nowhere. `workspace_id` was already SELECTed and
    # then never compared — the row was read, and later written, on a body-supplied id
    # alone. 404 rather than 403 so the endpoint is not a product-id oracle.
    _ws = user.get("workspace_id") or user.get("active_workspace_id")
    if not _ws:
        raise HTTPException(status_code=401, detail="Unauthenticated")

    prod = supabase.client.table("products") \
        .select("id, workspace_id, metadata") \
        .eq("id", body.product_id).maybe_single().execute()
    if not prod or not prod.data or str(prod.data.get("workspace_id")) != str(_ws):
        raise HTTPException(status_code=404, detail="product not found")
    metadata = prod.data.get("metadata") or {}

    if metadata.get("pbr_maps") and not body.overwrite:
        return {"success": True, "skipped": "already_derived",
                "pbr_maps": metadata["pbr_maps"]}

    # Source image: explicit override, else whatever the product already shows.
    albedo_url = body.image_url or metadata.get("image_url") or metadata.get("primary_image_url")
    if not albedo_url:
        # Not an error — a product with no image simply cannot have maps derived. Saying so
        # explicitly beats a 500 that looks like the deriver is broken.
        return {"success": False, "error": "product has no source image", "pbr_maps": None}

    # `body.image_url` is a URL off the REQUEST BODY — the sharpest shape invariant 7
    # covers, and the one #15 recorded as absent from this list. `follow_redirects=False`
    # was already here and is half the job: it stops a 302 into link-local, but nothing
    # stopped the FIRST hop pointing straight at 169.254.169.254, and nothing bounded the
    # body. The guarded helper does both, and re-validates each hop so a product image
    # served through a redirecting CDN still works.
    from app.utils.ssrf_guard import MAX_IMAGE_BYTES, SSRFError, safe_fetch_bytes

    try:
        fetched = await safe_fetch_bytes(albedo_url, max_bytes=MAX_IMAGE_BYTES)
    except SSRFError as e:
        raise HTTPException(status_code=400, detail=f"source image URL rejected: {e}")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"could not fetch source image: {e}")
    if not fetched.ok:
        raise HTTPException(
            status_code=502,
            detail=f"could not fetch source image: HTTP {fetched.status_code}",
        )
    image_bytes = fetched.content

    maps = await asyncio.to_thread(derive_pbr_maps, image_bytes)
    if not maps:
        return {"success": False, "error": "source image could not be decoded", "pbr_maps": None}

    stored: Dict[str, str] = {"tileable_url": albedo_url}
    for kind, (data, content_type) in maps.items():
        path = f"pbr-maps/{body.product_id}/{kind}-{uuid.uuid4().hex[:8]}.png"
        try:
            supabase.client.storage.from_("generation-images").upload(
                path, data, file_options={"content-type": content_type},
            )
            stored[f"{kind}_url"] = supabase.client.storage \
                .from_("generation-images").get_public_url(path)
        except Exception as e:  # noqa: BLE001
            # One failed upload must not discard the maps that DID store — a partial set still
            # improves the render, and the caller can see exactly which kind is missing.
            logger.error("[pbr] upload failed for %s of product %s: %s", kind, body.product_id, e)

    metadata["pbr_maps"] = stored
    # Workspace predicate on the write as well as the read: the row was verified above,
    # but a write scoped by id alone is one refactor away from being reachable without it.
    supabase.client.table("products").update({"metadata": metadata}) \
        .eq("id", body.product_id).eq("workspace_id", _ws).execute()

    return {"success": True, "product_id": body.product_id, "pbr_maps": stored}
