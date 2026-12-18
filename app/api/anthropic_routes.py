"""
Anthropic Claude Integration API endpoints.

An admin-only check that Claude vision answers.
"""

import logging
import time

from fastapi import APIRouter, Depends

from ..services.core.supabase_client import get_supabase_client, SupabaseClient
from ..dependencies import require_admin
from ..services.core.ai_call_logger import AICallLogger
from ..services.core.ai_client_service import get_ai_client_service
from ..schemas.api_responses import DataResponse
from ..config import get_settings

# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/v1/anthropic", tags=["Anthropic Claude"])

# Get settings
settings = get_settings()

# Anthropic client — httpx-backed shim from the central AI client service
# (2026-05-23: SDK dropped, standardized on httpx).
anthropic_client = get_ai_client_service().anthropic


# ============================================================================
# Test Endpoints
# ============================================================================

@router.post("/test/claude-integration", responses={200: {"model": DataResponse}})
async def test_claude_integration(
    supabase: SupabaseClient = Depends(get_supabase_client),
    _admin: dict = Depends(require_admin),  # #250 D36: test endpoint burns Claude cost → admin-only
):
    """Test Claude Vision API integration."""
    ai_logger = AICallLogger(supabase)
    start_time = time.time()

    try:
        # Test image (1x1 pixel JPEG)
        test_image_base64 = "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/2wBDAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwA/8A"

        # Build prompt for material analysis
        prompt = """Analyze this image and provide material properties in JSON format:
{
  "material_type": "<type>",
  "color": "<color>",
  "texture": "<texture>",
  "confidence": <0-1>
}"""

        # Through the tracked helper (#33 item 2). `system_initiated=True`: this is the
        # platform testing itself with a 1x1 pixel, so there is genuinely nobody to
        # bill — and the helper records that as a deliberate gap rather than letting it
        # look like a call that simply lost its user_id on the way down.
        #
        # The confidence blend below is four CONSTANTS, so unlike the other sites in
        # this migration nothing here is post-hoc; it passes straight through.
        from app.services.core.claude_helper import tracked_claude_call_async

        response = await tracked_claude_call_async(
            task="test_vision_integration",
            model=get_settings().anthropic_model_validation,
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": test_image_base64
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }],
            action="use_ai_result",
            system_initiated=True,
        )

        # Parse response
        response_text = response.content[0].text
        processing_time = (time.time() - start_time) * 1000

        return {
            "success": True,
            "claude_response": response_text,
            "processing_time_ms": processing_time,
            "api_key_available": bool(settings.anthropic_api_key),
            "model_used": "claude-opus-5-5"
        }

    except Exception as e:
        logger.error(f"Claude integration test failed: {e}")

        # Log failed AI call
        latency_ms = int((time.time() - start_time) * 1000)
        await ai_logger.log_ai_call(
            task="test_vision_integration",
            model=get_settings().anthropic_model_validation,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            latency_ms=latency_ms,
            confidence_score=None,
            confidence_breakdown=None,
            action="fallback_to_rules",
            job_id=None,
            fallback_reason=f"Claude API error: {str(e)}",
            error_message=str(e)
        )

        return {
            "success": False,
            "error": str(e),
            "api_key_available": bool(settings.anthropic_api_key)
        }
