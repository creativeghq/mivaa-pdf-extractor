"""Image Analysis & Material Kai Integration API endpoints."""

import logging
import uuid
import json
import tempfile
import zipfile
import httpx
from datetime import datetime, timedelta
from typing import Optional
from pathlib import Path
from collections import defaultdict, deque

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile, status, Request
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse

from ..schemas.images import (
    ImageAnalysisRequest,
    ImageAnalysisResponse,
    ImageBatchRequest,
    ImageBatchResponse,
    ImageSearchRequest,
    ImageSearchResponse,
    ImageMetadata,
    ImageBatchResult
)
from ..schemas.common import BaseResponse, ProcessingStatus
from ..schemas.api_responses import ImageReclassifyResponse, SegmentResponse
from ..services.integrations.material_kai_service import MaterialKaiService, get_material_kai_service
from ..services.core.supabase_client import get_supabase_client
from ..services.images.classification_verdict import classification_failed, verdict_update
from ..dependencies import get_current_user, resolve_workspace_id
from ..middleware.jwt_auth import User
from ..utils.ssrf_guard import MAX_IMAGE_BYTES, SSRFError, assert_safe_url, safe_fetch_bytes
from ..utils.credit_metering import meter_operation, refund_operation
from ..config import get_settings

# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/images", tags=["Image Analysis"])


def _assert_user_in_workspace(supabase, user_id, row_workspace_id) -> None:
    """Pentest #250 D22: id-addressed admin routes read/write a document_images row by
    id with a service-role client (RLS-bypassing) and had no tenancy check — a
    workspace-A admin could reclassify a workspace-B image by id. Require the caller to
    be an active member of the row's workspace (mirrors the /export D21 check; 404 to
    avoid id enumeration). Multi-workspace admins pass for any workspace they belong to."""
    if not row_workspace_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    mem = (
        supabase.client.table("workspace_members").select("id")
        .eq("user_id", user_id).eq("workspace_id", row_workspace_id)
        .eq("status", "active").limit(1).execute()
    )
    if not mem.data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found",
        )

# Get settings
settings = get_settings()

# Rate limiter for image export (5 exports per hour per user)
export_rate_limiter = defaultdict(deque)
EXPORT_RATE_LIMIT = 5  # Max exports per hour
EXPORT_RATE_WINDOW = 3600  # 1 hour in seconds


def check_export_rate_limit(user_id: str) -> bool:
    """
    Check if user is within export rate limit (5 exports/hour).

    Args:
        user_id: User ID to check

    Returns:
        True if allowed, False if rate limit exceeded
    """
    now = datetime.utcnow()
    user_exports = export_rate_limiter[user_id]

    # Remove exports older than 1 hour
    while user_exports and user_exports[0] <= now - timedelta(seconds=EXPORT_RATE_WINDOW):
        user_exports.popleft()

    # Check if under limit
    if len(user_exports) < EXPORT_RATE_LIMIT:
        user_exports.append(now)
        return True

    return False


@router.post("/analyze", response_model=ImageAnalysisResponse)
async def analyze_image(
    request: ImageAnalysisRequest,
    material_kai: MaterialKaiService = Depends(get_material_kai_service),
    current_user: User = Depends(get_current_user),
) -> ImageAnalysisResponse:
    """**🔍 Image Analysis - AI-Powered Visual Understanding**"""
    try:
        logger.info(f"Starting image analysis for image: {request.image_id or request.image_url}")

        # Handle both image_id and image_url cases
        if request.image_id:
            # Get image data from Supabase by ID
            supabase = get_supabase_client()
            result = supabase.client.table("document_images").select("*").eq("id", request.image_id).execute()

            if not result.data:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Image {request.image_id} not found"
                )

            image_data = result.data[0]
            # #250 D23: don't let a caller analyze another workspace's image by id.
            _assert_user_in_workspace(supabase, current_user.get("user_id"), image_data.get("workspace_id"))
            image_url = image_data.get("image_url")
        elif request.image_url:
            # #250 E2: caller-supplied URL is downloaded server-side → SSRF-guard it.
            image_url = assert_safe_url(str(request.image_url))
            image_data = {
                "id": "external",
                "image_url": image_url,
                "description": "External image",
                "width": 0,
                "height": 0,
                "format": "JPEG"
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Either image_id or image_url must be provided"
            )
        
        # Perform real analysis using Material Kai service
        _billed = await meter_operation(current_user, "image-analyze", "image_analyze")  # #250 H1
        try:
            # The bridge takes (image_id, analysis_types, options). It was being
            # called with `image_url=` and `confidence_threshold=`, neither of
            # which it accepts, so every call raised TypeError, the `except`
            # below refunded and served stale database rows, and the response
            # still said success — this endpoint had never once run a vision
            # model (audit #18, found by the widened kwargs guard).
            analysis_result = await material_kai.analyze_image(
                image_id=request.image_id or image_data.get("id", ""),
                analysis_types=request.analysis_types,
                options={
                    "image_url": image_url,
                    "confidence_threshold": request.confidence_threshold,
                },
            )
            
            # Create proper metadata
            metadata = ImageMetadata(
                width=image_data.get("width", 0),
                height=image_data.get("height", 0),
                format=image_data.get("format", "JPEG"),
                size_bytes=analysis_result.get("metadata", {}).get("size_bytes", 0)
            )

            return ImageAnalysisResponse(
                success=True,
                message="Image analysis completed successfully",
                image_id=request.image_id or image_data.get("id", "external"),
                status=ProcessingStatus.COMPLETED,
                description=analysis_result.get("description", ""),
                detected_objects=analysis_result.get("detected_objects", []),
                detected_text=analysis_result.get("detected_text", []),
                metadata=metadata,
                analysis_types_performed=request.analysis_types,
                processing_time_ms=analysis_result.get("processing_time_ms", 0)
            )
            
        except Exception as service_error:
            logger.error(f"Image analysis failed upstream: {service_error}")
            refund_operation(current_user, _billed, "image_analyze")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Image analysis is unavailable; no credits were charged",
            )

    except HTTPException:
        raise
    except SSRFError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="image_url is not allowed")
    except Exception as e:
        logger.error(f"Image analysis failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image analysis failed: {str(e)}"
        )


@router.post("/analyze/batch", response_model=ImageBatchResponse)
async def analyze_batch_images(
    request: ImageBatchRequest,
    material_kai: MaterialKaiService = Depends(get_material_kai_service),
    current_user: User = Depends(get_current_user),
) -> ImageBatchResponse:
    """
    Analyze multiple images in batch using Material Kai Vision Platform.

    Supports parallel processing for improved performance.
    """
    # #250 H6: cap the fan-out so one request can't trigger unbounded LLM spend.
    _BATCH_MAX = 50
    if len(request.image_ids or []) > _BATCH_MAX:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Too many images ({len(request.image_ids)}). Maximum {_BATCH_MAX} per batch.",
        )
    try:
        logger.info(f"Starting batch image analysis for {len(request.image_ids)} images")

        # Generate batch ID
        batch_id = str(uuid.uuid4())
        start_time = datetime.utcnow()

        # Get Supabase client
        supabase = get_supabase_client()

        # Process each image
        batch_results = []
        for image_id in request.image_ids:
            try:
                # Get image data from database
                result = supabase.client.table("document_images").select("*").eq("id", image_id).execute()

                if result.data:
                    img_data = result.data[0]

                    # #250 D23: skip images outside the caller's workspaces (mark not-found,
                    # don't leak existence) so a batch can't analyze other tenants' images.
                    try:
                        _assert_user_in_workspace(supabase, current_user.get("user_id"), img_data.get("workspace_id"))
                    except HTTPException:
                        batch_results.append(ImageBatchResult(
                            image_id=image_id,
                            status=ProcessingStatus.FAILED,
                            error=f"Image {image_id} not found in database",
                            processing_time_ms=0.0,
                        ))
                        continue

                    # Try Material Kai service first
                    # #250 H1/H6: debit one Opus-vision call per image BEFORE it runs; refund on failure.
                    _billed = await meter_operation(current_user, "image-analyze", "image_analyze_batch")
                    try:
                        analysis_result = await material_kai.analyze_image(
                            image_id=image_id,
                            analysis_types=request.analysis_types,
                            options={
                                "image_url": img_data.get("image_url"),
                                "confidence_threshold": request.confidence_threshold,
                            },
                        )

                        # Create proper metadata
                        metadata = ImageMetadata(
                            width=img_data.get("width", 0),
                            height=img_data.get("height", 0),
                            format=img_data.get("format", "JPEG"),
                            size_bytes=analysis_result.get("metadata", {}).get("size_bytes", 0)
                        )

                        batch_results.append(ImageBatchResult(
                            image_id=image_id,
                            status=ProcessingStatus.COMPLETED,
                            result=ImageAnalysisResponse(
                                success=True,
                                message="Image analysis completed successfully",
                                image_id=image_id,
                                status=ProcessingStatus.COMPLETED,
                                description=analysis_result.get("description", ""),
                                detected_objects=analysis_result.get("detected_objects", []),
                                detected_text=analysis_result.get("detected_text", []),
                                metadata=metadata,
                                analysis_types_performed=request.analysis_types,
                                processing_time_ms=analysis_result.get("processing_time_ms", 0)
                            ),
                            processing_time_ms=analysis_result.get("processing_time_ms", 100.0)
                        ))
                        
                    except Exception as service_error:
                        logger.error(f"Image analysis failed upstream for {image_id}: {service_error}")
                        refund_operation(current_user, _billed, "image_analyze_batch")
                        batch_results.append(ImageBatchResult(
                            image_id=image_id,
                            status=ProcessingStatus.FAILED,
                            error="Image analysis is unavailable; no credits were charged",
                            processing_time_ms=0.0,
                        ))
                else:
                    # Image not found
                    batch_results.append(ImageBatchResult(
                        image_id=image_id,
                        status=ProcessingStatus.FAILED,
                        error=f"Image {image_id} not found in database",
                        processing_time_ms=0.0
                    ))
                    
            except Exception as img_error:
                logger.error(f"Failed to process image {image_id}: {str(img_error)}")
                batch_results.append(ImageBatchResult(
                    image_id=image_id,
                    status=ProcessingStatus.FAILED,
                    error=f"Processing failed: {str(img_error)}",
                    processing_time_ms=0.0
                ))
        
        # Calculate processing statistics
        total_processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        completed_count = sum(1 for r in batch_results if r.status == ProcessingStatus.COMPLETED)
        failed_count = len(batch_results) - completed_count
        
        # Calculate average processing time
        average_time = total_processing_time / len(request.image_ids) if request.image_ids else 0

        response = ImageBatchResponse(
            success=True,
            message=f"Batch analysis completed: {completed_count} successful, {failed_count} failed",
            batch_id=batch_id,
            total_images=len(request.image_ids),
            completed_count=completed_count,
            failed_count=failed_count,
            results=batch_results,
            total_processing_time_ms=total_processing_time,
            average_time_per_image_ms=average_time
        )
        
        logger.info(f"Batch image analysis completed: {completed_count}/{len(request.image_ids)} successful")
        return response
        
    except Exception as e:
        logger.error(f"Batch image analysis failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch image analysis failed: {str(e)}"
        )


@router.post("/search", response_model=ImageSearchResponse)
async def search_similar_images(
    request: ImageSearchRequest, current_user: dict = Depends(get_current_user)
) -> ImageSearchResponse:
    """Refused: this route never compared images, it returned any rows with an invented 0.95 score."""
    await resolve_workspace_id(current_user, request.workspace_id)
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Image similarity search is served by POST /api/rag/search",
    )


@router.post("/upload-and-analyze", response_model=ImageAnalysisResponse)
async def upload_and_analyze_image(
    file: UploadFile = File(...),
    _user: dict = Depends(get_current_user),
) -> ImageAnalysisResponse:
    """Refused: no analyser takes raw bytes here; it answered invented dimensions and quality as success."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Image upload analysis is not available",
    )


@router.get("/health", response_model=BaseResponse)
async def health_check() -> BaseResponse:
    """
    Check the health status of the image processing service.

    Returns status of Material Kai integration and database connectivity.
    """
    try:
        logger.info("Performing image service health check")

        # Check database connectivity
        supabase = get_supabase_client()
        db_healthy = False
        try:
            supabase.client.table('health_check').select('*').limit(1).execute()
            db_healthy = True
        except Exception as db_error:
            logger.warning(f"Database health check failed: {str(db_error)}")
            db_healthy = False

        # Check Material Kai service status
        material_kai_status = {
            "status": "unavailable",
            "message": "Material Kai service is not configured or unavailable"
        }

        try:
            material_kai = get_material_kai_service()
            if material_kai and hasattr(material_kai, '_session') and material_kai._session:
                material_kai_status = {
                    "status": "available",
                    "message": "Material Kai service is connected and ready"
                }
        except Exception as mk_error:
            logger.warning(f"Material Kai health check failed: {str(mk_error)}")

        # Overall health status (healthy if database is working)
        overall_healthy = db_healthy

        return BaseResponse(
            success=overall_healthy,
            message=f"Image service health check completed - {'healthy' if overall_healthy else 'degraded'}",
            data={
                "service_status": "healthy" if overall_healthy else "degraded",
                "material_kai_status": material_kai_status,
                "database_status": "healthy" if db_healthy else "unhealthy",
                "supported_analysis_types": [
                    "description", "ocr", "objects", "faces", "landmarks", "logos", "text_detection"
                ],
                "max_batch_size": 50,
                "max_file_size_mb": 10
            }
        )

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return BaseResponse(
            success=False,
            message=f"Health check failed: {str(e)}"
        )


def cleanup_temp_file(file_path: str):
    """Background task to cleanup temporary files."""
    try:
        Path(file_path).unlink(missing_ok=True)
        logger.info(f"🗑️ Cleaned up temporary file: {file_path}")
    except Exception as e:
        logger.warning(f"⚠️ Failed to cleanup temp file {file_path}: {e}")


@router.post("/export/{document_id}", responses={200: {"description": "ZIP file containing exported images", "content": {"application/zip": {}}}})
async def export_document_images(
    document_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    format: str = Query("PNG", description="Image format: PNG, JPEG, WEBP"),
    quality: int = Query(95, ge=1, le=100, description="Image quality (1-100)"),
    include_metadata: bool = Query(True, description="Include metadata.json in ZIP"),
    max_images: int = Query(500, ge=1, le=500, description="Maximum images to export"),
    current_user: User = Depends(get_current_user)
):
    """**📦 Batch Image Export - Streaming ZIP Generation**"""
    try:
        logger.info(f"📦 Starting image export for document {document_id} by user {current_user.get("user_id")}")

        # Check rate limit (5 exports/hour per user)
        if not check_export_rate_limit(current_user.get("user_id")):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {EXPORT_RATE_LIMIT} exports per hour allowed."
            )

        # Validate format
        valid_formats = ["PNG", "JPEG", "WEBP"]
        format = format.upper()
        if format not in valid_formats:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid format '{format}'. Valid formats: {', '.join(valid_formats)}"
            )

        # Get images from database
        supabase = get_supabase_client()
        result = supabase.client.table("document_images").select("*").eq("document_id", document_id).execute()

        if not result.data or len(result.data) == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No images found for document {document_id}"
            )

        # Pentest #250 D21: this endpoint streamed ALL images of a document by id to any
        # authenticated user (cross-tenant bulk exfiltration). Require the caller to be an
        # active member of the document's workspace (404 to avoid id enumeration).
        _assert_user_in_workspace(supabase, current_user.get("user_id"), result.data[0].get("workspace_id"))

        images = result.data

        # Safety check: image count limit
        if len(images) > max_images:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Too many images ({len(images)}). Maximum allowed: {max_images}"
            )

        # Safety check: estimated size limit (500 MB)
        estimated_size = sum((img.get("size_bytes") or 0) for img in images)
        max_size_bytes = 500 * 1024 * 1024  # 500 MB
        if estimated_size > max_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Export too large ({estimated_size / 1024 / 1024:.1f} MB). Maximum: 500 MB"
            )

        logger.info(f"📊 Exporting {len(images)} images (~{estimated_size / 1024 / 1024:.1f} MB)")

        # Create temporary ZIP file
        temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        temp_zip_path = temp_zip.name
        temp_zip.close()

        # Stream images directly to ZIP (memory-safe)
        async with httpx.AsyncClient(timeout=30.0) as client:
            with zipfile.ZipFile(temp_zip_path, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                # Process each image
                for idx, image in enumerate(images, 1):
                    try:
                        image_url = image.get("image_url")
                        if not image_url:
                            logger.warning(f"⚠️ Image {idx} has no URL, skipping")
                            continue

                        # Download image in chunks (streaming)
                        logger.debug(f"📥 Downloading image {idx}/{len(images)}: {image_url}")

                        fetched = await safe_fetch_bytes(
                            image_url, max_bytes=MAX_IMAGE_BYTES, timeout=30.0, client=client,
                        )
                        if not fetched.ok:
                            logger.warning(f"⚠️ Failed to download image {idx}: HTTP {fetched.status_code}")
                            continue

                        original_filename = image.get("filename") or f"image_{idx}"
                        extension = format.lower() if format != "JPEG" else "jpg"
                        zip_file.writestr(f"{idx:03d}_{Path(original_filename).stem}.{extension}", fetched.content)

                        logger.debug(f"✅ Added image {idx}/{len(images)} to ZIP")

                    except Exception as e:
                        logger.error(f"❌ Failed to process image {idx}: {e}")
                        continue

                # Add metadata.json
                if include_metadata:
                    metadata = {
                        "document_id": document_id,
                        "export_date": datetime.utcnow().isoformat(),
                        "total_images": len(images),
                        "format": format,
                        "quality": quality,
                        "images": [
                            {
                                "filename": f"{idx:03d}_{Path(img.get('filename') or f'image_{idx}').stem}.{format.lower() if format != 'JPEG' else 'jpg'}",
                                "original_filename": img.get("filename"),
                                "page_number": img.get("page_number"),
                                "dimensions": {
                                    "width": img.get("width"),
                                    "height": img.get("height")
                                },
                                "size_bytes": img.get("size_bytes"),
                                "quality_score": img.get("quality_score"),
                                "image_type": img.get("image_type")
                            }
                            for idx, img in enumerate(images, 1)
                        ]
                    }
                    zip_file.writestr('metadata.json', json.dumps(metadata, indent=2))
                    logger.info("📄 Added metadata.json to ZIP")

        logger.info(f"✅ ZIP created successfully: {temp_zip_path}")

        # Return file as streaming response with cleanup
        return FileResponse(
            path=temp_zip_path,
            media_type='application/zip',
            filename=f'images_{document_id}.zip',
            background=background_tasks.add_task(cleanup_temp_file, temp_zip_path)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Image export failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image export failed: {str(e)}"
        )


@router.post("/reclassify/{image_id}", responses={200: {"model": ImageReclassifyResponse}})
async def reclassify_image(
    image_id: str,
    force_validation: bool = Query(False, description="Force validation with secondary model regardless of confidence"),
    current_user: User = Depends(get_current_user),
):
    """**🔄 Re-classify Image - Trigger AI Re-classification**

    Args:
        image_id: UUID of the image to re-classify
        force_validation: If True, always validate with secondary model

    Returns:
        Updated classification results
    """
    try:
        from ..services.search.rag_service import RAGService
        from ..services.pdf.pdf_processor import download_image_to_base64

        logger.info(f"🔄 Starting re-classification for image {image_id}")

        # Get Supabase client
        supabase = get_supabase_client()

        # Fetch image from database
        result = supabase.client.table('document_images').select('*').eq('id', image_id).execute()

        if not result.data or len(result.data) == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Image {image_id} not found"
            )

        image_data = result.data[0]
        _assert_user_in_workspace(supabase, current_user.get("user_id"), image_data.get('workspace_id'))  # #250 D22
        image_url = image_data.get('image_url')

        if not image_url:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Image has no storage URL"
            )

        logger.info(f"📥 Downloading image from: {image_url}")

        # Download image and convert to base64
        image_base64 = await download_image_to_base64(image_url)

        # Initialize RAG service for classification
        rag_service = RAGService()

        # Run primary classification
        # #250 H1: debit the Opus-vision classification BEFORE it runs; refund on failure.
        _billed = await meter_operation(current_user, "image-analyze", "image_reclassify")
        logger.info("🤖 Running primary classification (Claude Opus vision)")
        try:
            primary_classification = await rag_service._classify_image_material(
                image_base64=image_base64,
                confidence_threshold=0.6
            )
        except Exception:
            refund_operation(current_user, _billed, "image_reclassify")
            raise

        final_classification = primary_classification

        if classification_failed(final_classification):
            refund_operation(current_user, _billed, "image_reclassify")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Classification service failed, nothing was changed: {final_classification.get('reason')}",
            )

        is_material = final_classification.get('is_material', False)
        new_category = 'product' if is_material else 'general'
        update_data = verdict_update(image_data.get('metadata'), final_classification, "reclassify_endpoint")

        logger.info(f"💾 Updating database with new classification: {new_category}")

        # Update the image record
        update_result = supabase.client.table('document_images').update(update_data).eq('id', image_id).execute()

        if not update_result.data:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to update image classification"
            )

        logger.info(f"✅ Re-classification complete for image {image_id}")

        return JSONResponse(content={
            "success": True,
            "image_id": image_id,
            "classification": final_classification,
            "updated_data": update_data,
            "message": f"Image re-classified as {new_category}"
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Re-classification failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Re-classification failed: {str(e)}"
        )


# ---------------------------------------------------------------------------
# Material Segmentation
# ---------------------------------------------------------------------------

from pydantic import BaseModel as _BaseModel

class SegmentRequest(_BaseModel):
    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    workspace_id: Optional[str] = None


async def _resolve_segment_image_base64(request: "SegmentRequest") -> str:
    """The image bytes for a segment request, as base64, or an HTTPException.

    Shared by the blocking and streaming routes so the SSRF guard (#250 E2) cannot
    hold on one of them and not the other — the streaming route was the second caller
    and a second copy of this is exactly how a guard goes missing.
    """
    import base64

    image_base64 = request.image_base64
    if not image_base64 and request.image_url:
        # #250 E2: caller-supplied URL fetched server-side → SSRF-guard + no redirect follow.
        try:
            fetched = await safe_fetch_bytes(str(request.image_url), max_bytes=MAX_IMAGE_BYTES, timeout=30)
        except SSRFError:
            raise HTTPException(status_code=400, detail="image_url is not allowed")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to fetch image_url: {e}")
        if not fetched.ok:
            raise HTTPException(status_code=400, detail=f"Failed to fetch image_url: HTTP {fetched.status_code}")
        image_base64 = base64.b64encode(fetched.content).decode()

    if not image_base64:
        raise HTTPException(status_code=400, detail="Provide image_url or image_base64")
    return image_base64


@router.post("/segment", response_model=SegmentResponse)
async def segment_image(
    request: SegmentRequest,
    current_user: User = Depends(get_current_user),
):
    """
    **🔍 Material Zone Segmentation**

    Detect distinct material surfaces in a 3D rendered image using Claude Opus vision.
    Returns bounding boxes (relative 0–1) + metadata per zone.

    Accepts either `image_url` (fetched server-side, no CORS issues) or
    `image_base64` (raw base64 without data URI prefix).

    See `/segment/stream` for the same work delivered one zone at a time.
    """
    # Authorize the caller for the requested workspace (invariant 1); the route
    # does not filter by it, so this is the check, not a value.
    await resolve_workspace_id(current_user, request.workspace_id)
    from app.services.images.segmentation_service import get_segmentation_service
    import time

    start = time.time()

    image_base64 = await _resolve_segment_image_base64(request)

    _billed = await meter_operation(current_user, "sam-segment", "image_segment")  # #250 H1
    try:
        service = get_segmentation_service()
        zones = await service.segment_image(image_base64)
        elapsed = round((time.time() - start) * 1000)
        return {
            "zones": zones,
            "count": len(zones),
            "processing_time_ms": elapsed,
        }
    except Exception as e:
        refund_operation(current_user, _billed, "image_segment")  # #250 H1
        logger.error(f"Segmentation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Segmentation failed: {str(e)}",
        )



@router.post("/segment/stream")
async def segment_image_stream(
    request: SegmentRequest,
    current_user: User = Depends(get_current_user),
):
    """**🔍 Material Zone Segmentation — streamed**"""
    await resolve_workspace_id(current_user, request.workspace_id)
    from app.services.images.segmentation_service import get_segmentation_service

    # Everything that can legitimately be a 4xx happens BEFORE the response starts —
    # once the first byte is out the status code is spent.
    image_base64 = await _resolve_segment_image_base64(request)

    _billed = await meter_operation(current_user, "sam-segment", "image_segment")  # #250 H1

    async def emit():
        emitted = 0
        try:
            service = get_segmentation_service()
            async for event in service.stream_segment_image(
                image_base64, workspace_id=request.workspace_id,
            ):
                if event.get("type") == "zone":
                    emitted += 1
                yield json.dumps(event) + "\n"
        except Exception as e:
            logger.error(f"Streamed segmentation failed: {e}", exc_info=True)
            # Refund only when the run produced NOTHING. A stream that died after ten
            # zones did the work and cost the tokens; refunding it would pay the user
            # back for an answer they are looking at.
            if emitted == 0:
                refund_operation(current_user, _billed, "image_segment")  # #250 H1
            yield json.dumps({
                "type": "error",
                "error": f"Segmentation failed: {e}",
                "zones_before_failure": emitted,
            }) + "\n"

    return StreamingResponse(
        emit(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            # nginx buffers proxied responses by default, which would hold every zone
            # until the stream closed and make this endpoint behave exactly like the
            # blocking one while looking correct in every test that reads the body.
            "X-Accel-Buffering": "no",
        },
    )
