"""
Search and RAG API Endpoints

This module provides advanced search and RAG (Retrieval-Augmented Generation)
endpoints using Claude 4.5 + Direct Vector DB for semantic search, document querying,
and intelligent document analysis.
"""

import asyncio  # used by the metadata-enrichment loop; only one function imported it locally
import logging
from typing import Dict, List, Optional, Any
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel, Field

from ..schemas.search import (
    # Enhanced multi-modal schemas
    SemanticSearchRequest,
    SemanticSearchResponse,
    # Legacy schemas removed - Phase 8 cleanup completed
    # All functionality now handled by modern multi-modal schemas above
)
from ..schemas.common import SuccessResponse
from ..services.search.rag_service import RAGService
from ..services.core.supabase_client import SupabaseClient
from ..services.search.material_visual_search_service import (
    MaterialVisualSearchService,
    MaterialSearchRequest,
    MaterialSearchResponse,
)
# `get_material_visual_search_service` is deliberately NOT imported here. This module
# defines its own below (~line 940) which falls back to a degraded service instead of
# raising, and all four Depends() sites sit after that definition — so the local one is
# what has always been in use. Importing the service module's version as well put two
# same-named callables in one namespace, with which one you got decided purely by
# whether your line number was above or below the redefinition.

# Import unified search service (Step 7)

# Import centralized dependencies
from ..dependencies import (
    get_rag_service,
    get_supabase_client,
    get_workspace_context,
    get_current_user,
    resolve_workspace_id,
)
from ..schemas.auth import WorkspaceContext
from ..utils.credit_metering import meter_operation, refund_operation

# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api", tags=["Search"])

@router.post(
    "/search/semantic",
    response_model=SemanticSearchResponse,
    summary="Semantic search across documents",
    description="Perform semantic search across multiple documents using vector similarity"
)
async def semantic_search(
    request: SemanticSearchRequest,
    rag: RAGService = Depends(get_rag_service),
    supabase: SupabaseClient = Depends(get_supabase_client),
    workspace_context: WorkspaceContext = Depends(get_workspace_context),
) -> SemanticSearchResponse:
    """Semantic search across `document_chunks` (1024D Voyage halfvec).

    Distance is computed in Postgres via the `match_document_chunks_semantic`
    RPC — the previous implementation pulled every embedding into Python and
    computed cosine in numpy with a hardcoded 1536D check, which silently
    returned zero results for our 1024D vectors.
    """

    try:
        # Generate query embedding (Voyage 1024D, query input_type)
        try:
            embedding_result = await rag.embedding_service.generate_embedding(request.query)
            if not embedding_result or not embedding_result.embedding:
                raise Exception("Failed to generate query embedding")
            query_embedding = embedding_result.embedding
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to generate query embedding: {e}"
            )

        # Resolve document filter
        if request.document_ids:
            document_ids = request.document_ids
        else:
            documents = await supabase.list_documents(
                workspace_id=str(workspace_context.workspace_id),
                limit=1000,
                status_filter="completed"
            )
            document_ids = [doc["id"] for doc in documents.get("documents", [])]

        if not document_ids:
            return SemanticSearchResponse(
                success=True,
                query=request.query,
                results=[],
                total_results=0,
                metadata={
                    "searched_documents": 0,
                    "similarity_threshold": request.similarity_threshold,
                },
            )

        # Postgres-side cosine search — single round trip, halfvec_cosine_ops
        # index handles ordering. NULL embeddings filtered inside the RPC.
        rpc_result = await asyncio.to_thread(
            lambda: supabase.client.rpc(
                "match_document_chunks_semantic",
                {
                    "query_embedding": query_embedding,
                    "similarity_threshold": float(request.similarity_threshold),
                    "match_count": int(request.max_results),
                    "filter_document_ids": document_ids,
                    # Scope to the caller's workspace — previously None, which searched
                    # every tenant's chunks for any authenticated user (audit #217 H7).
                    "filter_workspace_id": str(workspace_context.workspace_id),
                },
            ).execute()
        )

        rows = rpc_result.data or []
        search_results = [
            {
                "document_id": row.get("document_id", ""),
                "score": float(row.get("similarity") or 0.0),
                "content": row.get("content", ""),
                "metadata": row.get("metadata") or {},
            }
            for row in rows
        ]
        limited_results = search_results  # RPC already applies LIMIT

        # Enrich results with document metadata
        enriched_results = []
        for result in limited_results:
            document_id = result.get("document_id")

            # Get document metadata from database
            try:
                doc_result = await asyncio.to_thread(
                    lambda: supabase.client.table("documents")
                    .select("filename, content_type, metadata, created_at, processing_status")
                    .eq("id", document_id)
                    .single()
                    .execute()
                )

                if doc_result.data:
                    doc = doc_result.data
                    # Get document name from multiple possible sources
                    document_name = (
                        doc.get("filename") or  # Primary: filename field
                        doc.get("metadata", {}).get("filename") or  # Secondary: filename in metadata
                        doc.get("metadata", {}).get("title") or     # Tertiary: title in metadata
                        f"Document {document_id[:8]}"  # Fallback: use document ID
                    )

                    enriched_result = {
                        **result,
                        "document_name": document_name,
                        "filename": doc.get("filename"),
                        "content_type": doc.get("content_type"),
                        "created_at": doc.get("created_at"),
                        "processing_status": doc.get("processing_status"),
                        "source_metadata": {
                            "filename": doc.get("filename"),
                            "content_type": doc.get("content_type"),
                            "file_size": doc.get("metadata", {}).get("file_size"),
                            "page_count": doc.get("metadata", {}).get("page_count"),
                            **doc.get("metadata", {})
                        }
                    }
                    enriched_results.append(enriched_result)
                else:
                    # If document not found, use original result with placeholder
                    enriched_result = {
                        **result,
                        "document_name": f"Document {document_id[:8]}",
                        "filename": "Unknown",
                        "content_type": "application/pdf",
                        "source_metadata": {"error": "Document metadata not found"}
                    }
                    enriched_results.append(enriched_result)

            except Exception as e:
                logger.warning(f"Failed to get metadata for document {document_id}: {e}")
                # Use original result with error indication
                enriched_result = {
                    **result,
                    "document_name": f"Document {document_id[:8]}",
                    "filename": "Error loading metadata",
                    "content_type": "application/pdf",
                    "source_metadata": {"error": str(e)}
                }
                enriched_results.append(enriched_result)

        return SemanticSearchResponse(
            success=True,
            query=request.query,
            results=enriched_results,
            total_results=len(search_results),
            metadata={
                "searched_documents": len(document_ids),
                "similarity_threshold": request.similarity_threshold,
                "returned_results": len(enriched_results),
                "metadata_enriched": True
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in semantic search: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@router.get(
    "/search/health",
    response_model=SuccessResponse,
    summary="Search service health check",
    description="Check the health and availability of search and RAG services"
)
async def search_health_check(
    rag: RAGService = Depends(get_rag_service)
) -> SuccessResponse:
    """
    Check the health of search and RAG services.
    
    This endpoint provides information about the availability and status
    of the RAG service and its components.
    """
    try:
        health_status = await rag.health_check()
        
        return SuccessResponse(
            success=True,
            message="Search and RAG services are operational",
            data=health_status
        )
        
    except Exception as e:
        logger.error(f"Error in search health check: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Health check failed: {str(e)}"
        )


# ============================================================================
# NEW MULTI-MODAL ENDPOINTS
# ============================================================================

async def get_material_visual_search_service() -> MaterialVisualSearchService:
    """Dependency to get Material Visual Search service instance."""
    try:
        # Try to initialize the service
        service = MaterialVisualSearchService()
        return service
    except Exception as e:
        logger.error(f"Failed to initialize Material Visual Search service: {e}")
        # Return a fallback service instead of raising an exception
        return MaterialVisualSearchService(config={
            "supabase_url": "",
            "supabase_service_key": "",
            "enable_fallback": True
        })


@router.post(
    "/search/materials/visual",
    response_model=MaterialSearchResponse,
    summary="Material-specific visual search",
    description="Perform visual search with material property filtering and analysis"
)
async def material_visual_search(
    request: MaterialSearchRequest,
    material_search_service: MaterialVisualSearchService = Depends(get_material_visual_search_service),
    user: Dict[str, Any] = Depends(get_current_user),
) -> MaterialSearchResponse:
    """Perform material-specific visual search with advanced filtering and analysis."""
    # Authorize the caller for the requested workspace (invariant 1); the route
    # does not filter by it, so this is the check, not a value.
    await resolve_workspace_id(user, request.workspace_id)
    try:
        logger.info(f"Material visual search requested: {request.search_type}")

        # #250 H1: debit the Claude-vision material search BEFORE it runs; refund on failure.
        _billed = await meter_operation(user, "image-analyze", "material_visual_search")
        try:
            # Execute material visual search
            result = await material_search_service.search_materials(request)
        except Exception:
            refund_operation(user, _billed, "material_visual_search")
            raise

        if not result.success:
            refund_operation(user, _billed, "material_visual_search")  # #250 H1: no result produced
            raise HTTPException(
                status_code=400,
                detail="Material visual search failed"
            )

        logger.info(f"Material search completed: {result.total_results} results")
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in material visual search: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Material visual search failed: {str(e)}"
        )


@router.post(
    "/analyze/materials/image",
    response_model=SuccessResponse,
    summary="Analyze material image",
    description="Analyze a material image using integrated visual analysis"
)
async def analyze_material_image(
    request: Dict[str, Any],
    material_search_service: MaterialVisualSearchService = Depends(get_material_visual_search_service),
    user: Dict[str, Any] = Depends(get_current_user),
) -> SuccessResponse:
    """Analyze a material image using integrated visual analysis."""
    try:
        image_data = request.get("image_data")
        analysis_types = request.get("analysis_types", ["visual", "spectral", "chemical"])

        if not image_data:
            raise HTTPException(
                status_code=400,
                detail="image_data is required"
            )

        # #250 H1: debit the Claude-vision analysis BEFORE it runs; refund on failure.
        _billed = await meter_operation(user, "image-analyze", "analyze_material_image")
        try:
            # Analyze material image
            result = await material_search_service.analyze_material_image(
                image_data=image_data,
                analysis_types=analysis_types
            )
        except Exception:
            refund_operation(user, _billed, "analyze_material_image")
            raise

        if not result.get("success", False):
            refund_operation(user, _billed, "analyze_material_image")  # #250 H1: no result produced
            raise HTTPException(
                status_code=400,
                detail=f"Material image analysis failed: {result.get('error', 'Unknown error')}"
            )

        return SuccessResponse(
            success=True,
            message="Material image analysis completed",
            data=result.get("analysis", {})
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in material image analysis: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Material image analysis failed: {str(e)}"
        )


@router.get(
    "/search/materials/{material_id}/similar",
    response_model=SuccessResponse,
    summary="Find similar materials",
    description="Find materials similar to a reference material using visual and property analysis"
)
async def find_similar_materials(
    material_id: str,
    similarity_threshold: float = Query(0.75, ge=0.0, le=1.0, description="Minimum similarity threshold"),
    limit: int = Query(20, ge=1, le=100, description="Maximum number of results"),
    material_search_service: MaterialVisualSearchService = Depends(get_material_visual_search_service),
    # This route had no route-level gate at all: a caller-supplied material_id
    # went straight into a service-role search. The JWT middleware proves the
    # caller is *someone*, which is not authorization — MIVAA has no RLS
    # backstop, so the tenant has to come from the verified JWT and scope the
    # search (invariant 1 / 5, audit #18 M5-2).
    workspace_context: WorkspaceContext = Depends(get_workspace_context),
) -> SuccessResponse:
    """
    Find materials similar to a reference material.
    
    This endpoint performs:
    - Visual similarity analysis using SLIG embeddings
    - Material property comparison
    - Multi-modal similarity scoring
    - Ranked results with confidence scores
    """
    try:
        # Search for similar materials
        result = await material_search_service.search_similar_materials(
            reference_material_id=material_id,
            similarity_threshold=similarity_threshold,
            limit=limit,
            workspace_id=str(workspace_context.workspace_id),
        )
        
        if not result.get("success", False):
            raise HTTPException(
                status_code=400,
                detail=f"Similar material search failed: {result.get('error', 'Unknown error')}"
            )
        
        return SuccessResponse(
            success=True,
            message=f"Found {result.get('total_found', 0)} similar materials",
            data={
                "reference_material_id": material_id,
                "similar_materials": result.get("similar_materials", []),
                "total_found": result.get("total_found", 0),
                "search_metadata": result.get("search_metadata", {})
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error finding similar materials for {material_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Similar material search failed: {str(e)}"
        )


@router.get(
    "/search/materials/health",
    response_model=SuccessResponse,
    summary="Material visual search health check",
    description="Check health and availability of material visual search services"
)
async def material_search_health_check(
    material_search_service: MaterialVisualSearchService = Depends(get_material_visual_search_service)
) -> SuccessResponse:
    """Check the health of material visual search services."""
    try:
        health_status = await material_search_service.health_check()
        
        return SuccessResponse(
            success=True,
            message="Material visual search health check completed",
            data=health_status
        )
        
    except Exception as e:
        logger.error(f"Error in material search health check: {e}")
        return SuccessResponse(
            success=False,
            message="Material visual search health check failed"
        )


# ============================================================================
# PER-ASPECT SEARCH ENDPOINTS
#
# Pre-2026-05-04 these called _generate_specialized_clip_embeddings (which
# never existed in the SLIG codebase — the endpoints had been silently 4xx-ing
# on AttributeError since the 2026-04 CLIP→SLIG migration). They also
# referenced ImageSearchRequest fields (query_image, workspace_id,
# min_similarity) that don't exist on the schema, so even if the embedding
# method were rewired the request parsing would fail.
#
# Rewritten 2026-05-05 to use the v2 aspect architecture:
#   - Voyage 4-series 1024D queries (matches the aspect collection space)
#   - Optional query_image path runs Claude Opus vision_analysis on the
#     image, then the per-aspect serializer to build a query string Voyage-
#     embeds — exactly mirrors the ingestion pipeline so the query embedding
#     is a sibling of the row embeddings it'll be compared against.
#   - Optional query_text path skips the Opus pass and Voyage-embeds the
#     user's text directly. Cheaper (no vision call), good for "all images
#     that look like 'warm white veined marble'" style queries.
# ============================================================================


class AspectSearchRequest(BaseModel):
    """Request schema for the four /search/by-<aspect> endpoints.

    Either `query_image` or `query_text` must be provided. If both are given,
    image takes precedence (the user obviously wants per-aspect retrieval
    grounded in actual material visible in the image).
    """

    query_image: Optional[str] = Field(
        None,
        description=(
            "Base64-encoded image OR HTTPS URL. When provided, the server runs "
            "Claude Opus vision_analysis on the image and Voyage-embeds the "
            "per-aspect text derived from the result — same pipeline as ingestion."
        ),
    )
    query_text: Optional[str] = Field(
        None,
        description=(
            "Free-form text describing the aspect to match (e.g. 'warm white "
            "veined marble' for color search). Voyage-embedded directly. "
            "Cheaper than query_image; use when the user already knows the words."
        ),
    )

    workspace_id: Optional[str] = Field(None, description="Restrict results to this workspace")
    include_shared_catalogue: bool = Field(False, description="Also search the products other accounts share with this workspace")
    document_id: Optional[str] = Field(None, description="Restrict results to this document")
    limit: int = Field(10, ge=1, le=50, description="Max results to return")
    min_similarity: float = Field(0.5, ge=0.0, le=1.0, description="Drop results below this cosine similarity")

    class Config:
        json_schema_extra = {
            "example": {
                "query_text": "warm white veined marble",
                "limit": 15,
                "min_similarity": 0.6,
            }
        }


class AspectSearchResultItem(BaseModel):
    image_id: str
    similarity_score: float
    distance: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

    # Resolved from document_images + image_product_associations. Without these the caller
    # receives a correctly-ranked list of UUIDs — right answer, unusable form (#277).
    name: Optional[str] = Field(
        None,
        description="Best available label: product name, else caption, else 'Image p<N>'.",
    )
    caption: Optional[str] = None
    image_url: Optional[str] = None
    page_number: Optional[int] = None
    document_id: Optional[str] = None
    product_id: Optional[str] = Field(None, description="Product this image is associated with, if any")
    product_name: Optional[str] = None
    shared_from: Optional[str] = Field(None, description="Whose shared catalogue the product is from; empty for the account's own")


class AspectSearchResponse(BaseModel):
    success: bool
    aspect: str
    results: List[AspectSearchResultItem]
    total_results: int
    query_summary: Optional[str] = Field(
        None,
        description=(
            "The text string the server actually Voyage-embedded for the query. "
            "Surfaced so callers can see exactly what was compared — particularly "
            "useful when query_image was provided (shows the Opus output)."
        ),
    )


async def _build_aspect_query_embedding(
    aspect: str,
    query_image: Optional[str],
    query_text: Optional[str],
) -> tuple[Optional[List[float]], Optional[str], Optional[str]]:
    """Resolve `(query_image | query_text) -> (1024D Voyage embedding, source text, error)`."""
    from app.services.search.aspect_query import aspect_query_embedding

    return await aspect_query_embedding(
        aspect=aspect,
        query_image=query_image,
        query_text=query_text,
    )


async def _run_aspect_search(
    aspect: str,
    request: AspectSearchRequest,
    user: Optional[Dict[str, Any]] = None,
) -> AspectSearchResponse:
    """Shared body for the four /search/by-<aspect> endpoints."""
    from app.services.embeddings.vecs_service import get_vecs_service

    # Bind the body-supplied workspace to the caller BEFORE anything else (invariant 1).
    # `search_specialized_embeddings` uses this as its only tenancy filter, so an
    # unbound value here reads another tenant's aspect vectors. Resolving first also
    # means a request that is about to 404 never reaches the metered vision call.
    workspace_id = await resolve_workspace_id(user or {}, request.workspace_id)

    # #250 H1: only the query_image path runs Opus vision — meter it BEFORE the call,
    # refund on failure. Text-only queries skip Opus entirely and stay free.
    _billed = 0.0
    if request.query_image:
        _billed = await meter_operation(user, "image-analyze", f"aspect_search_{aspect}")
    try:
        embedding, source_text, error = await _build_aspect_query_embedding(
            aspect=aspect,
            query_image=request.query_image,
            query_text=request.query_text,
        )
    except Exception:
        if request.query_image:
            refund_operation(user, _billed, f"aspect_search_{aspect}")
        raise
    if error:
        if request.query_image:
            refund_operation(user, _billed, f"aspect_search_{aspect}")
        raise HTTPException(status_code=400, detail=error)

    from app.services.search.image_results import enrich_image_rows, apply_enrichment
    vecs_svc = get_vecs_service()

    async def _hits(owner_id: Optional[str], fetch: int) -> List[Dict[str, Any]]:
        return await vecs_svc.search_specialized_embeddings(
            query_embedding=embedding,
            embedding_type=aspect,
            limit=fetch,
            workspace_id=owner_id,
            document_id=request.document_id,
            include_metadata=True,
        )

    raw_results = await _hits(workspace_id, request.limit)

    # Apply min_similarity client-side — search_specialized_embeddings doesn't
    # accept a threshold (it converts distance → similarity inside, but doesn't
    # filter). Cosine similarity sits in [-1, 1]; the cutoff is requested by
    # the caller and we trust their value.
    kept = [r for r in raw_results if (r.get("similarity_score") or 0.0) >= request.min_similarity]

    # VECS answers with a UUID and a score. Resolve each hit to what it actually depicts,
    # or the caller gets a correctly-ranked list it cannot show anyone (#277).
    enrichment = await enrich_image_rows([r.get("image_id") for r in kept], workspace_id)
    apply_enrichment(kept, enrichment)

    if request.include_shared_catalogue and workspace_id:
        from app.auth.workspace_resolution import billing_user_id
        from app.services.search.shared_catalogue import shared_sources
        for source in await shared_sources(get_supabase_client().client, workspace_id, billing_user_id(user or {})):
            visible = set(source["product_ids"])
            rows = [
                r for r in await _hits(source["workspace_id"], min(request.limit * 5, 100))
                if (r.get("similarity_score") or 0.0) >= request.min_similarity
            ]
            apply_enrichment(rows, await enrich_image_rows([r.get("image_id") for r in rows], source["workspace_id"]))
            # An image is shown only through a product this account may see.
            kept += [
                {**r, "shared_from": source["label"], "metadata": None, "document_id": None}
                for r in rows if r.get("product_id") in visible
            ]
        kept.sort(key=lambda r: r.get("similarity_score") or 0.0, reverse=True)
        kept = kept[:request.limit]

    filtered = [
        AspectSearchResultItem(
            image_id=r.get("image_id"),
            similarity_score=r.get("similarity_score"),
            distance=r.get("distance"),
            metadata=r.get("metadata"),
            name=r.get("name"),
            caption=r.get("caption"),
            image_url=r.get("image_url"),
            page_number=r.get("page_number"),
            document_id=r.get("document_id"),
            product_id=r.get("product_id"),
            product_name=r.get("product_name"),
            shared_from=r.get("shared_from"),
        )
        for r in kept
    ]

    logger.info(
        f"✅ /search/by-{aspect}: {len(filtered)}/{len(raw_results)} results above min_similarity "
        f"(query_path={'image' if request.query_image else 'text'})"
    )

    return AspectSearchResponse(
        success=True,
        aspect=aspect,
        results=filtered,
        total_results=len(filtered),
        query_summary=source_text,
    )


@router.post(
    "/search/by-color",
    response_model=AspectSearchResponse,
    summary="Search images by color palette",
    description=(
        "Per-aspect search against `image_color_embeddings`. With query_image, "
        "the server runs vision_analysis and Voyage-embeds the resulting "
        "VisionAnalysis.colors[] string. With query_text, it Voyage-embeds your "
        "text directly. Either way the query lives in the same Voyage 1024D "
        "space as the rows it's compared against."
    ),
)
async def search_by_color(
    request: AspectSearchRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> AspectSearchResponse:
    return await _run_aspect_search("color", request, user)


@router.post(
    "/search/by-texture",
    response_model=AspectSearchResponse,
    summary="Search images by texture pattern",
    description=(
        "Per-aspect search against `image_texture_embeddings`. Source field set: "
        "VisionAnalysis.textures[] + finish. See /search/by-color for the query "
        "model — same shape across the four aspect endpoints."
    ),
)
async def search_by_texture(
    request: AspectSearchRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> AspectSearchResponse:
    return await _run_aspect_search("texture", request, user)


@router.post(
    "/search/by-style",
    response_model=AspectSearchResponse,
    summary="Search images by design style",
    description=(
        "Per-aspect search against `image_style_embeddings`. Source field set: "
        "VisionAnalysis.style + surface_pattern + applications."
    ),
)
async def search_by_style(
    request: AspectSearchRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> AspectSearchResponse:
    return await _run_aspect_search("style", request, user)


@router.post(
    "/search/by-material",
    response_model=AspectSearchResponse,
    summary="Search images by material type",
    description=(
        "Per-aspect search against `image_material_embeddings`. Source field set: "
        "VisionAnalysis.material_type + category + subcategory."
    ),
)
async def search_by_material(
    request: AspectSearchRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> AspectSearchResponse:
    return await _run_aspect_search("material", request, user)


