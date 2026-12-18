"""Document Entities API Routes"""

import logging
from typing import Dict, Any, Optional, List
from fastapi import APIRouter, HTTPException, Depends, status, Query
from pydantic import BaseModel

from app.dependencies import (
    assert_product_in_workspace,
    get_current_user,
    get_supabase_client,
    get_workspace_context,
    resolve_workspace_id,
)
from app.schemas.auth import WorkspaceContext

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/document-entities", tags=["Document Entities"])


# ============================================================================
# Request/Response Models
# ============================================================================

class DocumentEntityResponse(BaseModel):
    """Response model for a document entity."""
    id: str
    entity_type: str
    name: str
    description: Optional[str] = None
    page_range: Optional[List[int]] = None
    factory_name: Optional[str] = None
    factory_group: Optional[str] = None
    manufacturer: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None

    class Config:
        schema_extra = {
            "example": {
                "id": "550e8400-e29b-41d4-a716-446655440000",
                "entity_type": "certificate",
                "name": "ISO 9001:2015",
                "description": "Quality Management System certification",
                "page_range": [45, 46],
                "factory_name": "Castellón Factory",
                "factory_group": "Harmony Group",
                "manufacturer": "Harmony Materials",
                "metadata": {
                    "certificate_type": "quality_management",
                    "issue_date": "2024-01-15",
                    "expiry_date": "2027-01-15",
                    "certifying_body": "TÜV SÜD",
                    "standards": ["ISO 9001:2015"]
                },
                "created_at": "2024-01-15T10:30:00Z"
            }
        }


class ProductDocumentRelationshipResponse(BaseModel):
    """Response model for product-document relationship."""
    id: str
    product_id: str
    document_entity_id: str
    relationship_type: str
    relevance_score: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None

    class Config:
        schema_extra = {
            "example": {
                "id": "660e8400-e29b-41d4-a716-446655440000",
                "product_id": "770e8400-e29b-41d4-a716-446655440000",
                "document_entity_id": "550e8400-e29b-41d4-a716-446655440000",
                "relationship_type": "certification",
                "relevance_score": 0.95,
                "metadata": {
                    "linking_method": "ai_discovery",
                    "confidence": 0.95
                },
                "created_at": "2024-01-15T10:30:00Z"
            }
        }


# ============================================================================
# API Endpoints
# ============================================================================

def _failed(what: str, error: Exception) -> HTTPException:
    logger.error("Error getting %s: %s", what, error)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Failed to get {what}",
    )


@router.get("/", response_model=List[DocumentEntityResponse])
async def get_document_entities(
    workspace_id: str = Query(..., description="Workspace ID"),
    entity_type: Optional[str] = Query(None, description="Filter by entity type (certificate, logo, specification, etc.)"),
    factory_name: Optional[str] = Query(None, description="Filter by factory name"),
    factory_group: Optional[str] = Query(None, description="Filter by factory group"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of entities to return"),
    offset: int = Query(0, ge=0, description="Number of entities to skip"),
    supabase=Depends(get_supabase_client),
    current_user: dict = Depends(get_current_user),
):
    """Get all document entities for a workspace."""
    workspace_id = await resolve_workspace_id(current_user, workspace_id)
    try:
        query = supabase.client.table("document_entities").select("*").eq("workspace_id", workspace_id)
        for column, value in (
            ("entity_type", entity_type), ("factory_name", factory_name), ("factory_group", factory_group),
        ):
            if value:
                query = query.eq(column, value)
        return query.order("id").range(offset, offset + limit - 1).execute().data or []
    except Exception as e:
        raise _failed("document entities", e)


@router.get("/{entity_id}", response_model=DocumentEntityResponse)
async def get_document_entity(
    entity_id: str,
    supabase=Depends(get_supabase_client),
    ctx: WorkspaceContext = Depends(get_workspace_context),
):
    """Get a specific document entity by ID."""
    try:
        rows = (
            supabase.client.table("document_entities").select("*")
            .eq("id", entity_id).eq("workspace_id", ctx.workspace_id).limit(1).execute()
        ).data
    except Exception as e:
        raise _failed("document entity", e)
    if not rows:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document entity not found")
    return rows[0]


@router.get("/product/{product_id}", response_model=List[DocumentEntityResponse])
async def get_entities_for_product(
    product_id: str,
    entity_type: Optional[str] = Query(None, description="Filter by entity type"),
    supabase=Depends(get_supabase_client),
    ctx: WorkspaceContext = Depends(get_workspace_context),
):
    """Get all document entities linked to a specific product."""
    await assert_product_in_workspace(product_id, {"workspace_id": ctx.workspace_id})
    try:
        query = (
            supabase.client.table("product_document_relationships")
            .select("document_entities!inner(*)")
            .eq("product_id", product_id)
            .eq("document_entities.workspace_id", ctx.workspace_id)
        )
        if entity_type:
            query = query.eq("document_entities.entity_type", entity_type)
        return [row["document_entities"] for row in (query.execute().data or [])]
    except Exception as e:
        raise _failed("entities for product", e)


@router.get("/factory/{factory_name}", response_model=List[DocumentEntityResponse])
async def get_entities_by_factory(
    factory_name: str,
    entity_type: Optional[str] = Query(None, description="Filter by entity type"),
    supabase=Depends(get_supabase_client),
    ctx: WorkspaceContext = Depends(get_workspace_context),
):
    """Get all document entities for a specific factory."""
    try:
        query = (
            supabase.client.table("document_entities").select("*")
            .eq("factory_name", factory_name).eq("workspace_id", ctx.workspace_id)
        )
        if entity_type:
            query = query.eq("entity_type", entity_type)
        return query.execute().data or []
    except Exception as e:
        raise _failed("entities by factory", e)


@router.get("/relationships/product/{product_id}", response_model=List[ProductDocumentRelationshipResponse])
async def get_product_document_relationships(
    product_id: str,
    supabase=Depends(get_supabase_client),
    ctx: WorkspaceContext = Depends(get_workspace_context),
):
    """Get all document entity relationships for a specific product."""
    await assert_product_in_workspace(product_id, {"workspace_id": ctx.workspace_id})
    try:
        return (
            supabase.client.table("product_document_relationships").select("*")
            .eq("product_id", product_id).execute()
        ).data or []
    except Exception as e:
        raise _failed("product-document relationships", e)
