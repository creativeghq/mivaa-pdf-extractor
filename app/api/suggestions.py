"""
Search Suggestions API Endpoints

This module provides API endpoints for intelligent search suggestions, auto-complete,
trending searches, typo correction, and query expansion.
"""

import logging
from fastapi import APIRouter, HTTPException, Depends
from datetime import datetime

from ..schemas.suggestions import (
    AutoCompleteRequest,
    AutoCompleteResponse,
    TypoCorrectionRequest,
    TypoCorrectionResponse,
    QueryExpansionRequest,
    QueryExpansionResponse,
    SuggestionClickRequest,
    SuggestionClickResponse
)
from ..services.search.search_suggestions_service import SearchSuggestionsService
from ..services.core.supabase_client import SupabaseClient
from ..dependencies import get_current_user, get_workspace_context
from ..auth.workspace_resolution import billing_user_id
from ..schemas.auth import WorkspaceContext

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/search", tags=["Search Suggestions"])

# Initialize services
supabase_client = SupabaseClient()


async def get_suggestions_service() -> SearchSuggestionsService:
    """Dependency to get search suggestions service."""
    if not supabase_client.client:
        raise HTTPException(
            status_code=503,
            detail="Database service is not available"
        )
    return SearchSuggestionsService(supabase_client)


@router.post(
    "/autocomplete",
    response_model=AutoCompleteResponse,
    summary="Get auto-complete suggestions",
    description="Get intelligent auto-complete suggestions as user types"
)
async def autocomplete(
    request: AutoCompleteRequest,
    service: SearchSuggestionsService = Depends(get_suggestions_service),
    user: dict = Depends(get_current_user),
    # The route bound no workspace at all, and one of the sources it queries
    # (products) is tenant data - so autocomplete surfaced every tenant's
    # product names to any authenticated caller. Same shape as M3-1 (#16).
    workspace_context: WorkspaceContext = Depends(get_workspace_context),
) -> AutoCompleteResponse:
    """Get auto-complete suggestions for a partial query."""
    try:
        start_time = datetime.now()
        
        suggestions, metadata = await service.get_autocomplete_suggestions(
            query=request.query,
            workspace_id=str(workspace_context.workspace_id),
            limit=request.limit,
            user_id=billing_user_id(user),
            session_id=request.session_id,
            include_trending=request.include_trending,
            include_recent=request.include_recent,
            include_popular=request.include_popular,
            categories=request.categories
        )
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return AutoCompleteResponse(
            success=True,
            query=request.query,
            suggestions=suggestions,
            total_suggestions=len(suggestions),
            processing_time_ms=int(processing_time),
            metadata=metadata
        )
        
    except Exception as e:
        logger.error(f"Auto-complete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/typo-correction",
    response_model=TypoCorrectionResponse,
    summary="Check for typos and suggest corrections",
    description="Detect typos and suggest corrected queries"
)
async def check_typo_correction(
    request: TypoCorrectionRequest,
    service: SearchSuggestionsService = Depends(get_suggestions_service)
) -> TypoCorrectionResponse:
    """
    Check query for typos and suggest corrections.
    
    This endpoint provides:
    - Spelling correction
    - Abbreviation expansion
    - Fuzzy matching against popular searches
    - Confidence scoring
    """
    try:
        has_corrections, corrections, recommended = await service.check_typos(
            query=request.query,
            auto_apply_threshold=request.auto_apply_threshold,
            max_suggestions=request.max_suggestions
        )
        
        return TypoCorrectionResponse(
            success=True,
            original_query=request.query,
            has_corrections=has_corrections,
            corrections=corrections,
            recommended_correction=recommended,
            metadata={
                "total_corrections": len(corrections),
                "auto_apply_threshold": request.auto_apply_threshold
            }
        )
        
    except Exception as e:
        logger.error(f"Typo correction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/query-expansion",
    response_model=QueryExpansionResponse,
    summary="Expand query with synonyms and related terms",
    description="Expand search query with synonyms and related concepts"
)
async def expand_query(
    request: QueryExpansionRequest,
    service: SearchSuggestionsService = Depends(get_suggestions_service),
    user: dict = Depends(get_current_user),
    workspace_context: WorkspaceContext = Depends(get_workspace_context),
) -> QueryExpansionResponse:
    """
    Expand query with synonyms and related terms.
    
    This endpoint provides:
    - Synonym expansion
    - Related concept discovery
    - AI-powered semantic expansion
    - Suggested search variations
    """
    try:
        start_time = datetime.now()
        
        expanded_query = await service.expand_query(
            query=request.query,
            max_synonyms_per_term=request.max_synonyms_per_term,
            max_related_concepts=request.max_related_concepts,
            use_ai=request.use_ai,
            user_id=billing_user_id(user),
            workspace_id=str(workspace_context.workspace_id),
        )
        
        # Generate suggested search variations
        suggested_searches = []
        for term in expanded_query.expanded_terms[:5]:
            suggested_searches.append(f"{request.query} {term}")
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return QueryExpansionResponse(
            success=True,
            expanded_query=expanded_query,
            suggested_searches=suggested_searches,
            processing_time_ms=int(processing_time),
            metadata={
                "use_ai": request.use_ai,
                "total_synonyms": sum(len(syns) for syns in expanded_query.synonyms.values()),
                "total_related": len(expanded_query.related_concepts)
            }
        )
        
    except Exception as e:
        logger.error(f"Query expansion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/track-click",
    response_model=SuggestionClickResponse,
    summary="Track suggestion click",
    description="Track when user clicks on a search suggestion"
)
async def track_suggestion_click(
    request: SuggestionClickRequest,
    service: SearchSuggestionsService = Depends(get_suggestions_service),
    user: dict = Depends(get_current_user),
) -> SuggestionClickResponse:
    """
    Track suggestion click for analytics.
    
    This endpoint tracks:
    - Suggestion clicks
    - User satisfaction
    - Result counts
    - Position in suggestion list
    """
    try:
        success = await service.track_suggestion_click(
            suggestion_id=request.suggestion_id,
            user_id=billing_user_id(user),
            session_id=request.session_id,
            original_query=request.original_query,
            suggestion_position=request.suggestion_position,
            action_type=request.action_type,
            result_count=request.result_count,
            user_satisfied=request.user_satisfied
        )
        
        if success:
            return SuggestionClickResponse(
                success=True,
                message="Click tracked successfully"
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to track click")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Track click error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


