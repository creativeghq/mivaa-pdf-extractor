"""
Central dependency injection module for the Mivaa PDF Extractor service.

This module provides centralized dependency injection functions for:
- Service instances (Supabase, RAG Service, MaterialKai, PDF Processor)
- Authentication and authorization
- Request context and workspace validation

Security Note: Authentication dependencies enforce JWT validation and workspace isolation.
"""

from typing import Optional, Dict, Any
import os
import uuid

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.auth.workspace_resolution import (
    WorkspaceAccessDenied,
    is_service_caller,  # noqa: F401  (re-exported for routes)
    resolve_workspace_id as _resolve_workspace_id,
)
from app.config import get_settings
from app.middleware.jwt_auth import JWTAuthMiddleware
from app.schemas.auth import WorkspaceContext
from app.services.core.supabase_client import get_supabase_client as _get_supabase_client
from app.services.search.rag_service import RAGService
from app.services.pdf.pdf_processor import PDFProcessor

# Initialize security scheme
security = HTTPBearer()

# Initialize settings
settings = get_settings()

# ============================================================================
# Service Dependencies (Using app.state for consistency)
# ============================================================================

def get_supabase_client():
    """
    Get Supabase client instance.

    Uses the global singleton instance initialized at startup.

    Returns:
        SupabaseClient instance

    Raises:
        HTTPException: If Supabase client is not initialized
    """
    client = _get_supabase_client()

    if not client.client:
        raise HTTPException(
            status_code=503,
            detail="Database service is not available. Please check configuration."
        )

    return client


async def get_material_kai_service(request: Request):
    """
    Get Material Kai service instance from app state.

    Args:
        request: FastAPI request object to access app.state

    Returns:
        MaterialKaiService instance

    Raises:
        HTTPException: If Material Kai service is not available
    """
    if hasattr(request.app.state, 'material_kai_service') and request.app.state.material_kai_service:
        return request.app.state.material_kai_service

    raise HTTPException(
        status_code=503,
        detail="Material Kai service is not available. Please check service configuration."
    )


async def get_rag_service(request: Request) -> RAGService:
    """
    Get RAG service instance from app state (lazy-loaded).

    The RAG service is initialized on first use through the component manager.
    This ensures efficient resource usage and proper lifecycle management.

    Args:
        request: FastAPI request object to access app.state

    Returns:
        RAGService instance

    Raises:
        HTTPException: If RAG service is not available
    """
    # Check if RAG service is already loaded in app state
    if hasattr(request.app.state, 'rag_service') and request.app.state.rag_service:
        service = request.app.state.rag_service
        if service.available:
            return service

    # Try to lazy load via component manager
    if hasattr(request.app.state, 'component_manager') and request.app.state.component_manager:
        try:
            service = await request.app.state.component_manager.get("rag_service")
            if service and service.available:
                request.app.state.rag_service = service
                return service
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Failed to lazy load RAG service: {e}")

    raise HTTPException(
        status_code=503,
        detail="RAG service is not available. Please check service configuration."
    )


_pdf_processor_singleton: Optional[PDFProcessor] = None

def get_pdf_processor():
    """
    Get PDF processor singleton instance.

    Reuses the same PDFProcessor across requests to avoid re-creating
    the ThreadPoolExecutor and re-importing heavy CV2/scipy modules.

    Returns:
        PDFProcessor instance
    """
    global _pdf_processor_singleton
    if _pdf_processor_singleton is None:
        _pdf_processor_singleton = PDFProcessor()
    return _pdf_processor_singleton


# ============================================================================
# Authentication Dependencies
# ============================================================================

# Singleton JWT middleware — avoids re-instantiation + settings parse per request
_jwt_middleware_singleton: Optional[JWTAuthMiddleware] = None

def _get_jwt_middleware() -> JWTAuthMiddleware:
    global _jwt_middleware_singleton
    if _jwt_middleware_singleton is None:
        _jwt_middleware_singleton = JWTAuthMiddleware(None)
    return _jwt_middleware_singleton


async def _confine_claims(request: Request, claims: Dict[str, Any]) -> Dict[str, Any]:
    """The claims with `workspace_id` replaced by one the caller is a verified member of.

    A Supabase token without app_metadata.workspace_id carries a DEFAULT (the operator's
    workspace), so the raw claim is never an identity. None = no verified workspace.
    """
    if is_trusted_service_caller(claims):
        return claims
    try:
        workspace_id = str((await get_workspace_context(request, claims)).workspace_id)
    except HTTPException:
        workspace_id = None
    return {**claims, "workspace_id": workspace_id}


async def verify_internal_access(request: Request) -> Optional[Dict[str, Any]]:
    """Auth gate for routes the JWT middleware cannot cover."""
    secret = os.getenv("CRON_SECRET")
    if secret and request.headers.get("x-cron-secret") == secret:
        return None
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        try:
            claims = await _get_jwt_middleware()._validate_token(auth.split(" ", 1)[1])
            if claims:
                return await _confine_claims(request, claims)
        except Exception:
            pass
    raise HTTPException(status_code=401, detail="Unauthorized: internal endpoint requires a valid token or x-cron-secret")


def current_user_id(user: Any) -> str:
    """The caller's user id, from whatever shape the auth dependency handed back."""
    if isinstance(user, dict):
        uid = user.get("sub") or user.get("user_id")
    else:
        uid = getattr(user, "id", None) or getattr(user, "sub", None)
    if not uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated token carries no user id",
        )
    return str(uid)


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> Dict[str, Any]:
    """
    Extract and validate the current authenticated user from JWT token.

    Args:
        request: FastAPI request object
        credentials: HTTP Bearer token credentials

    Returns:
        Dict containing user information and claims

    Raises:
        HTTPException: If token is invalid or user is not authenticated
    """
    try:
        jwt_middleware = _get_jwt_middleware()

        # Validate token and extract claims
        claims = await jwt_middleware._validate_token(credentials.credentials)

        if not claims:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )

        # The edge authenticates a kai_ key, debits it, then calls as MIVAA's service identity + X-Acting-User.
        acting = (request.headers.get("X-Acting-User") or "").strip()
        if acting and is_service_caller(claims):
            try:
                acting_id = str(uuid.UUID(acting))
            except ValueError:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="X-Acting-User must be a user id")
            return {"sub": acting_id, "user_id": acting_id, "role": "authenticated", "acting_via": "service", "permissions": []}

        state = getattr(request, "state", None)
        validated = getattr(state, "workspace_id", None)
        if (
            validated
            and not is_service_caller(claims)
            and getattr(state, "auth_user_id", None) == str(claims.get("sub"))
        ):
            return {**claims, "workspace_id": validated}

        return claims

    except HTTPException:
        raise  # Re-raise auth exceptions directly without wrapping
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Authentication failed: {str(e)}",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def get_workspace_context(
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user)
) -> WorkspaceContext:
    """The workspace this request acts in, membership-verified.

    `X-Workspace-Id` (the app's active workspace) wins when the caller is an active
    member of it, and is refused with 404 when they are not. Without it, the token's
    workspace (app_metadata, else the caller's sole active membership) is used.
    """
    try:
        jwt_middleware = _get_jwt_middleware()
        workspace_context = await jwt_middleware._extract_workspace_context(user)
        requested = (request.headers.get("X-Workspace-Id") or "").strip()

        if requested:
            if workspace_context and str(workspace_context.workspace_id) == requested:
                return workspace_context
            user_id = str(user.get("sub") or "")
            if is_service_caller(user) or (
                user_id and await jwt_middleware._validate_workspace_access(user_id, requested)
            ):
                return WorkspaceContext(
                    workspace_id=requested,
                    user_id=user_id,
                    role=workspace_context.role if workspace_context else "member",
                    permissions=list(user.get("permissions") or []),
                )
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

        if not workspace_context:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing workspace context; send X-Workspace-Id",
            )
        return workspace_context

    except HTTPException:
        raise
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("Workspace validation failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing workspace context",
        )


def _is_platform_operator(sb: Any, user_id: str) -> bool:
    """An active owner/admin of the root workspace. Raises when the lookup fails."""
    rows = (
        sb.table("workspace_members").select("workspace_id, workspaces!inner(is_root)")
        .eq("user_id", user_id).eq("status", "active")
        .in_("role", ["owner", "admin"]).eq("workspaces.is_root", True)
        .limit(1).execute()
    )
    return bool(rows.data)


async def require_workspace_capability(
    user_id: Optional[str],
    workspace_id: Optional[str],
    capability: str,
) -> None:
    """Refuse unless `user_id` holds `capability` in `workspace_id` (fails closed).

    Membership alone is not enough: a `client` or `warehouse` login is a member too
    (invariant 1, #493). `has_workspace_capability()` reads `auth.uid()`, which the
    service-role client does not carry, so the same rule is evaluated here.
    """
    from app.utils.tenancy import capability_is_held

    if not user_id or not workspace_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    try:
        sb = _get_supabase_client().client
        member = (
            sb.table("workspace_members").select("role")
            .eq("user_id", str(user_id)).eq("workspace_id", str(workspace_id))
            .eq("status", "active").limit(1).execute()
        )
        rows = member.data or []
        if not rows:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
        matrix = sb.rpc("workspace_role_capability_matrix", {}).execute()
        held = capability_is_held(
            member_role=rows[0].get("role"),
            capability=capability,
            matrix_rows=matrix.data or [],
            is_platform_operator=_is_platform_operator(sb, str(user_id)),
        )
    except HTTPException:
        raise
    except Exception as e:
        import logging
        logging.getLogger(__name__).error("Capability check %s failed: %s", capability, e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not verify permissions; refusing the operation.",
        )
    if not held:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"This action requires the '{capability}' capability in this workspace.",
        )


# ============================================================================
# Workspace resolution (BOLA — pentest #250 invariant 1)
# ============================================================================


async def resolve_workspace_id(
    claims: Dict[str, Any],
    requested_workspace_id: Optional[str],
    request: Optional[Request] = None,
) -> Optional[str]:
    """Bind a caller-supplied `workspace_id` to the authenticated identity."""
    jwt_middleware = _get_jwt_middleware()

    async def _is_member(user_id: str, workspace_id: str) -> bool:
        return await jwt_middleware._validate_workspace_access(user_id, workspace_id)

    try:
        return await _resolve_workspace_id(
            claims,
            requested_workspace_id,
            is_member=_is_member,
            validated_workspace_id=getattr(getattr(request, "state", None), "workspace_id", None),
        )
    except WorkspaceAccessDenied as denied:
        # The rule module raises a plain exception so it stays importable with pytest
        # alone; the HTTP mapping belongs here. Detail is deliberately bare — naming
        # the workspace back to a caller who does not belong to it is the leak.
        import logging
        logging.getLogger(__name__).warning(
            "Workspace access denied: user %s requested workspace %s",
            denied.user_id, denied.workspace_id,
        )
        raise HTTPException(status_code=denied.status_code, detail="Not found")


# ============================================================================
# Permission Dependencies
# ============================================================================

def require_permission(permission: str):
    """
    Create a dependency that requires a specific permission.
    
    Args:
        permission: Required permission string (e.g., 'pdf:read', 'pdf:write')
        
    Returns:
        Dependency function that validates the permission
    """
    async def permission_dependency(
        workspace_context: WorkspaceContext = Depends(get_workspace_context)
    ) -> WorkspaceContext:
        """Validate that the user has the required permission."""
        if not workspace_context.has_permission(permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required: {permission}"
            )
        return workspace_context
    
    return permission_dependency


# ============================================================================
# Convenience Permission Dependencies
# ============================================================================

# PDF processing permissions
require_pdf_read = require_permission("pdf:read")
require_pdf_write = require_permission("pdf:write")
require_pdf_delete = require_permission("pdf:delete")

# Document management permissions
require_document_read = require_permission("document:read")
require_document_write = require_permission("document:write")
require_document_delete = require_permission("document:delete")

# Search permissions
require_search_read = require_permission("search:read")

# Image processing permissions
require_image_read = require_permission("image:read")
require_image_write = require_permission("image:write")

# Admin permissions
async def require_admin(
    workspace_context: WorkspaceContext = Depends(get_workspace_context),
) -> WorkspaceContext:
    """The platform key, or a person who is a platform operator. Fails closed."""
    if workspace_context.has_permission("admin:all"):
        return workspace_context
    user_id = str(workspace_context.user_id or "")
    try:
        operator = bool(user_id) and _is_platform_operator(_get_supabase_client().client, user_id)
    except Exception as e:
        import logging
        logging.getLogger(__name__).error("Operator check failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not verify permissions; refusing the operation.",
        )
    if not operator:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions. Required: admin:all",
        )
    return workspace_context.model_copy(
        update={"permissions": [*workspace_context.permissions, "admin:all"]}
    )


# ============================================================================
# Optional Authentication Dependencies
# ============================================================================

async def get_optional_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(HTTPBearer(auto_error=False))
) -> Optional[Dict[str, Any]]:
    """
    Extract user information if authentication is provided, but don't require it.
    
    Args:
        request: FastAPI request object
        credentials: Optional HTTP Bearer token credentials
        
    Returns:
        User information if authenticated, None otherwise
    """
    if not credentials:
        return None
        
    try:
        return await get_current_user(request, credentials)
    except HTTPException:
        return None


async def get_optional_workspace_context(
    request: Request,
    user: Optional[Dict[str, Any]] = Depends(get_optional_user)
) -> Optional[WorkspaceContext]:
    """
    Extract workspace context if user is authenticated, but don't require it.
    
    Args:
        request: FastAPI request object
        user: Optional authenticated user information
        
    Returns:
        WorkspaceContext if authenticated, None otherwise
    """
    if not user:
        return None
        
    try:
        return await get_workspace_context(request, user)
    except HTTPException:
        return None


# ────────────────────────────────────────────────────────────────────────────
# Authorization for the /api/internal surface (audit #13)
# ────────────────────────────────────────────────────────────────────────────


def is_trusted_service_caller(claims: Optional[Dict[str, Any]]) -> bool:
    """True for the cron secret, the `mk_` platform key, or a service-role token.

    `verify_internal_access` returns None for the x-cron-secret path, which is by
    construction a trusted caller. Otherwise the token's own claims say what it is:
    the platform key stamps `service='mivaa'`, and a service-role JWT carries
    `role`/`aud` of `service_role`. An end user's Supabase JWT has neither.
    """
    if claims is None:
        return True
    return (
        claims.get("service") == "mivaa"
        or claims.get("role") == "service_role"
        or claims.get("aud") == "service_role"
    )


async def require_trusted_service(request: Request) -> Optional[Dict[str, Any]]:
    """Gate for internal routes that have NO user caller.

    Fails closed, and refuses an ordinary user JWT rather than admitting it the way
    `verify_internal_access` does. Use this only where a search across both repos
    shows no frontend/edge caller — otherwise the route needs an ownership check
    instead, or this will 403 a legitimate operator.
    """
    claims = await verify_internal_access(request)
    if not is_trusted_service_caller(claims):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint is callable only by the platform itself",
        )
    return claims


def _caller_workspace_or_none(claims: Optional[Dict[str, Any]]) -> Optional[str]:
    """The workspace a NON-trusted caller is confined to, or None for a trusted one.

    An untrusted caller with no verified workspace is refused: None would mean
    "unconfined" to every reader of this value.
    """
    if is_trusted_service_caller(claims):
        return None
    ws = claims.get("workspace_id") if claims else None
    if not ws:
        raise HTTPException(status_code=404, detail="Not found")
    return str(ws)


async def _assert_row_in_caller_workspace(
    *,
    table: str,
    column: str,
    row_id: str,
    claims: Optional[Dict[str, Any]],
    what: str,
) -> Dict[str, Any]:
    """Fetch `row_id` from `table` and confirm the caller may act on it.

    Returns the row. Raises 404 — never 403 — on a mismatch: telling an attacker
    "that exists but is not yours" is an id oracle (invariant 1).
    """
    sb = _get_supabase_client().client
    res = (
        sb.table(table)
        .select(f"id, {column}")
        .eq("id", row_id)
        .maybe_single()
        .execute()
    )
    row = getattr(res, "data", None)
    if not row:
        raise HTTPException(status_code=404, detail=f"{what} not found")

    caller_ws = _caller_workspace_or_none(claims)
    if caller_ws is None:
        return row

    owner_ws = row.get(column)
    if not owner_ws:
        # An unowned row is not "everyone's". Only a trusted caller may touch it —
        # `reset-job` could reset null-workspace jobs for any caller (audit #13).
        raise HTTPException(status_code=404, detail=f"{what} not found")
    if str(owner_ws) != str(caller_ws):
        raise HTTPException(status_code=404, detail=f"{what} not found")
    return row


async def assert_job_in_workspace(job_id: str, claims: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return await _assert_row_in_caller_workspace(
        table="background_jobs", column="workspace_id", row_id=job_id,
        claims=claims, what="Job",
    )


async def assert_document_in_workspace(document_id: str, claims: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return await _assert_row_in_caller_workspace(
        table="documents", column="workspace_id", row_id=document_id,
        claims=claims, what="Document",
    )


async def assert_product_in_workspace(product_id: str, claims: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return await _assert_row_in_caller_workspace(
        table="products", column="workspace_id", row_id=product_id,
        claims=claims, what="Product",
    )


async def assert_document_belongs_to(document_id: str, workspace_id: Optional[str]) -> None:
    """The document must live in the workspace the caller was already authorized for."""
    if not document_id or not workspace_id:
        return
    sb = _get_supabase_client().client
    res = (
        sb.table("documents")
        .select("id, workspace_id")
        .eq("id", document_id)
        .maybe_single()
        .execute()
    )
    row = getattr(res, "data", None)
    if not row or str(row.get("workspace_id") or "") != str(workspace_id):
        raise HTTPException(status_code=404, detail="Document not found")


async def assert_job_belongs_to(job_id: Optional[str], workspace_id: Optional[str]) -> None:
    """The job must live in the workspace the caller was already authorized for.

    `regenerate-image-embeddings` scoped the IMAGES it processed to the caller's
    workspace correctly, then wrote `background_jobs` by id alone — so passing
    another tenant's job UUID marked their job processing/completed/failed with
    attacker-controlled progress metadata, which then fed their dashboards and any
    recovery logic keyed on status (audit #13 MI-3).
    """
    if not job_id or not workspace_id:
        return
    sb = _get_supabase_client().client
    res = (
        sb.table("background_jobs")
        .select("id, workspace_id")
        .eq("id", job_id)
        .maybe_single()
        .execute()
    )
    row = getattr(res, "data", None)
    if not row or str(row.get("workspace_id") or "") != str(workspace_id):
        raise HTTPException(status_code=404, detail="Job not found")


def caller_workspace_or_none(claims: Optional[Dict[str, Any]]) -> Optional[str]:
    """Public form of _caller_workspace_or_none, for routes that filter a query.

    Returns the workspace a non-trusted caller must be confined to, or None when
    the caller is trusted (cron / platform key / service role) and legitimately
    spans tenants.
    """
    return _caller_workspace_or_none(claims)


async def assert_job_readable(job_id: str, claims: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Alias of assert_job_in_workspace, named for read paths.

    `/api/jobs/{id}` and `/api/jobs/{id}/products` are not admin-only despite the
    path — they used `verify_internal_access` and no workspace filter, so any
    authenticated caller could read another tenant's filenames, document ids,
    errors and product-processing metadata (audit #13 MI-4).
    """
    return await assert_job_in_workspace(job_id, claims)
