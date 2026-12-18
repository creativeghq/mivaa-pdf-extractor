"""Credit metering for paid MIVAA AI operations (pentest #250 H1)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import HTTPException

from app.auth.workspace_resolution import is_service_caller

logger = logging.getLogger(__name__)


def _user_id(user: Optional[Dict[str, Any]]) -> Optional[str]:
    if isinstance(user, dict):
        return user.get("sub") or user.get("user_id")
    return None


def _workspace_id(user: Optional[Dict[str, Any]]) -> Optional[str]:
    """Active workspace from the auth context, if the token carried one. When absent the
    credit router falls back to the personal wallet — so this is safe to pass through."""
    if isinstance(user, dict):
        return user.get("workspace_id") or user.get("active_workspace_id")
    return None


async def meter_operation(user: Optional[Dict[str, Any]], service_name: str, operation_type: str) -> float:
    """Debit credits up-front and return them. Fails closed: no debit, no paid work.

    0.0 only for the platform key, whose edge caller has already debited the user.
    """
    if is_service_caller(user or {}):
        return 0.0
    uid = _user_id(user)
    if not uid:
        raise HTTPException(status_code=401, detail="No payer for a paid operation")
    try:
        from app.services.integrations.credits_integration_service import get_credits_service
        res = await get_credits_service().debit_credits_for_external_service(
            user_id=uid, workspace_id=_workspace_id(user), operation_type=operation_type,
            service_name=service_name, units=1, metadata={"endpoint": operation_type},
        )
        if not res.get("success"):
            reason = str(res.get("unbilled_reason") or "").lower()
            if reason == "below_quantum":
                return 0.0
            if "insufficient" in f"{reason} {res.get('error') or ''}".lower():
                raise HTTPException(status_code=402, detail="Insufficient credits")
            logger.error("metering refused %s: %s", service_name, res.get("error"))
            raise HTTPException(status_code=503, detail="Could not charge credits; nothing was run")
        return float(res.get("credits_debited") or 0.0)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("metering failed for %s: %s", service_name, e)
        raise HTTPException(status_code=503, detail="Could not charge credits; nothing was run")


def refund_operation(user: Optional[Dict[str, Any]], credits: float, operation_type: str) -> None:
    """Best-effort refund of a prior debit when the paid upstream produced no result."""
    uid = _user_id(user)
    if not uid or not credits:
        return
    try:
        from app.services.core.supabase_client import get_supabase_client
        get_supabase_client().client.rpc("refund_credits", {
            "p_user_id": uid, "p_amount": credits,
            "p_operation_type": f"{operation_type}_refund",
            "p_description": f"Refund: {operation_type} produced no result",
            "p_metadata": {"refund": True},
            "p_workspace_id": _workspace_id(user),
        }).execute()
    except Exception as e:
        logger.warning("refund failed for %s: %s", operation_type, e)
