"""Products other accounts share with this one, searched beside its own.

Who may see what is decided in SQL (`shared_catalogue_sources`); this module only ranks within
the ids it returns and swaps each shared row's facts for the public ones.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

SearchFn = Callable[[str, Optional[Set[str]]], Awaitable[Dict[str, Any]]]

_PRIVATE_ROW_KEYS = ("workspace_id", "source_document_id", "content", "related_products")


async def shared_sources(client: Any, workspace_id: str, user_id: Optional[str]) -> List[Dict[str, Any]]:
    """`[{workspace_id, label, product_ids}]` this account may see. Raises: an unread rule is not "none"."""
    resp = await asyncio.to_thread(
        client.rpc("shared_catalogue_sources", {"p_workspace_id": workspace_id, "p_user_id": user_id}).execute
    )
    return resp.data or []


async def search_with_shared(search: SearchFn, workspace_id: str, sources: List[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    """Run `search` over the account's own products and every source, merged on the one score."""
    own, *shared = await asyncio.gather(
        search(workspace_id, None),
        *(search(s["workspace_id"], set(s["product_ids"])) for s in sources),
    )
    rows = list(own.get("results") or [])
    errors = [own["error"]] if own.get("error") else []
    for source, found in zip(sources, shared):
        if found.get("error"):
            errors.append(found["error"])
        rows += [{**r, "shared_from": source["label"]} for r in found.get("results") or []]
    rows.sort(key=lambda r: r.get("score") or 0.0, reverse=True)
    rows = rows[:top_k]
    merged = {**own, "results": rows, "total_results": len(rows)}
    merged.pop("error", None)
    if errors:
        merged["error"] = "; ".join(map(str, errors))
    return merged


async def keep_public_facts(client: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replace a shared row's metadata and attributes with their public fields; drop the row if unread."""
    ids = [r["id"] for r in rows if r.get("shared_from") and r.get("id")]
    if not ids:
        return rows
    resp = await asyncio.to_thread(client.rpc("public_product_facts", {"p_product_ids": ids}).execute)
    facts = {f["id"]: f for f in resp.data or []}
    out = []
    for row in rows:
        if not row.get("shared_from"):
            out.append(row)
            continue
        fact = facts.get(row.get("id"))
        if fact is None:
            logger.warning("shared product %s had no public facts; withheld", row.get("id"))
            continue
        public = {k: v for k, v in row.items() if k not in _PRIVATE_ROW_KEYS}
        out.append({**public, "metadata": fact["metadata"] or {}, "attributes": fact["attributes"] or {}})
    return out
