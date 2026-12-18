"""DataForSEO Merchant API client — Google Shopping panel / merchant listings."""

import asyncio
import logging
import re
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from app.modules._core.cost_logger import CostAttribution as _CoreCostAttribution
from app.services.integrations import dataforseo_serp_targeting as serp_targeting
from app.services.integrations.dataforseo_unified_client import (
    DFS_CALL_CREDITS, get_dataforseo_client,
)

logger = logging.getLogger(__name__)

MODULE_SLUG = "price-monitoring"
# DataForSEO Merchant products is async-only: task_post → poll task_get.
# No /live/advanced endpoint for this data set (returns HTTP 404).
TASK_POST_ENDPOINT = "/merchant/google/products/task_post"
TASK_GET_ENDPOINT = "/merchant/google/products/task_get/advanced/{task_id}"
# Priority 2 = "up to 60s turnaround", $0.002 per request. Priority 1 is cheaper
# ($0.001) but can take up to 45min — unusable for a live API call.
TASK_PRIORITY = 2
HTTP_TIMEOUT_S = 15.0      # per HTTP call; polling loop has its own budget
MAX_POLL_SECONDS = 45.0    # overall budget — if task not ready by then, we bail with empty
POLL_INTERVAL_S = 3.0      # gap between task_get polls


# ISO country → DataForSEO location_code. Covers the common markets.
# Full list at DataForSEO docs; this is just the hot set.
_LOCATION_CODES: Dict[str, int] = {
    "US": 2840,
    "GB": 2826, "UK": 2826,
    "DE": 2276,
    "FR": 2250,
    "IT": 2380,
    "ES": 2724,
    "NL": 2528,
    "BE": 2056,
    "PT": 2620,
    "GR": 2300,
    "BG": 2100,
    "RO": 2642,
    "CY": 2196,
    "PL": 2616,
    "CZ": 2203,
    "SK": 2703,
    "HU": 2348,
    "AT": 2040,
    "CH": 2756,
    "SE": 2752,
    "DK": 2208,
    "NO": 2578,
    "FI": 2246,
    "IE": 2372,
    "TR": 2792,
    "CA": 2124,
    "AU": 2036,
}


class MerchantHit(BaseModel):
    """One Google Shopping merchant listing."""
    retailer_name: str
    product_url: str
    price: float
    original_price: Optional[float] = None  # "was" / strikethrough price on the Shopping card
    currency: str
    product_title: Optional[str] = None
    image_url: Optional[str] = None
    rating_value: Optional[float] = None
    rating_votes: Optional[int] = None
    shipping: Optional[str] = None


class MerchantSearchResult(BaseModel):
    success: bool
    hits: List[MerchantHit] = []
    raw_results_count: int = 0  # pre-dedupe count, for cost tracking
    credits_used: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    error: Optional[str] = None


class DataForSeoMerchantService:
    """Google Shopping via DataForSEO's Merchant API, through the unified client."""

    @property
    def configured(self) -> bool:
        return bool(get_dataforseo_client().b64)

    # ────────── Public API ──────────

    async def search_shopping(
        self,
        product_name: str,
        dimensions: Optional[str] = None,
        country_code: Optional[str] = None,
        limit: int = 20,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        product_id: Optional[str] = None,
        tracked_query_id: Optional[str] = None,
    ) -> MerchantSearchResult:
        """Merchants with a visible price for this product on Google Shopping.

        The task_post is debited to `user_id` before it goes out and booked at the cost
        DataForSEO reports; the task_get polls are free and book nothing until they answer.
        """
        client = get_dataforseo_client()
        if not client.b64:
            return MerchantSearchResult(success=False, error="DATAFORSEO credentials not configured")

        query = f"{product_name} {dimensions}".strip() if dimensions else product_name
        location_code = _LOCATION_CODES.get((country_code or "").upper(), _LOCATION_CODES["GR"])
        attribution = _CoreCostAttribution(
            subject_key="tracked_query_id", subject_id=tracked_query_id,
            user_id=user_id, workspace_id=workspace_id, product_id=product_id,
            module_slug=MODULE_SLUG,
        )
        task_body = [{
            "keyword": query,
            "location_code": location_code,
            "language_code": "en",  # DataForSEO handles multilingual results internally
            "depth": min(max(limit, 10), 40),
            "priority": TASK_PRIORITY,
        }]

        start = time.time()

        def _elapsed() -> int:
            return int((time.time() - start) * 1000)

        post = await client.request(
            TASK_POST_ENDPOINT, task_body, attribution=attribution, log_kind="labs",
            operation="merchant.google.products.task_post", timeout=HTTP_TIMEOUT_S,
        )
        if not post.ok:
            return MerchantSearchResult(success=False, latency_ms=_elapsed(),
                                        error=f"dataforseo task_post: {post.error}")
        task_id = next((t.get("id") for t in (post.raw.get("tasks") or [])
                        if isinstance(t, dict) and t.get("id")), None)
        if not task_id:
            return MerchantSearchResult(success=False, latency_ms=_elapsed(),
                                        error="dataforseo task_post returned no task id")
        charged = DFS_CALL_CREDITS if user_id else 0

        deadline = start + MAX_POLL_SECONDS
        while time.time() < deadline:
            await asyncio.sleep(POLL_INTERVAL_S)
            got = await client.request(
                TASK_GET_ENDPOINT.format(task_id=task_id), method="GET",
                attribution=attribution, log_kind="labs",
                operation="merchant.google.products.task_get", already_billed=True,
                timeout=HTTP_TIMEOUT_S,
            )
            if got.ok:
                hits, raw_count = self._parse_response(got.raw, limit=limit)
                return MerchantSearchResult(
                    success=True, hits=hits, raw_results_count=raw_count,
                    credits_used=charged, latency_ms=_elapsed(), cost_usd=post.cost_usd,
                )
            if not serp_targeting.is_task_pending(got.error):
                return MerchantSearchResult(success=False, latency_ms=_elapsed(),
                                            error=f"dataforseo task_get: {got.error}")

        return MerchantSearchResult(
            success=False, latency_ms=_elapsed(),
            error=f"dataforseo task not ready within {MAX_POLL_SECONDS}s (task_id={task_id})",
        )

    # ────────── Internals ──────────

    def _parse_response(self, data: Dict[str, Any], limit: int) -> tuple[List[MerchantHit], int]:
        """DataForSEO Merchant /products/task_get/advanced response shape:
        {
        tasks: [{
        result: [{
        items: [
        {
        """
        tasks = data.get("tasks") or []
        if not tasks:
            return [], 0
        result_container = (tasks[0].get("result") or [{}])[0]
        items = result_container.get("items") or []

        hits: List[MerchantHit] = []
        seen_keys = set()
        raw_count = len(items)
        for item in items:
            if item.get("type") != "google_shopping_serp":
                continue

            price_value = item.get("price")
            currency = item.get("currency") or "USD"
            if price_value is None:
                continue

            # Retailer name preference: seller > domain > derived from URL > fallback
            seller = item.get("seller") or item.get("domain")
            shopping_url = item.get("shopping_url") or ""
            if not seller and shopping_url:
                # Fall back to "Google Shopping" — the shopping_url is a google.com
                # redirect anyway; the UI can label it as an aggregator entry.
                seller = "Google Shopping"
            if not seller:
                continue

            url = shopping_url or item.get("url") or ""
            if not url:
                continue

            # Dedupe by (seller, product title) so we don't collapse distinct products
            # from the same merchant when they legitimately have different prices.
            title = item.get("title") or ""
            key = f"{str(seller).strip().lower()}::{title[:80].lower()}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            try:
                price_f = float(price_value)
            except (TypeError, ValueError):
                continue

            # old_price: strikethrough "was" price on the Shopping card. Nullable.
            old_price_raw = item.get("old_price")
            try:
                original_price_f = float(old_price_raw) if old_price_raw is not None else None
            except (TypeError, ValueError):
                original_price_f = None
            # Sanity: only keep if it's actually higher than current
            if original_price_f is not None and original_price_f <= price_f:
                original_price_f = None

            # product_rating is a dict with value + votes_count
            rating = item.get("product_rating") or {}
            rating_val = rating.get("value") if isinstance(rating, dict) else None
            rating_votes = rating.get("votes_count") if isinstance(rating, dict) else None

            # product_images is a list of dicts; grab the first image_url
            imgs = item.get("product_images") or []
            image_url = imgs[0].get("image_url") if isinstance(imgs, list) and imgs and isinstance(imgs[0], dict) else None

            hits.append(MerchantHit(
                retailer_name=str(seller),
                product_url=self._clean_url(str(url)),
                price=price_f,
                original_price=original_price_f,
                currency=str(currency),
                product_title=str(title) if title else None,
                image_url=str(image_url) if image_url else None,
                rating_value=float(rating_val) if rating_val is not None else None,
                rating_votes=int(rating_votes) if rating_votes is not None else None,
                shipping=None,
            ))
            if len(hits) >= limit:
                break

        hits.sort(key=lambda h: h.price)
        return hits, raw_count

    @staticmethod
    def _clean_url(url: str) -> str:
        # DataForSEO sometimes returns Google redirect URLs; strip the redirect wrapper.
        m = re.match(r"https?://(?:www\.)?google\.[a-z.]+/aclk\?.*?adurl=([^&]+)", url)
        if m:
            from urllib.parse import unquote
            return unquote(m.group(1))
        return url


_service: Optional[DataForSeoMerchantService] = None


def get_dataforseo_merchant_service() -> DataForSeoMerchantService:
    global _service
    if _service is None:
        _service = DataForSeoMerchantService()
    return _service
