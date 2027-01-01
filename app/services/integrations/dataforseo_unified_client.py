"""DataForSEO Unified Client — single async wrapper covering EVERY major endpoint
across all 13 product families:
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from app.services.integrations import dataforseo_envelope, dataforseo_goto
from app.services.integrations import dataforseo_serp_targeting as serp_targeting
from app.services.integrations.dataforseo_ai_parsing import pick_llm_model
from app.services.integrations.mention_cost_logger import (
    CostAttribution, log_dataforseo_labs_call, log_dataforseo_serp_call,
)

logger = logging.getLogger(__name__)


_BASE = "https://api.dataforseo.com/v3"
_SANDBOX_BASE = "https://sandbox.dataforseo.com/v3"
_HTTP_TIMEOUT = 30.0
_FREE_REFUSALS = frozenset({402, 429})
_FREE_REFUSAL_RETRIES = 3
_LLM_MODEL_CACHE: Dict[str, Optional[str]] = {}
_LLM_COUNTRY_FAMILIES = frozenset({"chat_gpt", "perplexity"})

#: Credits charged per DataForSEO request. One flat unit: the provider bills per task
#: and every path here issues exactly one, so a per-endpoint table would be a second
#: source of truth for a number the response already reports as `cost`.
_DFS_CALL_CREDITS = 1
DFS_CALL_CREDITS = _DFS_CALL_CREDITS


def log_operation_slug(operation: str) -> str:
    """`serp.organic.live.advanced` -> `serp_organic_live_advanced`, for the ledger."""
    return (operation or "call").replace(".", "_").replace("/", "_")[:60]


def priced_by_caller(
    attribution: Optional[CostAttribution], *, module_slug: str,
) -> CostAttribution:
    """Attribution for a call whose credits the calling operation already took (a route door
    or a per-run reservation): logged under `module_slug`, never debited a second time."""
    from app.modules._core.cost_logger import CostAttribution as _CoreCostAttribution
    a = attribution
    return _CoreCostAttribution(
        subject_key=getattr(a, "subject_key", None) or "subject_id",
        subject_id=getattr(a, "subject_id", None),
        user_id=getattr(a, "user_id", None),
        workspace_id=getattr(a, "workspace_id", None),
        product_id=getattr(a, "product_id", None),
        refresh_run_id=getattr(a, "refresh_run_id", None),
        api_key_id=getattr(a, "api_key_id", None),
        module_slug=getattr(a, "module_slug", None) or module_slug,
        metered_upstream=True,
    )


def _reported_cost(data: Dict[str, Any]) -> Optional[float]:
    """What DataForSEO says it charged for this response, whether or not the task succeeded."""
    tasks = [t for t in (data.get("tasks") or []) if isinstance(t, dict)]
    if not tasks:
        return None
    return sum(float(t.get("cost") or 0.0) for t in tasks)



# ─────────────────────────────────────────────────────────────────────────────
# Country / language code maps (full coverage from DataForSEO Appendix)
# ─────────────────────────────────────────────────────────────────────────────

# ISO-3166 alpha-2 → DataForSEO numeric location_code. Covers ~70 markets.
COUNTRY_TO_LOCATION: Dict[str, int] = {
    "US": 2840, "GB": 2826, "UK": 2826, "CA": 2124, "AU": 2036, "NZ": 2554,
    "IE": 2372, "ZA": 2710, "IN": 2356, "SG": 2702, "HK": 2344, "JP": 2392,
    "DE": 2276, "FR": 2250, "IT": 2380, "ES": 2724, "PT": 2620, "NL": 2528,
    "BE": 2056, "AT": 2040, "CH": 2756, "PL": 2616, "CZ": 2203, "SK": 2703,
    "HU": 2348, "GR": 2300, "BG": 2100, "RO": 2642, "CY": 2196, "MT": 2470,
    # VAT-registration codes that differ from ISO-3166. Our CRM stores the VAT code
    # ("EL" for Greece, "UK" for the United Kingdom), and an unmapped code does not
    # fail here — it falls through to the US default below, so a Greek supplier gets
    # searched in Michigan and comes back "no listing" with nothing to explain why.
    "EL": 2300,
    "DK": 2208, "SE": 2752, "NO": 2578, "FI": 2246, "IS": 2352, "EE": 2233,
    "LV": 2428, "LT": 2440, "TR": 2792, "RU": 2643, "UA": 2804, "BY": 2112,
    "BR": 2076, "MX": 2484, "AR": 2032, "CL": 2152, "CO": 2170, "PE": 2604,
    "VE": 2862, "EC": 2218, "UY": 2858, "PY": 2600, "BO": 2068, "DO": 2214,
    "GT": 2320, "CR": 2188, "PA": 2591, "PR": 2630, "CU": 2192,
    "AE": 2784, "SA": 2682, "EG": 2818, "MA": 2504, "DZ": 2012, "TN": 2788,
    "LB": 2422, "JO": 2400, "IL": 2376, "QA": 2634, "KW": 2414, "BH": 2048,
    "OM": 2512, "IQ": 2368, "KE": 2404, "NG": 2566, "GH": 2288, "TZ": 2834,
    "UG": 2800, "ET": 2231, "RW": 2646, "SN": 2686,
    "MY": 2458, "TH": 2764, "VN": 2704, "ID": 2360, "PH": 2608, "KR": 2410,
    "TW": 2158, "PK": 2586, "BD": 2050, "LK": 2144, "NP": 2524,
}


def country_to_location(code: Optional[str], default: int = 2840) -> int:
    if not code:
        return default
    return COUNTRY_TO_LOCATION.get(code.upper(), default)


#: DataForSEO renamed every LLM Mentions endpoint on 2026-07-07 (Extended LLM Mentions API).
#: No sunset is published for the old names, but `historical` and the two timeseries
#: endpoints exist ONLY under the new ones. Declared here so a path appears once.
#: DataForSEO refuses a longer user_prompt. The cap is theirs, not ours.
PROMPT_MAX_CHARS = 500

LLM_MENTIONS_PATHS: Dict[str, str] = {
    "search": "/ai_optimization/llm_mentions/search_mentions/live",
    "top_pages": "/ai_optimization/llm_mentions/top_mentioned_pages/live",
    "top_domains": "/ai_optimization/llm_mentions/top_mentioned_domains/live",
    "target_metrics": "/ai_optimization/llm_mentions/target_metrics/live",
    "multi_target_metrics": "/ai_optimization/llm_mentions/multi_target_metrics/live",
    "historical": "/ai_optimization/llm_mentions/historical/live",
    "timeseries_delta": "/ai_optimization/llm_mentions/timeseries_delta/live",
    "timeseries_new_lost": "/ai_optimization/llm_mentions/timeseries_new_lost/live",
    "top_brands": "/ai_optimization/llm_mentions/top_mentioned_brands/live",
    "top_brand_categories": "/ai_optimization/llm_mentions/top_mentioned_brand_categories/live",
    "locations_and_languages": "/ai_optimization/llm_mentions/locations_and_languages",
}

#: The five endpoints that also publish a cheaper `_lite` tier. Lite drops the
#: per-row detail and keeps the counts, so it is the right call for a leaderboard
#: and the wrong one when something needs the rows behind a number.
LLM_MENTIONS_LITE: Dict[str, str] = {
    "target_metrics": "/ai_optimization/llm_mentions/target_metrics_lite/live",
    "top_pages": "/ai_optimization/llm_mentions/top_mentioned_pages_lite/live",
    "top_domains": "/ai_optimization/llm_mentions/top_mentioned_domains_lite/live",
    "top_brands": "/ai_optimization/llm_mentions/top_mentioned_brands_lite/live",
    "top_brand_categories": "/ai_optimization/llm_mentions/top_mentioned_brand_categories_lite/live",
}


def llm_mentions_path(key: str, *, lite: bool = False) -> str:
    """The path for one LLM Mentions endpoint. `lite` falls back to the full tier
    rather than raising - not every endpoint has a lite twin."""
    if lite and key in LLM_MENTIONS_LITE:
        return LLM_MENTIONS_LITE[key]
    return LLM_MENTIONS_PATHS[key]


LLM_KEYWORD_SCOPES = ("any", "question", "answer", "brand_entities", "fan_out_queries")


def _llm_mentions_body(
    *,
    keyword: Optional[str] = None,
    domain: Optional[str] = None,
    targets: Optional[List[Dict[str, str]]] = None,
    language_code: str = "en",
    country_code: Optional[str] = None,
    platform: Optional[str] = None,
    limit: Optional[int] = None,
    order_by: Optional[List[str]] = None,
    keyword_scope: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """One Extended LLM Mentions request body.

    The rename was NOT just a path change: these endpoints key on a `target` array of
    entity objects, each needing an explicit `search_filter`. Sending the old
    `{keyword, language_code}` to a new path is refused, not silently accepted.
    `location_code` is always stated because DataForSEO otherwise bills a US lookup and
    returns nothing, which reads as "nobody mentions us" (main repo #400 W2).
    """
    entities: List[Dict[str, str]] = []
    for entity in (targets or []):
        merged = {"search_filter": "include", **entity}
        entities.append(merged)
    if domain:
        entities.append({"domain": domain, "search_filter": "include"})
    if keyword:
        kw_entity: Dict[str, Any] = {"keyword": keyword, "search_filter": "include"}
        # The default scope is the whole answer with words allowed WITHIN the phrase, so a
        # two-word brand name matches any answer containing both words (a Bugatti review).
        scope = [x for x in (keyword_scope or []) if x in LLM_KEYWORD_SCOPES]
        if scope:
            kw_entity["search_scope"] = scope
        entities.append(kw_entity)
    if not entities:
        raise ValueError("llm_mentions needs at least one keyword, domain or target entity")
    if not any(e.get("search_filter") == "include" for e in entities):
        raise ValueError("llm_mentions needs at least one entity with search_filter='include'")

    body: Dict[str, Any] = {
        "target": entities[:10],
        "language_code": language_code,
        "location_code": country_to_location(country_code),
    }
    if platform:
        body["platform"] = platform
    if limit:
        body["limit"] = min(int(limit), 1000)
    if order_by:
        body["order_by"] = [str(o) for o in order_by][:3]
    return body


# ─────────────────────────────────────────────────────────────────────────────
# Client
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataForSEOResult:
    """Normalised result envelope for every call."""
    ok: bool
    items: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)
    status_code: int = 200
    cost_usd: float = 0.0
    error: Optional[str] = None
    latency_ms: int = 0


class DataForSEOUnifiedClient:
    """Thin async wrapper around the full DataForSEO API surface.

    Every method returns `DataForSEOResult`. The client handles auth, retry
    on transient 5xx, sandbox routing, cost logging, and uniform error
    surfacing — callers get a stable shape no matter which endpoint they
    hit.
    """

    def __init__(self, *, sandbox: Optional[bool] = None):
        self.sandbox = bool(int(os.getenv("DATAFORSEO_SANDBOX", "0"))) if sandbox is None else sandbox
        self.base_url = _SANDBOX_BASE if self.sandbox else _BASE
        b64 = os.getenv("DATAFORSEO_BASE64") or ""
        if not b64:
            login = os.getenv("DATAFORSEO_LOGIN") or ""
            password = os.getenv("DATAFORSEO_PASSWORD") or ""
            if login and password:
                b64 = base64.b64encode(f"{login}:{password}".encode()).decode()
        self.b64 = b64
        self._category_names: Dict[int, str] = {}
        if not self.b64:
            logger.warning("DataForSEO credentials missing — every call will fail with 401.")

    # ────────── Internal core ──────────

    async def request(
        self,
        path: str,
        body: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> DataForSEOResult:
        """Any DataForSEO endpoint by path, for a caller that builds its own task body.
        Same debit, retry, envelope check and cost row as every named method."""
        return await self._call(path, body, **kwargs)

    async def _call(
        self,
        path: str,
        body: Optional[List[Dict[str, Any]]] = None,
        *,
        method: str = "POST",
        attribution: Optional[CostAttribution] = None,
        log_kind: str = "labs",
        operation: str = "",
        already_billed: bool = False,
        timeout: float = _HTTP_TIMEOUT,
    ) -> DataForSEOResult:
        """Single HTTP call with cost logging.

        log_kind: 'labs' or 'serp' — picks the right cost-logger fn so every
                   row goes to ai_usage_logs with the proper provider field.
        operation: free-text label appearing in the cost log row (e.g.
                   'serp.organic.live.advanced').
        """
        if not self.b64:
            return DataForSEOResult(ok=False, error="DataForSEO credentials not configured", status_code=401)

        # audit #14 MV-3 — invariant 10: debit BEFORE the upstream call, and do not
        # perform the work when the debit fails.
        # A fetch of a queued task's result is free upstream; its task_post was the charge.
        charged = 0 if already_billed else self._charge_for_call(attribution, operation)
        if charged is None:
            return DataForSEOResult(
                ok=False,
                error="Insufficient credits for DataForSEO call",
                status_code=402,
            )

        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Basic {self.b64}",
            "Content-Type": "application/json",
        }
        start = time.time()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                if method == "GET":
                    resp = await client.get(url, headers=headers)
                else:
                    resp = await client.post(url, headers=headers, json=body or [])
        except httpx.RequestError as e:
            elapsed = int((time.time() - start) * 1000)
            self._log_cost(log_kind, attribution, operation, items=0, latency_ms=elapsed, success=False, error=str(e))
            self._refund_call(attribution, operation, charged)
            return DataForSEOResult(ok=False, error=f"network: {e}", latency_ms=elapsed)

        elapsed = int((time.time() - start) * 1000)
        # A funded account still has ~1 in 5 calls refused with 402 (measured 2026-10-10), and a
        # refusal costs nothing, so 402/429 get up to three more tries. 5xx keeps its single retry.
        attempt = 0
        while resp.status_code in _FREE_REFUSALS and attempt < _FREE_REFUSAL_RETRIES:
            attempt += 1
            await asyncio.sleep(1.5 * attempt)
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    if method == "GET":
                        resp = await client.get(url, headers=headers)
                    else:
                        resp = await client.post(url, headers=headers, json=body or [])
            except httpx.RequestError as e:
                elapsed = int((time.time() - start) * 1000)
                self._log_cost(log_kind, attribution, operation, items=0, latency_ms=elapsed, success=False, error=str(e))
                self._refund_call(attribution, operation, charged)
                return DataForSEOResult(ok=False, error=f"retry network: {e}", latency_ms=elapsed)
            elapsed = int((time.time() - start) * 1000)

        if resp.status_code >= 500:
            # 1 retry for 5xx. audit #14 MV-6: this used to issue client.post()
            # unconditionally, so retrying a GET silently turned it into a POST against
            # the same path — a different request to a paid API.
            self._log_cost(log_kind, attribution, f"{operation}.attempt1", items=0,
                           latency_ms=elapsed, success=False,
                           error=f"{resp.status_code} — retrying")
            await asyncio.sleep(0.5)
            retry_start = time.time()
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    if method == "GET":
                        resp = await client.get(url, headers=headers)
                    else:
                        resp = await client.post(url, headers=headers, json=body or [])
            except httpx.RequestError as e:
                elapsed = int((time.time() - retry_start) * 1000)
                self._log_cost(log_kind, attribution, operation, items=0, latency_ms=elapsed, success=False, error=str(e))
                self._refund_call(attribution, operation, charged)
                return DataForSEOResult(ok=False, error=f"retry network: {e}", latency_ms=elapsed)
            elapsed = int((time.time() - start) * 1000)

        if resp.status_code >= 400:
            err_text = resp.text[:200]
            self._log_cost(log_kind, attribution, operation, items=0, latency_ms=elapsed, success=False, error=err_text)
            self._refund_call(attribution, operation, charged)
            return DataForSEOResult(ok=False, status_code=resp.status_code, error=f"{resp.status_code}: {err_text}", latency_ms=elapsed)

        try:
            data = resp.json()
        except Exception as e:
            # audit #14 MV-5: this returned without calling _log_cost, so a paid call
            # that came back unparseable left no record at all — the one failure mode
            # you would most want in the cost table.
            self._log_cost(log_kind, attribution, operation, items=0, latency_ms=elapsed,
                           success=False, error=f"json parse: {e}")
            self._refund_call(attribution, operation, charged)
            return DataForSEOResult(ok=False, error=f"json parse: {e}", latency_ms=elapsed)

        if path.startswith("/serp/"):
            dataforseo_goto.normalize_in_place(data)

        # HTTP 2xx is not success. A rejected task returns 200 with a non-20000 body
        # code and an empty `tasks` walk, which fell through to ok=True/items=[] --
        # a caller cannot tell that from a query that genuinely matched nothing.
        # #14 was believed to have fixed this here; it had not (#18 M5-8).
        envelope_ok, envelope_reason = dataforseo_envelope.check(data)
        if not envelope_ok:
            # 40106 "partial results": DataForSEO could not fetch every page of a deep
            # SERP but returns the pages it did fetch, and those items are real. A caller
            # that finds what it is looking for in them has an answer; one that does not
            # has an UNKNOWN, not a miss. They are passed through with ok=False so the
            # caller can make exactly that distinction (seo-rank-tracker does). Three
            # Greek depth-100 queries failed this way on every attempt on 2026-09-05.
            partial_items: List[Dict[str, Any]] = []
            tasks = [t for t in (data.get("tasks") or []) if isinstance(t, dict)]
            if any(int(t.get("status_code") or 0) == 40106 for t in tasks):
                for task in tasks:
                    for r in (task.get("result") or []):
                        if isinstance(r, dict) and "items" in r:
                            partial_items.extend(r.get("items") or [])
            # A free poll of a task that is still queued is not an outcome; the row comes when it is.
            if not (already_billed and serp_targeting.is_task_pending(envelope_reason)):
                self._log_cost(log_kind, attribution, operation, items=len(partial_items), latency_ms=elapsed,
                               success=False, error=envelope_reason, cost_usd=_reported_cost(data))
            self._refund_call(attribution, operation, charged)
            return DataForSEOResult(ok=False, error=envelope_reason, raw=data, items=partial_items,
                                    status_code=resp.status_code, latency_ms=elapsed)

        items: List[Dict[str, Any]] = []
        cost = 0.0
        for task in (data.get("tasks") or []):
            cost += float(task.get("cost") or 0.0)
            for r in (task.get("result") or []):
                # Some endpoints return items[] inside result; others put data inline.
                # The test is whether the KEY exists, not whether the list is non-empty:
                # an OnPage section with nothing to report answers `items: null` inside
                # its envelope, and treating that as "inline data" handed the envelope
                # back as one item. seo-site-audit stored it as a finding, so a clean
                # crawl read "Cannot be indexed: 1" with no URL (2026-09-05).
                if isinstance(r, dict) and "items" in r:
                    items.extend(r.get("items") or [])
                else:
                    items.append(r)

        # A queued task's result repeats the cost its task_post was already booked at.
        self._log_cost(log_kind, attribution, operation, items=len(items), latency_ms=elapsed, success=True,
                       cost_usd=0.0 if already_billed else cost)
        return DataForSEOResult(ok=True, items=items, raw=data, status_code=resp.status_code,
                                cost_usd=cost, latency_ms=elapsed)

    def _charge_for_call(
        self,
        attribution: Optional[CostAttribution],
        operation: str,
    ) -> Optional[int]:
        """Debit the caller before the request goes out."""
        user_id = getattr(attribution, "user_id", None) if attribution else None
        workspace_id = getattr(attribution, "workspace_id", None) if attribution else None

        if not user_id:
            logger.info(
                "[dataforseo] %s: no payer on the attribution — proceeding UNBILLED",
                operation or "call",
            )
            return 0

        if getattr(attribution, "metered_upstream", False):
            # The edge spend gate (`_shared/tools/dataforseo-spend-gate.ts`, main repo) reserved
            # this call's credits BEFORE asking us and settles them against the `cost` we report
            # back. Charging the flat unit here as well billed every SEO-agent call twice — 134
            # calls in the 30 days to 2026-09-05, one duplicate credit each. One call, one charge:
            # the gate that measures the real cost keeps it, and this one stands down. `0` is the
            # "proceed, nothing taken" answer, so `_refund_call` will not mint a refund for it.
            logger.info(
                "[dataforseo] %s: metered by the edge spend gate — not charging again",
                operation or "call",
            )
            return 0

        try:
            from app.services.integrations.job_cost_logger import debit_credits
            ok = debit_credits(
                user_id=str(user_id),
                amount=_DFS_CALL_CREDITS,
                operation_type=f"dataforseo.{log_operation_slug(operation)}",
                workspace_id=str(workspace_id) if workspace_id else None,
            )
        except Exception as e:  # noqa: BLE001
            # A metering fault must not become free spend (invariant 10).
            logger.error("[dataforseo] debit raised for %s: %s — refusing the call", operation, e)
            return None

        if not ok:
            logger.warning("[dataforseo] debit refused for %s — not calling the API", operation)
            return None
        return _DFS_CALL_CREDITS

    def _refund_call(
        self,
        attribution: Optional[CostAttribution],
        operation: str,
        amount: Optional[int],
    ) -> None:
        """Give back a reservation when the call returned no usable result.

        Debiting before the request (invariant 10) is not a licence to keep the money
        when the request then fails. Every `ok=False` return below hands the caller
        nothing, so the credits go back — the same reserve/refund pair the route layer
        already uses for `find_competitors` and website crawls.

        A 0/None amount means nothing was taken; refunding then would MINT credits.
        """
        if not amount:
            return
        user_id = getattr(attribution, "user_id", None) if attribution else None
        workspace_id = getattr(attribution, "workspace_id", None) if attribution else None
        if not user_id:
            return
        try:
            from app.services.integrations.job_cost_logger import refund_credits
            refund_credits(
                user_id=str(user_id),
                amount=int(amount),
                operation_type=f"dataforseo.{log_operation_slug(operation)}",
                workspace_id=str(workspace_id) if workspace_id else None,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[dataforseo] refund failed for %s (non-fatal): %s", operation, e)

    def _log_cost(
        self, kind: str, attribution: Optional[CostAttribution], operation: str,
        *, items: int, latency_ms: int, success: bool, error: Optional[str] = None,
        cost_usd: Optional[float] = None,
    ) -> None:
        try:
            if kind == "serp":
                log_dataforseo_serp_call(
                    attribution=attribution, operation=operation or "serp", query=operation,
                    items_returned=items, latency_ms=latency_ms,
                    success=success, error_message=error, cost_usd=cost_usd,
                )
            else:
                log_dataforseo_labs_call(
                    attribution=attribution, seed_keyword=operation or "labs",
                    items_returned=items, latency_ms=latency_ms,
                    success=success, error_message=error, cost_usd=cost_usd,
                )
        except Exception as e:
            logger.warning(f"DataForSEO cost log failed: {e}")

    # ────────── 1. SERP API ──────────

    async def serp_google_organic(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        depth: int = 30, paa_depth: int = 1, device: Optional[str] = None,
        location_code: Optional[int] = None, attribution: Optional[CostAttribution] = None,
        resolve_poisoned: bool = False,
    ) -> DataForSEOResult:
        """Google organic SERP (live/advanced) — full block surface (PAA + AI Overview
        + featured snippet + related searches + organic + videos + news + KG +
        paid + shopping)."""
        try:
            task = serp_targeting.organic_task(
                keyword=keyword, country_location=country_to_location(country_code),
                language_code=language_code, depth=depth, paa_depth=paa_depth,
                device=device, location_code=location_code, resolve_poisoned=bool(resolve_poisoned),
            )
        except ValueError as e:
            return DataForSEOResult(ok=False, error=str(e), status_code=400)
        return await self._call("/serp/google/organic/live/advanced", [task],
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.organic:{keyword}")

    async def serp_google_organic_task_post(
        self, *, tasks: List[Dict[str, Any]], depth: int = 100, resolve_poisoned: bool = False,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Queue up to 100 Google SERPs on the Standard queue. `items` is one row per task
        (tag, id, created, status, cost_usd); `ok` when at least one task was created."""
        if not isinstance(tasks, list) or not tasks or len(tasks) > serp_targeting.QUEUE_BATCH_MAX:
            return DataForSEOResult(
                ok=False, status_code=400,
                error=f"tasks must be a list of 1-{serp_targeting.QUEUE_BATCH_MAX} items")
        try:
            body = [
                serp_targeting.queued_organic_task(
                    tag=t.get("tag"), keyword=t.get("keyword"),
                    country_location=country_to_location(t.get("country_code")),
                    language_code=t.get("language_code") or "en", depth=depth, paa_depth=0,
                    device=t.get("device"), location_code=t.get("location_code"),
                    resolve_poisoned=bool(resolve_poisoned),
                )
                for t in tasks
            ]
        except (ValueError, AttributeError) as e:
            return DataForSEOResult(ok=False, error=str(e), status_code=400)
        result = await self._call("/serp/google/organic/task_post", body,
                                  attribution=attribution, log_kind="serp",
                                  operation=f"serp.google.organic.task_post:{len(body)}")
        posted = serp_targeting.posted_tasks(result.raw)
        if not posted:
            return result
        created = any(p["created"] for p in posted)
        return DataForSEOResult(
            ok=created, items=posted, status_code=result.status_code,
            cost_usd=sum(p["cost_usd"] for p in posted),
            error=None if created else result.error, latency_ms=result.latency_ms)

    async def serp_google_organic_tasks_ready(
        self, *, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Queued SERPs that are finished and not collected yet. Free upstream."""
        result = await self._call("/serp/google/organic/tasks_ready", method="GET",
                                  attribution=attribution, log_kind="serp",
                                  operation="serp.google.organic.tasks_ready", already_billed=True)
        if not result.ok:
            return result
        ready = [{"id": r.get("id"), "tag": r.get("tag"), "date_posted": r.get("date_posted")}
                 for r in result.items if isinstance(r, dict) and r.get("id")]
        return DataForSEOResult(ok=True, items=ready, status_code=result.status_code,
                                cost_usd=result.cost_usd, latency_ms=result.latency_ms)

    async def serp_google_organic_task_get(
        self, *, task_id: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """One queued SERP's result. Free to fetch; `cost_usd` is what the task finally cost,
        which can be below what task_post charged. `raw.pending` when the queue has not answered."""
        try:
            path = serp_targeting.task_get_path(task_id)
        except ValueError as e:
            return DataForSEOResult(ok=False, error=str(e), status_code=400)
        result = await self._call(path, method="GET", attribution=attribution, log_kind="serp",
                                  operation=f"serp.google.organic.task_get:{task_id}",
                                  already_billed=True)
        if not result.ok:
            pending = serp_targeting.is_task_pending(result.error)
            return DataForSEOResult(ok=False, items=result.items, raw={"pending": pending},
                                    status_code=result.status_code, error=result.error,
                                    latency_ms=result.latency_ms)
        first = next((r for t in (result.raw.get("tasks") or []) for r in (t.get("result") or [])
                      if isinstance(r, dict)), {})
        return DataForSEOResult(ok=True, items=result.items, raw={"datetime": first.get("datetime")},
                                status_code=result.status_code, cost_usd=result.cost_usd,
                                latency_ms=result.latency_ms)

    async def serp_google_locations(
        self, *, country_code: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Every location Google SERPs can be fetched for inside one country. Free upstream."""
        try:
            path = serp_targeting.locations_path(country_code)
        except ValueError as e:
            return DataForSEOResult(ok=False, error=str(e), status_code=400)
        return await self._call(path, method="GET", attribution=attribution, log_kind="serp",
                                operation=f"serp.google.locations:{country_code.upper()}")

    async def serp_google_maps(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        location_coordinate: Optional[str] = None, depth: Optional[int] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """`location_coordinate` ("lat,lng,14z") searches from one point on the map instead of the country."""
        task: Dict[str, Any] = {"keyword": keyword, "language_code": language_code}
        if location_coordinate:
            if not re.fullmatch(r"-?\d{1,2}(\.\d{1,7})?,-?\d{1,3}(\.\d{1,7})?,\d{1,2}z", location_coordinate):
                return DataForSEOResult(ok=False, error="location_coordinate must look like 37.97,23.72,14z", status_code=400)
            task["location_coordinate"] = location_coordinate
        else:
            task["location_code"] = country_to_location(country_code)
        if depth:
            task["depth"] = max(1, min(int(depth), 100))
        body = [task]
        return await self._call("/serp/google/maps/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.maps:{keyword}")

    async def serp_google_local_finder(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/google/local_finder/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.local_finder:{keyword}")

    async def serp_google_news(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/google/news/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.news:{keyword}")

    async def serp_google_images(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/google/images/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.images:{keyword}")

    async def serp_google_autocomplete(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/google/autocomplete/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.autocomplete:{keyword}")

    async def serp_google_finance(
        self, *, keyword: str, language_code: str = "en", endpoint: str = "explore",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """endpoint: explore | markets | quote | ticker_search"""
        body = [{"keyword": keyword, "language_code": language_code}]
        return await self._call(f"/serp/google/finance/{endpoint}/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.finance.{endpoint}:{keyword}")

    async def serp_google_ai_summary(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/google/ai_mode/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.google.ai_mode:{keyword}")

    async def serp_bing_organic(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/bing/organic/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.bing.organic:{keyword}")

    async def serp_youtube_organic(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/youtube/organic/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.youtube.organic:{keyword}")

    async def serp_youtube_video_info(
        self, *, video_id: str, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"video_id": video_id, "language_code": language_code}]
        return await self._call("/serp/youtube/video_info/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.youtube.video_info:{video_id}")

    async def serp_youtube_video_subtitles(
        self, *, video_id: str, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"video_id": video_id, "language_code": language_code}]
        return await self._call("/serp/youtube/video_subtitles/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.youtube.video_subtitles:{video_id}")

    async def serp_youtube_video_comments(
        self, *, video_id: str, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"video_id": video_id, "language_code": language_code}]
        return await self._call("/serp/youtube/video_comments/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.youtube.video_comments:{video_id}")

    async def serp_yahoo_organic(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/serp/yahoo/organic/live/advanced", body,
                                attribution=attribution, log_kind="serp",
                                operation=f"serp.yahoo.organic:{keyword}")

    # ────────── 2. AI Optimization API ──────────

    async def ai_keyword_search_volume(
        self, *, keywords: List[str], language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """LLM-search-specific keyword volume (queries actually run against AI engines)."""
        body = [{"keywords": keywords[:1000], "language_code": language_code}]
        return await self._call("/ai_optimization/ai_keyword_data/keywords_search_volume/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="ai.keyword_search_volume")

    async def ai_llm_mentions_search(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None, limit: int = 100,
        order_by: Optional[List[str]] = None,
        keyword_scope: Optional[List[str]] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform, limit=limit, order_by=order_by,
            keyword_scope=keyword_scope,
        )]
        return await self._call(LLM_MENTIONS_PATHS["search"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.search:{keyword or domain}")

    async def ai_llm_mentions_top_pages(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        keyword_scope: Optional[List[str]] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None, limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform, limit=limit,
            keyword_scope=keyword_scope,
        )]
        return await self._call(LLM_MENTIONS_PATHS["top_pages"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.top_pages:{keyword or domain}")

    async def ai_llm_mentions_top_domains(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        keyword_scope: Optional[List[str]] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None, limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform, limit=limit,
            keyword_scope=keyword_scope,
        )]
        return await self._call(LLM_MENTIONS_PATHS["top_domains"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.top_domains:{keyword or domain}")

    async def ai_llm_mentions_aggregated_metrics(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Target Metrics — the renamed `aggregated_metrics`. One target's share of voice."""
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform,
        )]
        return await self._call(LLM_MENTIONS_PATHS["target_metrics"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.target_metrics:{keyword or domain}")

    async def ai_llm_mentions_multi_target_metrics(
        self, *, targets: List[Dict[str, str]], language_code: str = "en",
        country_code: Optional[str] = None, platform: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Us against named competitors in one call. `targets` are `{domain|keyword: value}`."""
        body = [_llm_mentions_body(
            targets=targets, language_code=language_code,
            country_code=country_code, platform=platform,
        )]
        return await self._call(LLM_MENTIONS_PATHS["multi_target_metrics"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.multi_target_metrics:{len(targets)}")

    async def ai_llm_mentions_historical(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform,
        )]
        return await self._call(LLM_MENTIONS_PATHS["historical"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.historical:{keyword or domain}")

    async def ai_llm_mentions_timeseries_delta(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform,
        )]
        return await self._call(LLM_MENTIONS_PATHS["timeseries_delta"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.timeseries_delta:{keyword or domain}")

    async def ai_llm_mentions_timeseries_new_lost(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform,
        )]
        return await self._call(LLM_MENTIONS_PATHS["timeseries_new_lost"], body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.timeseries_new_lost:{keyword or domain}")

    async def ai_llm_response(
        self, *, model_family: str, prompt: str, model: Optional[str] = None,
        web_search: bool = True, country_code: Optional[str] = None,
        system_message: Optional[str] = None, max_output_tokens: int = 1500,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """model_family: chat_gpt | claude | gemini | perplexity

        The field is `user_prompt`. Sending `prompt` returns 40501 Invalid Field on
        every call, which is what this method did from the day it shipped until
        2026-09-20 - verified against the sandbox, which validates the request shape
        without a balance. `web_search` is what makes `annotations` non-null, so
        without it there are no citations to read at all.
        """
        payload: Dict[str, Any] = {
            "user_prompt": prompt[:PROMPT_MAX_CHARS],
            "max_output_tokens": max_output_tokens,
            "web_search": web_search,
        }
        family = model_family.lower()
        model = model or await self._resolve_llm_model(family)
        if model:
            payload["model_name"] = model
        if system_message:
            payload["system_message"] = system_message
        # Stated, never defaulted: with no country DataForSEO bills a US lookup and
        # returns a US answer. Claude and Gemini REJECT the field (40501, verified live
        # 2026-10-10), so for them the market has to be named in the question itself.
        if web_search and country_code and family in _LLM_COUNTRY_FAMILIES:
            payload["web_search_country_iso_code"] = country_code.upper()
        body = [payload]
        path_map = {
            "chat_gpt": "/ai_optimization/chat_gpt/llm_responses/live",
            "claude": "/ai_optimization/claude/llm_responses/live",
            "gemini": "/ai_optimization/gemini/llm_responses/live",
            "perplexity": "/ai_optimization/perplexity/llm_responses/live",
        }
        path = path_map.get(model_family.lower())
        if not path:
            return DataForSEOResult(ok=False, error=f"unknown model_family: {model_family}")
        return await self._call(path, body, attribution=attribution, log_kind="labs",
                                operation=f"ai.{model_family}.llm_response")

    async def ai_llm_mentions_top_brands(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        keyword_scope: Optional[List[str]] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None, limit: int = 100, lite: bool = False,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Which BRANDS the engines name for this subject - the competitive set as a
        corpus of millions of answers saw it, rather than as one probe run saw it."""
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform, limit=limit,
            keyword_scope=keyword_scope,
        )]
        return await self._call(llm_mentions_path("top_brands", lite=lite), body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.top_brands:{keyword or domain}")

    async def ai_llm_mentions_top_brand_categories(
        self, *, keyword: Optional[str] = None, domain: Optional[str] = None,
        language_code: str = "en", country_code: Optional[str] = None,
        platform: Optional[str] = None, limit: int = 100, lite: bool = False,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [_llm_mentions_body(
            keyword=keyword, domain=domain, language_code=language_code,
            country_code=country_code, platform=platform, limit=limit,
        )]
        return await self._call(llm_mentions_path("top_brand_categories", lite=lite), body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.llm_mentions.top_brand_categories:{keyword or domain}")

    async def ai_llm_mentions_locations_and_languages(
        self, *, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Where the mentions corpus actually holds data. Coverage differs by platform
        - ChatGPT is United States only - so a Greek question is answered for the
        wrong country unless this is read first."""
        return await self._call(LLM_MENTIONS_PATHS["locations_and_languages"], method="GET",
                                attribution=attribution, log_kind="labs",
                                operation="ai.llm_mentions.locations_and_languages")

    async def ai_llm_scraper(
        self, *, model_family: str, keyword: str, language_code: str = "en",
        country_code: Optional[str] = None, html: bool = False,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """The CONSUMER surface, scraped, rather than the vendor API. An API answer has
        no personalisation, no memory and a different retrieval stack, so it is a proxy
        for what a buyer is shown. chat_gpt and gemini only."""
        path_map = {
            "chat_gpt": "/ai_optimization/chat_gpt/llm_scraper/live",
            "gemini": "/ai_optimization/gemini/llm_scraper/live",
        }
        base = path_map.get(model_family.lower())
        if not base:
            return DataForSEOResult(
                ok=False,
                error=f"llm_scraper has no {model_family} endpoint (chat_gpt, gemini only)")
        variant = "html" if html else "advanced"
        body = [{
            "keyword": keyword[:PROMPT_MAX_CHARS],
            "language_code": language_code,
            "location_code": country_to_location(country_code),
        }]
        return await self._call(f"{base}/{variant}", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"ai.{model_family}.llm_scraper")

    async def ai_keyword_locations_and_languages(
        self, *, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        return await self._call("/ai_optimization/ai_keyword_data/locations_and_languages",
                                method="GET", attribution=attribution, log_kind="labs",
                                operation="ai.keyword_data.locations_and_languages")

    async def _resolve_llm_model(self, family: str) -> Optional[str]:
        """Name a live web-search model for `family`; the list is read once per process."""
        if family not in _LLM_MODEL_CACHE:
            listed = await self.ai_llm_models(model_family=family)
            if not listed.ok:
                return pick_llm_model(family, None)
            _LLM_MODEL_CACHE[family] = pick_llm_model(family, listed.items)
        return _LLM_MODEL_CACHE[family]

    async def ai_llm_models(
        self, *, model_family: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        path_map = {
            "chat_gpt": "/ai_optimization/chat_gpt/llm_responses/models",
            "claude": "/ai_optimization/claude/llm_responses/models",
            "gemini": "/ai_optimization/gemini/llm_responses/models",
            "perplexity": "/ai_optimization/perplexity/llm_responses/models",
        }
        path = path_map.get(model_family.lower())
        if not path:
            return DataForSEOResult(ok=False, error=f"unknown model_family: {model_family}")
        return await self._call(path, method="GET", attribution=attribution, log_kind="labs",
                                operation=f"ai.{model_family}.models")

    # ────────── 3. Keywords Data API ──────────

    async def kw_google_ads_search_volume(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:1000],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/keywords_data/google_ads/search_volume/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.google_ads.search_volume")

    async def kw_google_ads_keywords_for_site(
        self, *, target: str, country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target, "location_code": country_to_location(country_code), "language_code": language_code}]
        return await self._call("/keywords_data/google_ads/keywords_for_site/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"kw.google_ads.keywords_for_site:{target}")

    async def kw_google_ads_keywords_for_keywords(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:200],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/keywords_data/google_ads/keywords_for_keywords/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.google_ads.keywords_for_keywords")

    async def kw_google_ads_traffic_by_keywords(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        bid: float = 1.0, match: str = "exact", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:1000],
            "location_code": country_to_location(country_code),
            "bid": bid, "match": match,
        }]
        return await self._call("/keywords_data/google_ads/ad_traffic_by_keywords/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.google_ads.ad_traffic")

    async def kw_bing_ads_search_volume(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:1000],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/keywords_data/bing/search_volume/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.bing.search_volume")

    async def kw_google_trends_explore(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        time_range: str = "past_12_months", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:5],
            "location_code": country_to_location(country_code),
            "time_range": time_range,
        }]
        return await self._call("/keywords_data/google_trends/explore/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.google_trends.explore")

    async def kw_dataforseo_trends_explore(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        time_range: str = "past_12_months", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:5],
            "location_code": country_to_location(country_code),
            "time_range": time_range,
        }]
        return await self._call("/keywords_data/dataforseo_trends/explore/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.dataforseo_trends.explore")

    async def kw_clickstream_search_volume(
        self, *, keywords: List[str], country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:1000],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/keywords_data/clickstream_data/dataforseo_search_volume/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="kw.clickstream.search_volume")

    # ────────── 4. DataForSEO Labs API ──────────

    async def labs_related_keywords(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, depth: int = 2, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
            "depth": depth,
        }]
        return await self._call("/dataforseo_labs/google/related_keywords/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.related_keywords:{keyword}")

    async def labs_keyword_suggestions(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/keyword_suggestions/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.keyword_suggestions:{keyword}")

    async def labs_keyword_ideas(
        self, *, keywords: List[str], country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:200],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/keyword_ideas/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.keyword_ideas")

    async def labs_bulk_keyword_difficulty(
        self, *, keywords: List[str], country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:1000],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/dataforseo_labs/google/bulk_keyword_difficulty/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.bulk_keyword_difficulty")

    async def labs_search_intent(
        self, *, keywords: List[str], language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keywords": keywords[:1000], "language_code": language_code}]
        return await self._call("/dataforseo_labs/google/search_intent/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.search_intent")

    async def labs_keyword_overview(
        self, *, keywords: List[str], country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:700],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/dataforseo_labs/google/keyword_overview/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.keyword_overview")

    async def labs_historical_keyword_data(
        self, *, keywords: List[str], country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:700],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/dataforseo_labs/google/historical_keyword_data/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.historical_keyword_data")

    async def labs_serp_competitors(
        self, *, keywords: List[str], country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 30, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keywords": keywords[:200],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": limit,
        }]
        return await self._call("/dataforseo_labs/google/serp_competitors/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.serp_competitors")

    async def labs_ranked_keywords(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/ranked_keywords/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.ranked_keywords:{target}")

    async def labs_competitors_domain(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 30, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": limit,
        }]
        return await self._call("/dataforseo_labs/google/competitors_domain/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.competitors_domain:{target}")

    async def labs_domain_intersection(
        self, *, targets: List[str], country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, intersections: bool = True,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        if len(targets) < 2:
            return DataForSEOResult(ok=False, error="domain_intersection requires at least 2 targets")
        body = [{
            "target1": targets[0], "target2": targets[1],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
            "intersections": intersections,
        }]
        return await self._call("/dataforseo_labs/google/domain_intersection/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.domain_intersection:{targets[0]}/{targets[1]}")

    async def labs_subdomains(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/subdomains/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.subdomains:{target}")

    async def labs_relevant_pages(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/relevant_pages/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.relevant_pages:{target}")

    async def labs_domain_rank_overview(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/dataforseo_labs/google/domain_rank_overview/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.domain_rank_overview:{target}")

    async def labs_historical_serps(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        date_from: Optional[str] = None, date_to: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "date_from": date_from, "date_to": date_to,
        }]
        return await self._call("/dataforseo_labs/google/historical_serps/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.historical_serps:{keyword}")

    async def labs_historical_rank_overview(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/dataforseo_labs/google/historical_rank_overview/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.historical_rank_overview:{target}")

    async def labs_page_intersection(
        self, *, pages: List[str], country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        if len(pages) < 2:
            return DataForSEOResult(ok=False, error="page_intersection requires at least 2 page URLs")
        body = [{
            "pages": pages[:20],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/page_intersection/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.page_intersection")

    async def labs_bulk_traffic_estimation(
        self, *, targets: List[str], country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "targets": targets[:1000],
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/dataforseo_labs/google/bulk_traffic_estimation/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="labs.bulk_traffic_estimation")

    async def labs_categories_for_domain(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        result = await self._call("/dataforseo_labs/google/categories_for_domain/live", body,
                                  attribution=attribution, log_kind="labs",
                                  operation=f"labs.categories_for_domain:{target}")
        if result.ok and result.items:
            names = await self._labs_category_names(attribution)
            for item in result.items:
                labels = [names[c] for c in (item.get("categories") or []) if c in names]
                item["category_name"] = " / ".join(labels) or None
        return result

    async def _labs_category_names(self, attribution: Optional[CostAttribution]) -> Dict[int, str]:
        """Code to name. The domain endpoint answers with bare codes; the list is free and fixed."""
        if not self._category_names:
            listed = await self._call("/dataforseo_labs/categories", method="GET", attribution=attribution,
                                      log_kind="labs", operation="labs.categories")
            self._category_names = {
                c["category_code"]: c["category_name"] for c in listed.items
                if c.get("category_code") is not None and c.get("category_name")}
        return self._category_names

    async def labs_keywords_for_site(
        self, *, target: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/google/keywords_for_site/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.keywords_for_site:{target}")

    # Amazon Labs
    async def labs_amazon_related_keywords(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/amazon/related_keywords/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.amazon.related_keywords:{keyword}")

    async def labs_amazon_ranked_keywords(
        self, *, asin: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "asin": asin,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "limit": min(limit, 1000),
        }]
        return await self._call("/dataforseo_labs/amazon/ranked_keywords/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"labs.amazon.ranked_keywords:{asin}")

    async def labs_app_keywords(
        self, *, store: str, app_id: str, country_code: Optional[str] = None, language_code: str = "en",
        limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """store: google_play | app_store. DataForSEO publishes app keywords for the US only."""
        engine = {"google_play": "google", "app_store": "apple"}.get(store)
        if not engine:
            return DataForSEOResult(ok=False, error=f"unknown app store {store!r} (google_play, app_store)", status_code=400)
        path = f"/dataforseo_labs/{engine}/keywords_for_app/live"
        body = [{
            "app_id": app_id,
            "location_code": country_to_location("US"),
            "language_code": "en",
            "limit": min(limit, 1000),
        }]
        return await self._call(path, body, attribution=attribution, log_kind="labs",
                                operation=f"labs.{store}.keywords_for_app:{app_id}")

    # ────────── 5. Backlinks API ──────────

    async def backlinks_summary(
        self, *, target: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target}]
        return await self._call("/backlinks/summary/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.summary:{target}")

    async def backlinks_history(
        self, *, target: str, date_from: Optional[str] = None, date_to: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target, "date_from": date_from, "date_to": date_to}]
        return await self._call("/backlinks/history/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.history:{target}")

    async def backlinks_backlinks(
        self, *, target: str, mode: str = "as_is", limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """mode: as_is | one_per_domain | one_per_anchor"""
        body = [{"target": target, "mode": mode, "limit": min(limit, 1000)}]
        return await self._call("/backlinks/backlinks/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.backlinks:{target}")

    async def backlinks_anchors(
        self, *, target: str, limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target, "limit": min(limit, 1000)}]
        return await self._call("/backlinks/anchors/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.anchors:{target}")

    async def backlinks_referring_domains(
        self, *, target: str, limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target, "limit": min(limit, 1000)}]
        return await self._call("/backlinks/referring_domains/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.referring_domains:{target}")

    async def backlinks_competitors(
        self, *, target: str, limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target, "limit": min(limit, 1000)}]
        return await self._call("/backlinks/competitors/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.competitors:{target}")

    async def backlinks_domain_intersection(
        self, *, targets: List[str], limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        if len(targets) < 2:
            return DataForSEOResult(ok=False, error="backlinks domain_intersection requires 2 targets")
        body = [{"target1": targets[0], "target2": targets[1], "limit": min(limit, 1000)}]
        return await self._call("/backlinks/domain_intersection/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.domain_intersection:{targets[0]}/{targets[1]}")

    async def backlinks_bulk_spam_score(
        self, *, targets: List[str], attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"targets": targets[:1000]}]
        return await self._call("/backlinks/bulk_spam_score/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="backlinks.bulk_spam_score")

    async def backlinks_bulk_ranks(
        self, *, targets: List[str], attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"targets": targets[:1000]}]
        return await self._call("/backlinks/bulk_ranks/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="backlinks.bulk_ranks")

    async def backlinks_bulk_referring_domains(
        self, *, targets: List[str], attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"targets": targets[:1000]}]
        return await self._call("/backlinks/bulk_referring_domains/live", body,
                                attribution=attribution, log_kind="labs",
                                operation="backlinks.bulk_referring_domains")

    async def backlinks_timeseries_summary(
        self, *, target: str, date_from: Optional[str] = None, date_to: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target, "date_from": date_from, "date_to": date_to}]
        return await self._call("/backlinks/timeseries_summary/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"backlinks.timeseries_summary:{target}")

    # ────────── 6. OnPage API ──────────

    async def onpage_task_post(
        self, *, target: str, max_crawl_pages: int = 100, load_resources: bool = True,
        enable_javascript: bool = True, custom_js: Optional[str] = None,
        pingback_url: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "target": target,
            "max_crawl_pages": max_crawl_pages,
            "load_resources": load_resources,
            "enable_javascript": enable_javascript,
            "custom_js": custom_js,
            "pingback_url": pingback_url,
        }]
        return await self._call("/on_page/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.task_post:{target}")

    async def onpage_summary(
        self, *, task_id: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        return await self._call(f"/on_page/summary/{task_id}", method="GET",
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.summary:{task_id}")

    async def onpage_pages(
        self, *, task_id: str, limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"id": task_id, "limit": min(limit, 1000)}]
        return await self._call("/on_page/pages", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.pages:{task_id}")

    async def _onpage_pages_where(
        self, *, task_id: str, filters: List[Any], limit: int, operation: str,
        attribution: Optional[CostAttribution],
    ) -> DataForSEOResult:
        """The crawled pages carrying one problem. The per-problem endpoints refuse a call that
        names no page or tag type, so a whole-site list has to come from the page list."""
        body = [{"id": task_id, "limit": min(limit, 1000), "filters": filters}]
        return await self._call("/on_page/pages", body, attribution=attribution, log_kind="labs",
                                operation=f"{operation}:{task_id}")

    async def onpage_duplicate_tags(
        self, *, task_id: str, limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        return await self._onpage_pages_where(
            task_id=task_id, limit=limit, attribution=attribution, operation="onpage.duplicate_tags",
            filters=[["duplicate_title", "=", True], "or", ["duplicate_description", "=", True]])

    async def onpage_duplicate_content(
        self, *, task_id: str, limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        return await self._onpage_pages_where(
            task_id=task_id, limit=limit, attribution=attribution, operation="onpage.duplicate_content",
            filters=["duplicate_content", "=", True])

    async def onpage_redirect_chains(
        self, *, task_id: str, limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"id": task_id, "limit": min(limit, 1000)}]
        return await self._call("/on_page/redirect_chains", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.redirect_chains:{task_id}")

    async def onpage_non_indexable(
        self, *, task_id: str, limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"id": task_id, "limit": min(limit, 1000)}]
        return await self._call("/on_page/non_indexable", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.non_indexable:{task_id}")

    async def onpage_links(
        self, *, task_id: str, limit: int = 100, broken_only: bool = False,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body: List[Dict[str, Any]] = [{"id": task_id, "limit": min(limit, 1000)}]
        if broken_only:
            body[0]["filters"] = ["is_broken", "=", True]
        return await self._call("/on_page/links", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.links:{task_id}")

    async def onpage_keyword_density(
        self, *, task_id: str, keyword_length: int = 1,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"id": task_id, "keyword_length": keyword_length}]
        return await self._call("/on_page/keyword_density", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.keyword_density:{task_id}")

    async def onpage_microdata(
        self, *, task_id: str, limit: int = 100, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Pages whose structured data has errors."""
        return await self._onpage_pages_where(
            task_id=task_id, limit=limit, attribution=attribution, operation="onpage.microdata",
            filters=["checks.has_micromarkup_errors", "=", True])

    async def onpage_lighthouse(
        self, *, url: str, for_mobile: bool = False, categories: Optional[List[str]] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        # `best_practices` with an UNDERSCORE. DataForSEO rejects the hyphenated form
        # outright — `40501: Invalid Field: 'categories:best-practices'` — and because the
        # whole task fails, every OTHER category is lost with it. That is why perf_score,
        # a11y_score and bp_score were NULL on every stored audit while seo_score fell back
        # to the on-page score: one character silently disabled Lighthouse entirely.
        body = [{
            "url": url, "for_mobile": for_mobile,
            "categories": categories or ["performance", "accessibility", "best_practices", "seo"],
        }]
        return await self._call("/on_page/lighthouse/live/json", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.lighthouse:{url}")

    async def onpage_instant_pages(
        self, *, url: str, enable_javascript: bool = True, load_resources: bool = True,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"url": url, "enable_javascript": enable_javascript, "load_resources": load_resources}]
        return await self._call("/on_page/instant_pages", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.instant_pages:{url}")

    async def onpage_content_parsing(
        self, *, url: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"url": url}]
        return await self._call("/on_page/content_parsing/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"onpage.content_parsing:{url}")

    # ────────── 7. Content Analysis API ──────────

    async def content_search(
        self, *, keyword: str, limit: int = 50,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "limit": min(limit, 1000)}]
        return await self._call("/content_analysis/search/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"content.search:{keyword}")

    async def content_summary(
        self, *, keyword: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword}]
        return await self._call("/content_analysis/summary/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"content.summary:{keyword}")

    async def content_sentiment_analysis(
        self, *, keyword: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword}]
        return await self._call("/content_analysis/sentiment_analysis/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"content.sentiment:{keyword}")

    async def content_phrase_trends(
        self, *, keyword: str, date_from: Optional[str] = None, date_to: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "date_from": date_from, "date_to": date_to}]
        return await self._call("/content_analysis/phrase_trends/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"content.phrase_trends:{keyword}")

    async def content_rating_distribution(
        self, *, keyword: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword}]
        return await self._call("/content_analysis/rating_distribution/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"content.rating_distribution:{keyword}")

    # ────────── 8. Domain Analytics ──────────

    async def domain_technologies(
        self, *, target: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"target": target}]
        # `.../technologies/domain_technologies/live`, NOT `.../technologies/technologies/live`.
        # The doubled segment was a 404 at DataForSEO — envelope 40400 "Not Found", tasks_count 0 —
        # so `seo_domain_technologies` had never once returned data. It cost nothing, which is why
        # it never showed up in the spend either: a tool that is free AND empty looks exactly like
        # a tool nobody uses. Verified against the live API and the docs: this path answers 20000
        # and its result item carries the `technologies` object the caller reads.
        return await self._call("/domain_analytics/technologies/domain_technologies/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"domain.technologies:{target}")

    async def domain_whois(
        self, *, target: str, attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        # `target` is not a field here: the call ignores it and answers with some other domain's record.
        body = [{"limit": 1, "filters": ["domain", "=", target]}]
        return await self._call("/domain_analytics/whois/overview/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"domain.whois:{target}")

    async def domain_domains_by_technology(
        self, *, technology: str, limit: int = 100,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"technology": technology, "limit": min(limit, 1000)}]
        return await self._call("/domain_analytics/technologies/domains_by_technology/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"domain.domains_by_technology:{technology}")

    # ────────── 9. Merchant API ──────────

    async def merchant_google_shopping_products(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Note: returns task_post immediately. Caller polls task_get separately,
        or uses the existing dataforseo_merchant_service.py for full polling."""
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call("/merchant/google/products/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"merchant.google.products:{keyword}")

    async def merchant_amazon_products(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call("/merchant/amazon/products/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"merchant.amazon.products:{keyword}")

    async def merchant_amazon_asin(
        self, *, asin: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "asin": asin,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call("/merchant/amazon/asin/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"merchant.amazon.asin:{asin}")

    # ────────── 10. App Data ──────────

    async def app_data_search(
        self, *, store: str, keyword: str, country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """store: google_play | apple"""
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call(f"/app_data/{store}/app_searches/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"app_data.{store}.search:{keyword}")

    async def app_data_app_info(
        self, *, store: str, app_id: str, country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "app_id": app_id,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call(f"/app_data/{store}/app_info/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"app_data.{store}.app_info:{app_id}")

    async def app_data_app_reviews(
        self, *, store: str, app_id: str, country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "app_id": app_id,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call(f"/app_data/{store}/app_reviews/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"app_data.{store}.app_reviews:{app_id}")

    # ────────── 11. Business Data ──────────

    async def business_google_my_business_info(
        self, *, keyword: str, country_code: Optional[str] = None, language_code: str = "en",
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
        }]
        return await self._call("/business_data/google/my_business_info/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"business.gmb.info:{keyword}")

    async def business_google_reviews(
        self, *, place_id: str, country_code: Optional[str] = None,
        language_code: str = "en", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "place_id": place_id,
            "location_code": country_to_location(country_code),
            "language_code": language_code,
            "priority": 2,
        }]
        return await self._call("/business_data/google/reviews/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"business.gmb.reviews:{place_id}")

    async def business_trustpilot_search(
        self, *, keyword: str, country_code: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Trustpilot company pages for a keyword, via a live `site:` SERP (the task_post
        endpoint answered nothing synchronously, so every search read as zero)."""
        res = await self._site_search(keyword=keyword, site="trustpilot.com/review", country_code=country_code,
                                      attribution=attribution, operation=f"business.trustpilot.search:{keyword}")
        for it in res.items:
            m = re.search(r"trustpilot\.com\s*(?:/|›)\s*review\s*(?:/|›)\s*([^\s/?#›]+)", it.pop("_where", ""))
            it["domain"] = m.group(1) if m else None
            it["rating"] = it.pop("_rating", None)
            it["reviews_count"] = it.pop("_votes", None)
        return res

    async def business_trustpilot_reviews(
        self, *, domain: str, country_code: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "domain": domain,
            "location_code": country_to_location(country_code),
            "priority": 2,
        }]
        return await self._call("/business_data/trustpilot/reviews/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"business.trustpilot.reviews:{domain}")

    async def business_tripadvisor_search(
        self, *, keyword: str, country_code: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{
            "keyword": keyword,
            "location_code": country_to_location(country_code),
            "priority": 2,
        }]
        return await self._call("/business_data/tripadvisor/search/task_post", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"business.tripadvisor.search:{keyword}")

    async def business_pinterest(
        self, *, keyword: str, country_code: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Pins and boards for a keyword, via a live `site:pinterest.com` SERP. The
        social_media/pinterest endpoint is keyed by URL, not keyword, and returned nothing."""
        res = await self._site_search(keyword=keyword, site="pinterest.com", country_code=country_code,
                                      attribution=attribution, operation=f"business.pinterest:{keyword}")
        for it in res.items:
            it.pop("_rating", None), it.pop("_votes", None), it.pop("_where", None)
            it["author"] = None
        return res

    async def business_reddit(
        self, *, keyword: str, country_code: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Reddit threads for a keyword, via a live `site:reddit.com` SERP. The
        social_media/reddit endpoint is keyed by URL, not keyword, and returned nothing."""
        res = await self._site_search(keyword=keyword, site="reddit.com", country_code=country_code,
                                      attribution=attribution, operation=f"business.reddit:{keyword}")
        for it in res.items:
            it.pop("_rating", None), it.pop("_votes", None)
            m = re.search(r"(?:reddit\.com/|\W)r/([A-Za-z0-9_]+)", it.pop("_where", ""))
            it["subreddit"] = f"r/{m.group(1)}" if m else None
        return res

    async def _site_search(
        self, *, keyword: str, site: str, country_code: Optional[str],
        attribution: Optional[CostAttribution], operation: str,
    ) -> DataForSEOResult:
        """Google organic results restricted to one site, as {title, url, description}."""
        try:
            task = serp_targeting.organic_task(
                keyword=f"site:{site} {keyword}", country_location=country_to_location(country_code),
                language_code="en", depth=20, paa_depth=0, device=None, location_code=None,
            )
        except ValueError as e:
            return DataForSEOResult(ok=False, error=str(e), status_code=400)
        res = await self._call("/serp/google/organic/live/advanced", [task],
                               attribution=attribution, log_kind="serp", operation=operation)
        if not res.ok:
            return res
        host = site.split("/")[0].lower()
        brand = host.split(".")[0]
        out: List[Dict[str, Any]] = []
        organic = 0
        for it in res.items:
            link = it.get("url") or it.get("goto_url")
            if it.get("type") != "organic" or not link:
                continue
            organic += 1
            where = " ".join(str(it.get(k) or "") for k in ("url", "domain", "website_name", "breadcrumb"))
            if host not in where.lower() and brand not in str(it.get("website_name") or "").lower():
                continue
            rating = it.get("rating") if isinstance(it.get("rating"), dict) else {}
            out.append({
                "title": it.get("title"), "url": link, "description": it.get("description"),
                "_where": where, "_rating": rating.get("rating_value"), "_votes": rating.get("votes_count"),
            })
        if organic and not out:
            return DataForSEOResult(ok=False, status_code=502, error=(
                f"Google ignored the site:{site} restriction ({organic} results, none on {host}); "
                "the answer is unknown, not zero"))
        res.items = out
        return res

    async def business_listings_search(
        self, *, keyword: str, country_code: Optional[str] = None,
        attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        body = [{"keyword": keyword, "location_code": country_to_location(country_code)}]
        return await self._call("/business_data/business_listings/search/live", body,
                                attribution=attribution, log_kind="labs",
                                operation=f"business.listings.search:{keyword}")

    # ────────── Generic escape hatch ──────────

    async def call_arbitrary(
        self, *, path: str, body: Optional[List[Dict[str, Any]]] = None,
        method: str = "POST", attribution: Optional[CostAttribution] = None,
    ) -> DataForSEOResult:
        """Last-resort: hit any DataForSEO endpoint by raw path. Used by the
        `seo_dataforseo_call` agent escape-hatch tool when no specific method
        fits. Caller is responsible for path correctness."""
        if not path.startswith("/"):
            path = "/" + path
        # Strip /v3 prefix if accidentally included
        if path.startswith("/v3/"):
            path = path[3:]
        return await self._call(path, body, method=method,
                                attribution=attribution, log_kind="labs",
                                operation=f"arbitrary:{path}")


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton accessor (mirror of the pattern used elsewhere in
# this codebase: each integration service has a get_<name>_service() factory).
# ─────────────────────────────────────────────────────────────────────────────

_client: Optional[DataForSEOUnifiedClient] = None


def get_dataforseo_client() -> DataForSEOUnifiedClient:
    global _client
    if _client is None:
        _client = DataForSEOUnifiedClient()
    return _client
