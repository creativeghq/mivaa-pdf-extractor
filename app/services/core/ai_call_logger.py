"""
AI Call Logger Service

Tracks all AI model calls with costs, latency, confidence scores, and fallback decisions.
Provides comprehensive monitoring and analytics for AI usage across the platform.

Author: Material Kai Vision Platform
Created: 2025-10-27
"""

import asyncio
import logging
import threading
import uuid
from collections import OrderedDict, deque
from typing import Dict, Any, Optional, Tuple
from datetime import datetime
import json

from app.services.core.supabase_client import get_supabase_client, repeatable_insert
from app.config.ai_pricing import ai_pricing
from app.utils.retry_helper import async_retry_with_backoff
from app.utils.json_encoder import json_dumps

logger = logging.getLogger(__name__)

# In-process idempotency guard. The @async_retry_with_backoff decorator on
# log_ai_call re-runs the WHOLE method when the insert .execute() times out
# client-side — but the row may have committed server-side, double-counting
# the cost in both ai_call_logs and ai_usage_logs. Keys are recorded only
# after a confirmed-successful insert, so a genuine failure still retries.
_recent_log_keys: "OrderedDict[str, None]" = OrderedDict()
_RECENT_LOG_KEYS_MAX = 512

# Dead-letter buffer for ai_usage_logs mirror rows that failed both insert
# attempts. Flushed opportunistically on the next successful log call so a
# transient DB blip no longer permanently loses billing rows. Bounded — a
# sustained outage drops the oldest rows rather than growing unbounded.
_dead_letter_usage_rows: deque = deque(maxlen=200)
_dead_letter_lock = threading.Lock()

#: Actions that mean the call did not produce a usable result. A row carrying one of
#: these is a failure even when the caller passed no error text.
_FAILED_ACTIONS = frozenset({"fallback_failed", "call_failed", "failed", "invalid_output"})


_JOB_PAYERS: Dict[str, Optional[str]] = {}


class AICallLogger:
    """AI Call Logger Service"""
    
    def __init__(self):
        """Initialize AI Call Logger"""
        self.supabase = get_supabase_client()
        self.logger = logging.getLogger(__name__)
        # Import credits service here to avoid circular imports
        from app.services.integrations.credits_integration_service import get_credits_service
        self.credits_service = get_credits_service()

    async def _job_payer(self, job_id: Optional[str]) -> Optional[str]:
        """The user who started `job_id` (`background_jobs.user_id`), for calls that name no payer.

        Ingestion stages log with the job id only; without this every one of their calls was
        recorded and never debited. Cached per job; a failed lookup is not cached.
        """
        if not job_id:
            return None
        if job_id in _JOB_PAYERS:
            return _JOB_PAYERS[job_id]
        try:
            rows = await asyncio.to_thread(
                lambda: self.supabase.client.table("background_jobs").select("user_id")
                .eq("id", str(job_id)).limit(1).execute()
            )
        except Exception as e:  # noqa: BLE001 — billing lookup must not break the AI path
            self.logger.warning("[ai_call_logger] payer lookup failed for job %s: %s", job_id, e)
            return None
        payer = ((rows.data or [{}])[0] or {}).get("user_id")
        _JOB_PAYERS[job_id] = str(payer) if payer else None
        while len(_JOB_PAYERS) > 2048:
            _JOB_PAYERS.pop(next(iter(_JOB_PAYERS)))
        return _JOB_PAYERS[job_id]

    async def _debit(self, debit_fn: Any = None, **kwargs) -> Tuple[Optional[str], Optional[str]]:
        """Debit AI credits and DON'T silently swallow a failure.

        Returns `(unbilled_reason, usage_log_id)`. The reason is None when the debit
        succeeded. `usage_log_id` is the ai_usage_logs row `debit_and_log_ai_usage`
        wrote in the same transaction; `log_ai_call` completes that row instead of
        inserting a second one for the same invocation.
        """
        try:
            result = await (debit_fn or self.credits_service.debit_credits_for_ai_operation)(**kwargs)
        except Exception as e:  # noqa: BLE001 — never let billing logging break the AI path
            self.logger.error(
                "[ai_call_logger] credit debit raised (UNBILLED) user=%s op=%s model=%s: %s",
                kwargs.get('user_id'), kwargs.get('operation_type'), kwargs.get('model_name'), e,
            )
            return 'debit_raised', None
        usage_log_id = result.get('usage_log_id') if isinstance(result, dict) else None
        if isinstance(result, dict) and result.get('success') is False:
            # Carry the RPC's own reason through instead of flattening everything to
            # 'debit_failed' (mivaa#17 M4-1). The reasons are not equivalent:
            # `below_quantum` means the charge was smaller than the 0.01 a wallet can hold —
            # true of 7,701 of the 8,567 usage rows ever written — while `debit_failed`
            # means money was owed and refused.
            reason = result.get('unbilled_reason') or 'debit_failed'
            log = self.logger.warning if reason == 'below_quantum' else self.logger.error
            log(
                "[ai_call_logger] credit debit UNBILLED (%s) user=%s op=%s model=%s: %s",
                reason, kwargs.get('user_id'), kwargs.get('operation_type'),
                kwargs.get('model_name'), result.get('error') or result,
            )
            return reason, usage_log_id
        return None, usage_log_id

    def _record_missing_principal(self, task: str, model: str, cost: float) -> str:
        """An AI call ran with nobody to bill. Record it on the row."""
        self.logger.warning(
            "[ai_call_logger] UNBILLED (no principal) task=%s model=%s cost=$%.6f - "
            "the call ran with no user_id, so no debit was even attempted",
            task, model, cost,
        )
        return 'no_principal'

    @async_retry_with_backoff(max_retries=3, initial_delay=1.0, backoff_multiplier=2.0, max_delay=10.0)
    async def log_ai_call(
        self,
        task: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        latency_ms: int,
        *,
        confidence_score: Optional[float] = None,
        confidence_breakdown: Optional[Dict[str, float]] = None,
        action: str,
        job_id: Optional[str] = None,
        fallback_reason: Optional[str] = None,
        request_data: Optional[Dict[str, Any]] = None,
        response_data: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        module_slug: Optional[str] = None,
        product_id: Optional[str] = None,
        image_id: Optional[str] = None,
        unbilled_reason: Optional[str] = None,
        cost_breakdown: Optional[Dict[str, Any]] = None,
        image_pixels: Optional[int] = None,
        usage_log_id: Optional[str] = None,
        invocation_id: Optional[str] = None,
        cache_usage: Optional[Dict[str, int]] = None,
    ) -> bool:
        """
        Log an AI call to the database.
        
        Args:
            task: Type of task (document_classification, product_extraction, etc.)
            model: AI model used (claude-opus-5-5, claude-haiku-5-5, voyage-4, etc.)
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            cost: Cost in USD
            latency_ms: Latency in milliseconds
            confidence_score: Measured confidence (0.0-1.0), or None when nothing
                measured one. Never a constant: a fixed value ranks nothing.
            confidence_breakdown: Dict with model_confidence, completeness, consistency, validation
            action: 'use_ai_result' or 'fallback_to_rules'
            job_id: Optional job ID for tracking
            fallback_reason: Reason for fallback (if action is fallback_to_rules)
            request_data: Optional request data for debugging
            response_data: Optional response data for debugging
            error_message: Optional error message if call failed
            cost_breakdown: Caller-priced cost (input/output/raw/markup/billed USD), for
                calls the token table cannot price, e.g. multimodal pixels.
            image_pixels: Pixels the provider billed, recorded on the usage row.
            usage_log_id: The ai_usage_logs row the debit RPC already wrote for this
                invocation; it is completed in place rather than duplicated.
            invocation_id: One id per call. Content can repeat ($0 aspect rows), so
                deduplication keys on this and never on the call's figures.

        Returns:
            bool: True if logged successfully, False otherwise
        """
        try:
            if error_message is None and action in _FAILED_ACTIONS:
                error_message = f"call reported action={action}"
            invocation_id = invocation_id or str(uuid.uuid4())
            idem_key = invocation_id
            if idem_key in _recent_log_keys:
                self.logger.info(
                    f"↩️ Skipping duplicate AI-call log (retry of committed insert): {task}/{model}"
                )
                return True

            log_entry = {
                "id": invocation_id,
                "timestamp": datetime.utcnow().isoformat(),
                "job_id": job_id,
                "task": task,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": float(cost),  # Convert to float for JSON serialization
                "latency_ms": latency_ms,
                "confidence_score": None if confidence_score is None else round(confidence_score, 2),
                "confidence_breakdown": json_dumps(confidence_breakdown) if confidence_breakdown else None,
                "action": action,
                "fallback_reason": fallback_reason,
                "request_data": json_dumps(request_data) if request_data else None,  # Use custom encoder
                "response_data": json_dumps(response_data) if response_data else None,  # Use custom encoder
                "error_message": error_message,
                # M3-3: the PRIMARY log table carried no attribution at all.
                # Only the ai_usage_logs mirror did, so anything grouping by
                # tenant in the table actually named for AI calls found nothing.
                "user_id": user_id,
                "workspace_id": workspace_id,
                # NULL here means billed. Anything else names why it was not.
                "unbilled_reason": unbilled_reason,
            }

            # The audit row and the COST row are two different writes and only the
            # second one is money. Until 2026-09-15 a timeout on this one raised
            # straight past the mirror below, so the ai_usage_logs row was never
            # attempted and never buffered — 32 calls' spend left no trace anywhere
            # and every cost view read a smaller, perfectly plausible number.
            audit_ok = False
            audit_err: Optional[Exception] = None
            try:
                result = repeatable_insert(
                    self.supabase.client, "ai_call_logs", log_entry
                ).execute()
                audit_ok = bool(result.data)
            except Exception as e:
                audit_err = e

            if audit_ok:
                # Record idempotency key only AFTER confirmed success, so a
                # genuinely failed insert still retries via the decorator.
                _recent_log_keys[idem_key] = None
                while len(_recent_log_keys) > _RECENT_LOG_KEYS_MAX:
                    _recent_log_keys.popitem(last=False)

                self.logger.info(
                    f"✅ AI call logged: {task} | {model} | "
                    f"confidence={'-' if confidence_score is None else f'{confidence_score:.2f}'} | action={action} | "
                    f"cost=${cost:.4f} | latency={latency_ms}ms"
                )
            else:
                self.logger.warning(
                    "ai_call_logs insert failed (%s) — continuing to the ai_usage_logs "
                    "mirror so the cost row is still written or buffered",
                    audit_err or "no data returned",
                )

            # Mirror to ai_usage_logs (dashboard-facing table).
            # Audit fix #35: previously a single failed insert silently lost
            # the cost row. Now: 2 attempts, bump to ERROR on persistent
            # failure so operator sees cost-tracking gap.
            cost_data = cost_breakdown or ai_pricing.calculate_cost(model, input_tokens, output_tokens)
            # `calculate_cost` is TOKEN-based and returns $0 for GPU/time-based
            # endpoints (SLIG, PaddleOCR) which have 0 tokens. Those callers
            # (`log_time_based_call`) already computed the GPU-seconds cost and
            # pass it as `cost` — honor it when the token math is $0, otherwise
            # the mirror would silently bill $0 for every GPU call.
            _markup = float(cost_data.get("markup_multiplier", 1.5)) or 1.5
            _computed_billed = float(cost_data.get("billed_cost_usd", 0) or 0)
            _billed = _computed_billed if (cost_breakdown or _computed_billed > 0) else float(cost or 0)
            _computed_raw = float(cost_data.get("raw_cost_usd", 0) or 0)
            _raw = _computed_raw if (cost_breakdown or _computed_raw > 0) else (
                _billed / _markup if _markup else _billed
            )
            usage_entry = {
                # Minted HERE, not inside `repeatable_insert`, because this row can be
                # buffered and replayed by `_flush_dead_letter_rows`. The id has to be
                # the same on every attempt or the replay of a write that DID commit
                # books the spend twice — which is the failure the PostgREST retry patch
                # refuses to risk, and this buffer was taking it by hand.
                "id": str(uuid.uuid5(uuid.NAMESPACE_OID, f"ai_usage_logs:{invocation_id}")),
                "user_id": user_id,
                "workspace_id": workspace_id,
                "operation_type": task,
                "model_name": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "input_cost_usd": float(cost_data.get("input_cost_usd", 0)),
                "output_cost_usd": float(cost_data.get("output_cost_usd", 0)),
                "raw_cost_usd": _raw,
                "markup_multiplier": _markup,
                "billed_cost_usd": _billed,
                "job_id": job_id,
                "module_slug": module_slug,
                "product_id": product_id,
                "image_id": image_id,
                "unbilled_reason": unbilled_reason,
                "metadata": {
                    "action": action,
                    **({} if confidence_score is None else {"confidence_score": round(confidence_score, 2)}),
                    "latency_ms": latency_ms,
                    "fallback_reason": fallback_reason,
                    # DECLARE THE OUTCOME. `ops.silent_zero_provider` judges a provider
                    # only on rows carrying this key, and correctly so: a row that never
                    # claimed to succeed is not evidence that it failed. But nothing on
                    # this path set it, so every call it mirrors was outside the probe's
                    # view — 510 Voyage and 596 Anthropic calls in one week, against 30
                    # Perplexity calls that were watched and duly caught at 401.
                    "success": error_message is None,
                    "error": error_message,
                    "invocation_id": invocation_id,
                    **({"image_pixels": int(image_pixels)} if image_pixels is not None else {}),
                    **(cache_usage or {}),
                },
            }
            if usage_log_id:
                self._complete_debit_usage_row(usage_log_id, usage_entry)
                return audit_ok
            mirror_attempt = 0
            last_mirror_err = None
            while mirror_attempt < 2:
                try:
                    repeatable_insert(
                        self.supabase.client, "ai_usage_logs", usage_entry
                    ).execute()
                    last_mirror_err = None
                    break
                except Exception as usage_err:
                    last_mirror_err = usage_err
                    mirror_attempt += 1
            if last_mirror_err is not None:
                # Buffer for retry instead of permanently dropping the
                # billing row — flushed by _flush_dead_letter_rows on the
                # next successful log call.
                with _dead_letter_lock:
                    _dead_letter_usage_rows.append(usage_entry)
                self.logger.error(
                    f"❌ ai_usage_logs mirror failed 2x for "
                    f"{task}/{model} cost=${cost:.4f}: {last_mirror_err}. "
                    f"Row buffered for retry ({len(_dead_letter_usage_rows)} pending)."
                )
            else:
                self._flush_dead_letter_rows()

            return audit_ok

        except Exception as e:
            self.logger.error(f"❌ Failed to log AI call: {e}")
            # Don't fail the main operation if logging fails
            return False
    
    def _complete_debit_usage_row(self, usage_log_id: str, usage_entry: Dict[str, Any]) -> None:
        """Fill in the row the debit RPC wrote, instead of mirroring a second one.

        The RPC owns credits and unbilled_reason; this adds what only the caller
        knows: outcome, latency, attribution, and a cost the token table cannot price.
        """
        try:
            existing = (
                self.supabase.client.table("ai_usage_logs")
                .select("metadata")
                .eq("id", usage_log_id)
                .limit(1)
                .execute()
            )
            prior = ((existing.data or [{}])[0] or {}).get("metadata") or {}
            patch = {
                k: usage_entry[k]
                for k in ("raw_cost_usd", "markup_multiplier", "billed_cost_usd",
                          "input_cost_usd", "output_cost_usd", "job_id", "module_slug",
                          "product_id", "image_id")
                if usage_entry.get(k) is not None
            }
            patch["metadata"] = {**prior, **usage_entry["metadata"]}
            (
                self.supabase.client.table("ai_usage_logs")
                .update(patch)
                .eq("id", usage_log_id)
                .execute()
            )
        except Exception as e:
            self.logger.error(
                f"❌ Could not complete debit usage row {usage_log_id} for "
                f"{usage_entry.get('operation_type')}: {e}"
            )

    def _flush_dead_letter_rows(self) -> None:
        """Retry buffered ai_usage_logs rows that failed their original insert.

        Called opportunistically after each successful mirror insert (the DB
        is demonstrably reachable at that moment). Each row gets one attempt;
        rows that fail again go back to the front of the buffer. Best-effort —
        never raises.
        """
        try:
            with _dead_letter_lock:
                if not _dead_letter_usage_rows:
                    return
                pending = list(_dead_letter_usage_rows)
                _dead_letter_usage_rows.clear()
            flushed = 0
            for row in pending:
                try:
                    repeatable_insert(
                        self.supabase.client, "ai_usage_logs", row
                    ).execute()
                    flushed += 1
                except Exception:
                    with _dead_letter_lock:
                        _dead_letter_usage_rows.append(row)
            if flushed:
                self.logger.info(
                    f"✅ Flushed {flushed}/{len(pending)} buffered ai_usage_logs row(s) "
                    f"from the cost dead-letter buffer"
                )
        except Exception as flush_err:
            self.logger.warning(f"⚠️ Cost dead-letter flush failed: {flush_err}")

    async def log_claude_call(
        self,
        task: str,
        model: str,
        response: Any,
        latency_ms: int,
        confidence_score: Optional[float],
        confidence_breakdown: Optional[Dict[str, float]],
        action: str,
        job_id: Optional[str] = None,
        fallback_reason: Optional[str] = None,
        request_data: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        module_slug: Optional[str] = None,
        product_id: Optional[str] = None,
        image_id: Optional[str] = None,
        system_initiated: bool = False,
    ) -> bool:
        """
        Log a Claude API call and debit credits from user account.

        Args:
            task: Type of task
            model: Claude model (claude-opus-5-5, claude-opus-5-5, claude-haiku-5-5)
            response: Claude API response object
            latency_ms: Latency in milliseconds
            confidence_score: Calculated confidence score
            confidence_breakdown: Confidence breakdown dict
            action: 'use_ai_result' or 'fallback_to_rules'
            job_id: Optional job ID
            fallback_reason: Optional fallback reason
            request_data: Optional request data
            user_id: Principal to bill. Absent, the call is recorded as
                UNBILLED with reason `no_principal` and logged at ERROR - it is
                never silently skipped.
            workspace_id: Tenant the spend is attributed to
            system_initiated: Declare platform work that legitimately has
                nobody to bill. Records `system_initiated` instead of
                `no_principal`, so deliberate and accidental gaps stay
                distinguishable in the data.

        Returns:
            bool: True if logged successfully
        """
        if not user_id and not system_initiated:
            user_id = await self._job_payer(job_id)
        try:
            # Extract token usage from Claude response
            input_tokens = response.usage.input_tokens if hasattr(response, 'usage') else 0
            output_tokens = response.usage.output_tokens if hasattr(response, 'usage') else 0
            # Provider input_tokens EXCLUDES cache reads/writes, so they are billed as separate terms.
            usage = getattr(response, 'usage', None)
            cache_usage = {
                k: int(getattr(usage, k, 0) or 0)
                for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
            }

            # Calculate cost based on model
            cost = self._calculate_claude_cost(
                model, input_tokens, output_tokens,
                cache_usage["cache_read_input_tokens"], cache_usage["cache_creation_input_tokens"],
            )

            # Debit credits, and record the outcome either way. The `if user_id:`
            # that used to wrap this was the whole of M3-2: with no principal the
            # branch was skipped and nothing — not even a marker — was written.
            usage_log_id = None
            if user_id:
                unbilled_reason, usage_log_id = await self._debit(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    operation_type=task,
                    model_name=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    job_id=job_id,
                    metadata={'source': 'claude_api'},
                    module_slug=module_slug,
                    cache_read_tokens=cache_usage["cache_read_input_tokens"],
                    cache_write_tokens=cache_usage["cache_creation_input_tokens"],
                )
            elif system_initiated:
                # Declared by the caller: platform work with no tenant to bill.
                # Still recorded, so it is countable rather than invisible.
                unbilled_reason = 'system_initiated'
            else:
                unbilled_reason = self._record_missing_principal(task, model, cost)

            # Extract response text. Blocks are searched in order of how much they
            # tell an operator reading the log, NOT by position:
            content = getattr(response, 'content', None)
            if content:
                response_text = ""
                for block in content:
                    if getattr(block, 'type', None) == 'thinking':
                        continue
                    text = getattr(block, 'text', None)
                    if text:
                        response_text = text
                        break
                    tool_input = getattr(block, 'input', None)
                    if tool_input is not None:
                        response_text = json.dumps(tool_input)
                        break
            else:
                response_text = str(response)

            # The provider billed the call either way, so the debit above stands; the
            # row still has to say the reply was unusable.
            from app.services.core.claude_tool_call import claude_reply_failure

            reply_failure = claude_reply_failure(response, request_data)
            if reply_failure:
                action = "invalid_output"
                confidence_score = None

            return await self.log_ai_call(
                task=task,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
                latency_ms=latency_ms,
                confidence_score=confidence_score,
                confidence_breakdown=confidence_breakdown,
                action=action,
                error_message=reply_failure,
                usage_log_id=usage_log_id,
                job_id=job_id,
                fallback_reason=fallback_reason,
                request_data=request_data,
                response_data={"text": response_text[:500]},
                user_id=user_id,
                workspace_id=workspace_id,
                module_slug=module_slug,
                product_id=product_id,
                image_id=image_id,
                unbilled_reason=unbilled_reason,
                cache_usage=cache_usage,
            )

        except Exception as e:
            self.logger.error(f"❌ Failed to log Claude call: {e}")
            return False

    
    # All GPU-endpoint billing goes through `log_time_based_call`
    # (per-GPU-second pricing), which is the only correct path for SLIG
    # (Modal) / PaddleOCR (Modal structural pass) / future GPU
    # endpoints. Token-based cost math gave $0.00 for these and was a
    # latent billing bug.

    async def log_replicate_call(
        self,
        task: str,
        model: str,
        latency_ms: int,
        cost_per_generation_usd: Optional[float] = None,
        action: str = "use_ai_result",
        confidence_score: Optional[float] = None,
        confidence_breakdown: Optional[Dict[str, float]] = None,
        job_id: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        request_data: Optional[Dict[str, Any]] = None,
        response_data: Optional[Dict[str, Any]] = None,
        module_slug: Optional[str] = None,
        product_id: Optional[str] = None,
        image_id: Optional[str] = None,
    ) -> bool:
        """
        Log a Replicate per-generation API call.

        If cost_per_generation_usd is None, looks up the model's price from
        ai_pricing's per-generation pricing table (REPLICATE_PRICING).
        """
        if not user_id:
            user_id = await self._job_payer(job_id)
        try:
            if cost_per_generation_usd is None:
                cost_data = ai_pricing.calculate_replicate_cost(model=model, num_generations=1)
                cost = float(cost_data.get("billed_cost_usd", 0.0))
            else:
                # Apply markup manually
                cost = float(cost_per_generation_usd) * float(ai_pricing.MARKUP_MULTIPLIER)

            usage_log_id = None
            if user_id and cost > 0:
                _reason, usage_log_id = await self._debit(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    operation_type=task,
                    model_name=model,
                    input_tokens=0,
                    output_tokens=0,
                    job_id=job_id,
                    metadata={'source': 'replicate', 'billing': 'per_generation'},
                    module_slug=module_slug,
                )

            return await self.log_ai_call(
                task=task,
                model=model,
                input_tokens=0,
                output_tokens=0,
                cost=cost,
                latency_ms=latency_ms,
                confidence_score=confidence_score,
                confidence_breakdown=confidence_breakdown,
                action=action,
                job_id=job_id,
                request_data=request_data,
                response_data=response_data,
                user_id=user_id,
                workspace_id=workspace_id,
                module_slug=module_slug,
                product_id=product_id,
                image_id=image_id,
                usage_log_id=usage_log_id,
            )
        except Exception as e:
            self.logger.error(f"❌ Failed to log Replicate call: {e}")
            return False

    async def log_time_based_call(
        self,
        task: str,
        model: str,
        latency_ms: int,
        action: str = "use_ai_result",
        confidence_score: Optional[float] = None,
        confidence_breakdown: Optional[Dict[str, float]] = None,
        job_id: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        request_data: Optional[Dict[str, Any]] = None,
        response_data: Optional[Dict[str, Any]] = None,
        module_slug: Optional[str] = None,
        product_id: Optional[str] = None,
        image_id: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> bool:
        """
        Log a time-based (GPU endpoint) call: SLIG (Modal), PaddleOCR (Modal structural pass).

        Cost is computed from latency × hourly_rate (no token math, since
        these endpoints bill per GPU-second). Uses ai_pricing.calculate_cost
        with provider='huggingface' which routes to the time-based branch.

        This is the ONLY correct logger for HuggingFace endpoint calls.
        """
        if not user_id:
            user_id = await self._job_payer(job_id)
        try:
            # ai_pricing handles time_based billing internally — pass duration as
            # input_tokens placeholder isn't right; use the dedicated path.
            inference_seconds = max(latency_ms / 1000.0, 0.001)
            cost_data = ai_pricing.calculate_time_based_cost(
                model=model, inference_seconds=inference_seconds
            )
            cost = float(cost_data.get("billed_cost_usd", 0.0))

            usage_log_id = None
            if user_id and cost > 0:
                _reason, usage_log_id = await self._debit(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    operation_type=task,
                    model_name=model,
                    input_tokens=0,
                    output_tokens=0,
                    job_id=job_id,
                    metadata={'source': 'huggingface_endpoint', 'duration_s': inference_seconds, 'billing': 'time_based'},
                    module_slug=module_slug,
                )

            return await self.log_ai_call(
                task=task,
                model=model,
                input_tokens=0,
                output_tokens=0,
                cost=cost,
                latency_ms=latency_ms,
                confidence_score=confidence_score,
                confidence_breakdown=confidence_breakdown,
                action=action,
                job_id=job_id,
                request_data=request_data,
                response_data=response_data,
                user_id=user_id,
                workspace_id=workspace_id,
                module_slug=module_slug,
                product_id=product_id,
                image_id=image_id,
                error_message=error_message,
                usage_log_id=usage_log_id,
            )
        except Exception as e:
            self.logger.error(f"❌ Failed to log time-based call: {e}")
            return False

    def _calculate_claude_cost(
        self, model: str, input_tokens: int, output_tokens: int,
        cache_read_tokens: int = 0, cache_write_tokens: int = 0,
    ) -> float:
        """Calculate cost for Claude API call using centralized pricing (returns billed cost with markup)"""
        cost_data = ai_pricing.calculate_cost(
            model, input_tokens, output_tokens, provider="anthropic",
            cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens,
        )
        return float(cost_data['billed_cost_usd'])


    async def log_firecrawl_call(
        self,
        user_id: Optional[str],
        workspace_id: Optional[str],
        operation_type: str,
        credits_used: int,
        latency_ms: int,
        url: Optional[str] = None,
        pages_scraped: int = 1,
        success: bool = True,
        request_data: Optional[Dict[str, Any]] = None,
        response_data: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        module_slug: Optional[str] = None
    ) -> bool:
        """
        Log a Firecrawl API call and debit credits.

        Args:
            user_id: User ID who initiated the operation
            workspace_id: Workspace ID (optional)
            operation_type: Type of operation ('scrape', 'crawl', 'extract')
            credits_used: Number of Firecrawl credits consumed
            latency_ms: Latency in milliseconds
            url: URL that was scraped (optional)
            pages_scraped: Number of pages scraped
            success: Whether the operation succeeded
            request_data: Optional request data for debugging
            response_data: Optional response data for debugging
            error_message: Optional error message if call failed

        Returns:
            bool: True if logged successfully
        """
        try:
            # Calculate cost using Firecrawl pricing
            cost_usd = ai_pricing.calculate_firecrawl_cost(credits_used=credits_used)
            platform_credits = int(cost_usd * 100)

            # Prepare operation details
            operation_details = {
                "url": url,
                "pages_scraped": pages_scraped,
                "success": success,
                "latency_ms": latency_ms
            }

            # Debit credits from user account. Firecrawl is a paid upstream, so
            # a call with no principal is real money nobody was charged for -
            # log it rather than stepping over the branch. Written as
            # if/else, not two ifs: an `if user_id:` with no else is the exact
            # shape the M3-2 guard rejects, and rightly so.
            if not user_id:
                # WARNING for the same reason as _record_missing_principal:
                # ERROR is a Sentry event, and this is the common case.
                self.logger.warning(
                    "[ai_call_logger] UNBILLED (no principal) firecrawl op=%s url=%s "
                    "credits=%s - the scrape ran with no user_id, so no debit was "
                    "even attempted",
                    operation_type, url, credits_used,
                )
                usage_log_id = None
            else:
                # Priced per Firecrawl credit: the token debit charged every search 0.
                _reason, usage_log_id = await self._debit(
                    self.credits_service.debit_credits_for_firecrawl,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    operation_type=f"firecrawl_{operation_type}",
                    credits_used=credits_used,
                    url=url,
                    pages_scraped=pages_scraped,
                    metadata={'operation_details': operation_details},
                    module_slug=module_slug
                )

            # Log to ai_usage_logs. Schema has no api_provider / operation_details /
            # credits_used columns — those go into the jsonb `metadata` field.
            log_data = {
                'user_id': user_id,
                'workspace_id': workspace_id,
                'operation_type': operation_type,
                'model_name': 'firecrawl-scrape',
                'input_tokens': 0,
                'output_tokens': 0,
                'input_cost_usd': 0,
                'output_cost_usd': 0,
                'billed_cost_usd': float(cost_usd),
                'credits_debited': platform_credits,
                'module_slug': module_slug,
                'metadata': {
                    'api_provider': 'firecrawl',
                    'credits_used': credits_used,
                    'operation_details': operation_details,
                    'request': request_data,
                    'response': response_data,
                    'error': error_message,
                },
                'created_at': datetime.utcnow().isoformat()
            }

            log_data['metadata']['success'] = bool(success) and error_message is None
            if usage_log_id:
                self._complete_debit_usage_row(usage_log_id, log_data)
            else:
                repeatable_insert(
                    self.supabase.client, 'ai_usage_logs', log_data
                ).execute()

            self.logger.info(
                f"✅ Logged Firecrawl {operation_type}: {credits_used} credits "
                f"(${cost_usd:.4f} = {platform_credits} platform credits) for user {user_id}"
            )

            return True

        except Exception as e:
            self.logger.error(f"❌ Failed to log Firecrawl call: {e}")
            return False

    async def log_vision_guided_extraction(
        self,
        page_num: int,
        model: str,
        detections: int,
        confidence: float,
        latency_ms: int,
        cost: float,
        job_id: Optional[str] = None,
        document_id: Optional[str] = None,
        extraction_method: str = "vision_guided",
        success: bool = True,
        error_message: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        request_data: Optional[Dict[str, Any]] = None,
        response_data: Optional[Dict[str, Any]] = None,
        module_slug: Optional[str] = None
    ) -> bool:
        """
        Log a vision-guided extraction call.

        Tracks vision model calls for product image extraction with:
        - Page number and detections count
        - Model used and confidence scores
        - Latency and cost
        - Success/failure status

        Args:
            page_num: PDF page number processed
            model: Vision model used (e.g., claude-opus-5-5, claude-haiku-5-5)
            detections: Number of products detected on page
            confidence: Average detection confidence (0.0-1.0)
            latency_ms: Latency in milliseconds
            cost: Cost in USD
            job_id: Optional job ID for tracking
            document_id: Optional document ID
            extraction_method: Extraction method used (vision_guided, pymupdf)
            success: Whether extraction succeeded
            error_message: Optional error message if failed
            user_id: Optional user ID for credit debit
            workspace_id: Optional workspace ID for credit debit
            request_data: Optional request data for debugging
            response_data: Optional response data for debugging

        Returns:
            bool: True if logged successfully
        """
        try:
            # Debit credits if user_id provided
            if user_id and success:
                _reason, _usage_log_id = await self._debit(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    operation_type="vision_guided_extraction",
                    model_name=model,
                    input_tokens=0,  # Vision models don't report tokens the same way
                    output_tokens=0,
                    metadata={
                        'job_id': job_id,
                        'document_id': document_id,
                        'page_num': page_num,
                        'detections': detections,
                        'confidence': confidence,
                        'extraction_method': extraction_method
                    },
                    module_slug=module_slug
                )

            # Log to ai_call_logs
            log_entry = {
                "timestamp": datetime.utcnow().isoformat(),
                "job_id": job_id,
                "task": "vision_guided_extraction",
                "model": model,
                "input_tokens": 0,  # Vision models don't report tokens
                "output_tokens": 0,
                "cost": float(cost),
                "latency_ms": latency_ms,
                "confidence_score": round(confidence, 2),
                "confidence_breakdown": json_dumps({
                    "detection_confidence": confidence,
                    "detections_count": detections,
                    "page_num": page_num
                }),
                "action": "use_ai_result" if success else "fallback_to_rules",
                "fallback_reason": error_message if not success else None,
                "request_data": json_dumps(request_data) if request_data else None,
                "response_data": json_dumps(response_data) if response_data else None,
                "error_message": error_message
            }

            # Insert into database
            result = repeatable_insert(
                self.supabase.client, "ai_call_logs", log_entry
            ).execute()

            if result.data:
                self.logger.info(
                    f"✅ Vision extraction logged: page={page_num} | {model} | "
                    f"detections={detections} | confidence={confidence:.2f} | "
                    f"cost=${cost:.4f} | latency={latency_ms}ms"
                )
                return True
            else:
                self.logger.error("❌ Failed to log vision extraction: No data returned")
                return False

        except Exception as e:
            self.logger.error(f"❌ Failed to log vision extraction: {e}")
            return False


