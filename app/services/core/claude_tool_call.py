"""One forced tool call. The model returns a structured object or it fails.

WHAT IT REPLACES
----------------
34 parsers across 22 files ask a model for JSON in a prompt and then repair the reply
when it is not JSON — 15 of them by stripping markdown fences (#32). The fence-strip is
the tell: it is an admission that the free-form contract does not hold, written by
someone who had already seen it break.

Every one of those sites has the same three properties, and forcing the tool call
removes all three at once:

  1. a prompt ASKING for JSON — the model may still write prose around it
  2. a parser that REPAIRS the reply — regex, fence-stripping, first-`{...}` matching
  3. a failure path that degrades to None or a skip — so a broken reply is
     indistinguishable from a legitimate "nothing found"

With `tool_choice` forced, the model cannot return prose, so there is nothing to repair,
and an absent tool block is a broken API contract rather than an ambiguous result.

WHY IT IS SHARED
----------------
The correct shape already existed in FOUR files — `document_classifier`,
`consensus_validator`, `chunk_type_classification_service`, and the vision path — each
with its own hand-copied "find the tool_use block, raise if absent" loop. This session
has now unified a debit rule that had seven copies (#30 M16-1) and a PDF bounds check
that had three (#35 M20-2). This is the same argument, made before the drift rather
than after it.

INVARIANT 9 AND THE HONEST SCOPE
--------------------------------
The platform rule requires forced tool-calling for "a classifier whose verdict drives a
DB write or alert". Not all 34 sites are that: a parser feeding a search ranking is a
robustness concern, one feeding an INSERT is the invariant. Both benefit; only the
second is mandatory. The guard file ratchets the total down rather than claiming all 34
are equally urgent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger(__name__)

#: Mirrors `claude_helper._DEFAULT_CONFIDENCE` (no measured confidence). Kept local so
#: this module stays import-light for the source-based guard test.
_DEFAULT_CONFIDENCE = None


@dataclass(frozen=True)
class ToolCallResult:
    """The tool input, AND the token usage that produced it."""

    data: Dict[str, Any]
    input_tokens: int = 0
    output_tokens: int = 0


class ToolCallNotReturned(RuntimeError):
    """The model returned no tool_use block for a FORCED tool_choice.

    A distinct type on purpose. This is not "the model was unsure" and not "nothing
    matched" — it is the API contract breaking, and it is retryable. Collapsing it into
    None is what made the free-form parsers unable to tell a broken reply from an empty
    one.
    """


class UnparseableReply(ToolCallNotReturned):
    """A strict-schema reply that was not JSON. Retried once; refusals and max_tokens are not."""


SCHEMA_ENFORCEMENT_FAILED = "schema_enforcement_failed"


def _reject_schema_enforcement_failure(response: Any, label: str) -> None:
    """Models after 5.5 stop this way when their output broke the schema: discard it, ask once more."""
    if getattr(response, "stop_reason", None) == SCHEMA_ENFORCEMENT_FAILED:
        raise UnparseableReply(f"{label} stopped with {SCHEMA_ENFORCEMENT_FAILED} — the reply does not match its schema")


def _structured_output_spec(kind: str, name: str, required: Optional[List[str]]) -> Dict[str, Any]:
    """What `ai_call_logger.claude_reply_failure` checks the billed reply against."""
    return {"structured_output": {"kind": kind, "name": name, "required": list(required or [])}}


def extract_tool_input(response: Any, tool_name: str) -> Dict[str, Any]:
    """The tool input from a forced tool call, or raise.

    Never returns a default. `tool_choice` was forced, so an absent block means the
    contract broke, and guessing would be worse than admitting it.
    """
    if getattr(response, "stop_reason", None) == "refusal":
        raise ToolCallNotReturned(
            f"{tool_name!r} was refused by the model — a refusal is a failed call"
        )
    _reject_schema_enforcement_failure(response, repr(tool_name))
    for block in (getattr(response, "content", None) or []):
        if getattr(block, "type", None) == "tool_use":
            if getattr(block, "name", tool_name) != tool_name:
                continue
            tool_input = getattr(block, "input", None)
            if isinstance(tool_input, dict):
                return tool_input
            raise ToolCallNotReturned(
                f"tool_use block for {tool_name!r} carried {type(tool_input).__name__}, "
                "not an object"
            )
    raise ToolCallNotReturned(
        f"no tool_use block for {tool_name!r} despite a forced tool_choice"
    )


def claude_reply_failure(response: Any, request_data: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why a billed Claude reply is unusable, or None when it is a result.

    `request_data["structured_output"]` (set by the entry points below) names the contract
    the reply must meet. It is checked with the extractor the caller uses, so the log
    row and the caller cannot disagree about whether the call worked.
    """
    if getattr(response, "stop_reason", None) == "refusal":
        return "refusal: the model declined to answer"
    spec = request_data.get("structured_output") if isinstance(request_data, dict) else None
    if not isinstance(spec, dict):
        return None
    try:
        if spec.get("kind") == "schema":
            data = extract_structured_output(response, spec.get("name") or "structured output")
        else:
            data = extract_tool_input(response, spec.get("name") or "")
    except ToolCallNotReturned as e:
        return f"invalid structured output: {e}"[:500]
    missing = [k for k in (spec.get("required") or []) if data.get(k) in (None, "")]
    if missing:
        return f"invalid structured output: no value for {missing}"
    return None


async def call_with_tool(
    *,
    task: str,
    model: str,
    messages: List[Dict[str, Any]],
    tool: Dict[str, Any],
    max_tokens: int = 1024,
    system: Optional[str] = None,
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    product_id: Optional[str] = None,
    image_id: Optional[str] = None,
    required: Optional[List[str]] = None,
    confidence_key: Optional[str] = None,
    #: Merged into the request alongside the forced tool. For call-shape parameters
    #: that are not about the schema — `thinking`, `output_config.effort`. Without a
    #: passthrough, every caller that wants adaptive thinking has to bypass this
    #: helper and hand-build the tool_choice, which is exactly the drift it exists to
    #: prevent. `tools`/`tool_choice` are owned here and cannot be overridden.
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> ToolCallResult:
    """Call Claude with `tool` forced, and return its validated input plus usage."""
    from app.services.core.claude_helper import tracked_claude_call_async
    from app.services.core.claude_models import rejects_forced_tool_choice

    # Where forcing is a 400 the request goes out as `auto`, so a reply with no tool
    # block is possible rather than a broken contract: ask once more, never three times.
    attempts = 2 if rejects_forced_tool_choice(model) else 1
    for attempt in range(1, 3):
        response = await tracked_claude_call_async(
            task=task,
            model=model,
            confidence_score=(
                (lambda r: extract_tool_input(r, tool["name"]).get(confidence_key))
                if confidence_key
                else _DEFAULT_CONFIDENCE
            ),
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            job_id=job_id,
            user_id=user_id,
            workspace_id=workspace_id,
            product_id=product_id,
            image_id=image_id,
            request_data=_structured_output_spec("tool", tool["name"], required),
            extra_kwargs={
                **(extra_kwargs or {}),
                # Last, deliberately: the forced tool is this helper's whole contract and a
                # caller must not be able to unset it by passing its own `tool_choice`.
                "tools": [tool],
                "tool_choice": {"type": "tool", "name": tool["name"]},
            },
        )
        try:
            tool_input = extract_tool_input(response, tool["name"])
            break
        except ToolCallNotReturned as e:
            retryable = attempt < attempts or (attempt == 1 and isinstance(e, UnparseableReply))
            if not retryable or getattr(response, "stop_reason", None) in ("refusal", "max_tokens"):
                raise
            logger.warning("%s — asking once more: %s", tool["name"], e)

    missing = [k for k in (required or []) if tool_input.get(k) in (None, "")]
    if missing:
        raise ToolCallNotReturned(
            f"{tool['name']} returned no value for {missing} — the reply is structurally "
            "valid but does not answer the question"
        )

    usage = getattr(response, "usage", None)
    return ToolCallResult(
        data=tool_input,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )


def extract_structured_output(response: Any, label: str) -> Dict[str, Any]:
    """The JSON object from a strict `output_config.format` reply, or raise.

    Same contract as `extract_tool_input`, one rung over: a reply that does not parse is
    the API contract breaking, NOT something to repair. There is deliberately no fence
    strip and no first-`{...}` match here — that is the whole point of asking the server
    to grammar-constrain the output, and a salvage parser would put back the ambiguity
    between "broken reply" and "nothing found".
    """
    import json

    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise ToolCallNotReturned(
            f"{label} was refused by the model (category={category!r}) — a refusal is a "
            "failed analysis, never a result to parse"
        )
    if stop_reason == "max_tokens":
        raise ToolCallNotReturned(
            f"{label} hit max_tokens before finishing its reply — the JSON ends mid-object"
        )
    _reject_schema_enforcement_failure(response, label)

    text = "".join(
        str(getattr(block, "text", ""))
        for block in (getattr(response, "content", None) or [])
        if getattr(block, "type", None) == "text"
    ).strip()

    if not text:
        raise ToolCallNotReturned(f"{label} returned no text block to read JSON from")

    try:
        parsed = json.loads(text)
    except Exception as e:
        raise UnparseableReply(
            f"{label} returned text that is not JSON despite a strict output schema: {e}; "
            f"reply began {text[:300]!r}"
        ) from e

    if not isinstance(parsed, dict):
        raise ToolCallNotReturned(
            f"{label} returned {type(parsed).__name__}, not an object"
        )
    return parsed


_UNSUPPORTED_SCHEMA_KEYS = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "maxItems",
})
_SUBSCHEMA_MAPS = ("properties", "$defs", "definitions", "patternProperties")


def api_compatible_schema(node: Any) -> Any:
    """A copy of `node` without the constraints strict output rejects with a 400.

    Ranges are not lost: callers validate the parsed object (pydantic `ge`/`le`, registry
    min/max rules) and an out-of-range value fails there. Keys inside `properties` are field
    NAMES, so a field called `minimum` survives.
    """
    if isinstance(node, list):
        return [api_compatible_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: Dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "minItems" and isinstance(value, int) and value > 1:
            continue
        if key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            out[key] = {name: api_compatible_schema(sub) for name, sub in value.items()}
        else:
            out[key] = api_compatible_schema(value)
    return out


async def call_with_schema(
    *,
    task: str,
    model: str,
    messages: List[Dict[str, Any]],
    output_config: Dict[str, Any],
    max_tokens: int = 1024,
    system: Optional[str] = None,
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    product_id: Optional[str] = None,
    image_id: Optional[str] = None,
    required: Optional[List[str]] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> ToolCallResult:
    """`call_with_tool`, expressed as a strict output schema instead of a forced tool.

    Identical guarantee and identical failure type. It exists because forced tool use
    (`tool_choice` `any`/`tool`) returns a 400 on Fable 5.1, so a path shaped as a forced
    tool cannot even be MEASURED against the newest model. `output_config.format` is the
    documented equivalent for the case where the forced call only ever existed to get a
    schema-valid object back, which is exactly what the vision path does.
    """
    from app.services.core.claude_helper import tracked_claude_call_async

    fmt = dict(output_config.get("format") or {})
    # `name` is our log label only: the Messages API 400s on it ("Extra inputs are not permitted").
    label = fmt.pop("name", None) or task
    if "schema" in fmt:
        fmt["schema"] = api_compatible_schema(fmt["schema"])
    output_config = {**output_config, "format": fmt} if fmt else output_config

    merged = {**(extra_kwargs or {})}
    caller_output_config = merged.pop("output_config", None) or {}
    for attempt in (1, 2):
        response = await tracked_claude_call_async(
            task=task,
            model=model,
            confidence_score=_DEFAULT_CONFIDENCE,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            job_id=job_id,
            user_id=user_id,
            workspace_id=workspace_id,
            product_id=product_id,
            image_id=image_id,
            request_data=_structured_output_spec("schema", label, required),
            extra_kwargs={
                **merged,
                # `effort` and the schema both live under output_config, so the caller's
                # call-shape keys are merged rather than replaced — dropping either silently
                # would change what the model does with no error.
                "output_config": {**caller_output_config, **output_config},
            },
        )
        try:
            data = extract_structured_output(response, label)
            break
        except UnparseableReply as e:
            if attempt == 2:
                raise
            logger.warning("%s — asking once more: %s", label, e)

    missing = [k for k in (required or []) if data.get(k) in (None, "")]
    if missing:
        raise ToolCallNotReturned(
            f"{label} returned no value for {missing} — the reply is structurally valid "
            "but does not answer the question"
        )

    usage = getattr(response, "usage", None)
    return ToolCallResult(
        data=data,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )


async def stream_with_tool(
    *,
    task: str,
    model: str,
    messages: List[Dict[str, Any]],
    tool: Dict[str, Any],
    max_tokens: int = 1024,
    system: Optional[str] = None,
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    product_id: Optional[str] = None,
    image_id: Optional[str] = None,
    required: Optional[List[str]] = None,
    confidence_key: Optional[str] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """`call_with_tool`, streamed — same forced tool, same logging, incremental input.

    Yields ``{"type": "partial", "json": str}`` for each fragment of the tool input's
    JSON text as Anthropic emits it, then exactly one
    ``{"type": "result", "result": ToolCallResult}``.

    WHY A SECOND ENTRY POINT
    ------------------------
    A forced tool returns one object, so `call_with_tool` cannot hand anything back
    until the last byte lands. For a tool whose input is a LIST — segmentation's
    `zones`, and anything else that answers "find all of X" — that is the whole
    latency: every element is decided long before the reply ends. Pair this with
    `streaming_json.ArrayItemStreamer` to act on each element as it closes.

    The forced-tool contract is unchanged: `tools` / `tool_choice` are still owned
    here, an absent tool block is still `ToolCallNotReturned`, and `required` is still
    checked. A partial-yield consumer that stops early simply stops receiving
    fragments — but the caller must drain to the `result` event to get the validated
    input and to let the cost logging run.
    """
    from app.services.core.claude_helper import tracked_claude_stream_async

    response = None
    async for event in tracked_claude_stream_async(
        task=task,
        model=model,
        confidence_score=(
            (lambda r: extract_tool_input(r, tool["name"]).get(confidence_key))
            if confidence_key
            else _DEFAULT_CONFIDENCE
        ),
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        job_id=job_id,
        user_id=user_id,
        workspace_id=workspace_id,
        product_id=product_id,
        image_id=image_id,
        request_data=_structured_output_spec("tool", tool["name"], required),
        extra_kwargs={
            **(extra_kwargs or {}),
            # Last, deliberately — same reason as `call_with_tool`: a caller must not
            # be able to unset the forced tool by passing its own `tool_choice`.
            "tools": [tool],
            "tool_choice": {"type": "tool", "name": tool["name"]},
        },
    ):
        if event["type"] == "input_json":
            yield {"type": "partial", "json": event["partial"]}
        elif event["type"] == "complete":
            response = event["response"]

    if response is None:
        raise ToolCallNotReturned(
            f"the {tool['name']!r} stream ended without a completion event"
        )

    # Named before `extract_tool_input` gets to it, because it produces a much better
    # error than the one that would otherwise surface. A reply cut off at max_tokens
    # ends mid-object, so the accumulated input does not parse and the generic message
    # is "carried NoneType, not an object" — true, and useless. Raise the actual cause:
    # the answer was too long for the budget, and the fix is the budget.
    if getattr(response, "stop_reason", None) == "max_tokens":
        raise ToolCallNotReturned(
            f"{tool['name']} hit max_tokens ({max_tokens}) before finishing its reply — "
            "the elements already streamed are complete, the rest were never written"
        )

    from app.services.core.claude_models import rejects_forced_tool_choice

    try:
        tool_input = extract_tool_input(response, tool["name"])
    except ToolCallNotReturned as e:
        # Sent as `auto` on these models; one non-streamed retry, same as `call_with_tool`.
        if (not rejects_forced_tool_choice(model) and not isinstance(e, UnparseableReply)) or response.stop_reason == "refusal":
            raise
        logger.warning("%s — asking once more: %s", tool["name"], e)
        retried = await call_with_tool(
            task=task, model=model, messages=messages, tool=tool, max_tokens=max_tokens,
            system=system, job_id=job_id, user_id=user_id, workspace_id=workspace_id,
            product_id=product_id, image_id=image_id, required=required,
            confidence_key=confidence_key, extra_kwargs=extra_kwargs,
        )
        yield {"type": "result", "result": retried}
        return

    missing = [k for k in (required or []) if tool_input.get(k) in (None, "")]
    if missing:
        raise ToolCallNotReturned(
            f"{tool['name']} returned no value for {missing} — the reply is structurally "
            "valid but does not answer the question"
        )

    usage = getattr(response, "usage", None)
    yield {
        "type": "result",
        "result": ToolCallResult(
            data=tool_input,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        ),
    }
