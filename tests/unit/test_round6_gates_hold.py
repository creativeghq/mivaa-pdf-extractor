"""Guards for audit round 6: route ownership, paid work, and failures reported as results."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"

_spec = importlib.util.spec_from_file_location("comment_budget_r6", ROOT / "scripts" / "comment_budget.py")
_budget = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_budget)


def _code(rel: str) -> str:
    return _budget.blank_comments((APP / rel).read_text(encoding="utf-8"))


def _func(rel: str, name: str) -> str:
    """Source of one function with its decorators, comments and docstrings removed."""
    for node in ast.walk(ast.parse(_code(rel))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:] or [ast.Pass()]
            return ast.unparse(node)
    raise AssertionError(f"{rel} has no function {name}")


def _names(rel: str) -> set:
    return {
        n.name for n in ast.walk(ast.parse(_code(rel)))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


# ── the client's method names ───────────────────────────────────────────────

def test_no_module_calls_the_javascript_client_spelling():
    offenders = [
        str(p.relative_to(ROOT)) for p in APP.rglob("*.py")
        if ".maybeSingle(" in (src := p.read_text(encoding="utf-8")) and ".maybeSingle(" in _budget.blank_comments(src)
    ]
    assert not offenders, f"postgrest-py has maybe_single(), not maybeSingle(): {offenders}"


def test_project_tracking_survives_a_missing_row():
    """maybe_single().execute() returns None, not an object with empty data."""
    tracking = pytest.importorskip("app.api.project_tracking_routes")

    class Query:
        def __getattr__(self, _name):
            return lambda *a, **k: self

        def execute(self):
            return None

    with pytest.raises(tracking.HTTPException) as refused:
        tracking._owned_project(SimpleNamespace(table=lambda _n: Query()), "p", "u")
    assert refused.value.status_code == 404


def test_job_research_reads_the_field_the_context_has():
    assert not re.search(r"\bworkspace\.id\b", _code("api/job_research_routes.py"))


# ── ownership ───────────────────────────────────────────────────────────────

def test_merging_and_deleting_products_needs_more_than_membership():
    rel = "api/duplicate_detection_routes.py"
    for name in ("batch_detect_duplicates", "merge_products", "drop_product", "undo_merge",
                 "update_duplicate_status"):
        assert "await _require_catalogue_admin(" in _func(rel, name), name
    assert "require_workspace_capability" in _func(rel, "_require_catalogue_admin")
    for name in ("merge_products", "undo_merge", "update_duplicate_status"):
        assert "user_id=_actor(" in _func(rel, name), f"{name} trusts a body user_id"


@pytest.mark.parametrize("rel, name, marker", [
    ("api/price_monitoring_routes.py", "submit_classifier_correction", "_enforce_tracked_query_owner"),
    ("api/facet_routes.py", "canonicalize", ".eq('workspace_id', workspace_id)"),
    ("api/products.py", "batch_categorize_products", "require_workspace_capability"),
    ("api/embeddings.py", "generate_clip_image_embedding", "Depends(require_trusted_service)"),
    ("api/embeddings.py", "generate_clip_text_embedding", "Depends(require_trusted_service)"),
])
def test_route_carries_its_gate(rel, name, marker):
    assert marker in _func(rel, name)


def test_mention_product_lookup_is_scoped_to_the_callers_workspace():
    body = _func("api/mention_monitoring_routes.py", "_resolve_product")
    assert "workspace_id" in body and "404" in body


def test_kb_documents_are_gated_on_read_and_on_write():
    code = _code("api/knowledge_base.py")
    assert code.count("_assert_doc_readable(") > 1
    assert code.count("_assert_doc_writable(") > 1


def test_search_history_is_read_for_the_token_holder_only():
    code = _code("api/suggestions.py")
    assert "request.user_id" not in code
    popular = _func("services/search/search_suggestions_service.py", "_get_popular_matches")
    assert "workspace_id" in popular and "popular_searches" not in popular


def test_claims_are_confined_before_a_route_sees_them():
    assert "_confine_claims(" in _func("dependencies.py", "verify_internal_access")


def test_sam_job_id_cannot_leave_its_folder():
    assert "^[A-Za-z0-9_-]{1,100}$" in _code("api/sam_routes.py")


# ── paid work ───────────────────────────────────────────────────────────────

def test_a_cancelled_paid_call_is_refunded():
    paid_door = pytest.importorskip("app.utils.paid_door")
    refunds = []

    async def run():
        async with paid_door.metered_door(
            user_id="u", workspace_id="w", cost=2, operation_type="t",
            debit=lambda **k: True, refund=lambda **k: refunds.append(k["amount"]),
        ):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())
    assert refunds == [2]


def test_metering_that_breaks_refuses_the_work():
    metering = pytest.importorskip("app.utils.credit_metering")
    with pytest.raises(metering.HTTPException) as refused:
        asyncio.run(metering.meter_operation({}, "s", "op"))
    assert refused.value.status_code == 401


def test_batch_categorize_debits_first_and_is_bounded():
    body = _func("api/products.py", "batch_categorize_products")
    assert body.index("debit_credits(") < body.index("asyncio.gather(")
    assert "refund_credits(" in body
    assert "le=BATCH_CATEGORIZE_MAX" in _code("api/products.py")


def _handler_names(node: ast.Try):
    return [ast.unparse(h.type) if h.type else "" for h in node.handlers]


def test_a_refusal_is_not_rewrapped_as_a_server_error():
    """`except Exception` around a gate turns its 402/403/404 into a retryable 500."""
    bad = []
    for rel in ("api/ai_services_routes.py", "api/duplicate_detection_routes.py", "api/suggestions.py"):
        for fn in ast.walk(ast.parse(_code(rel))):
            if not isinstance(fn, ast.AsyncFunctionDef) or not fn.decorator_list:
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.Try):
                    continue
                names = _handler_names(node)
                inside = ast.unparse(ast.Module(node.body, []))
                if "Exception" in names and "HTTPException" not in names and re.search(
                    r"metered_door|raise HTTPException", inside
                ):
                    bad.append(f"{rel}:{fn.name}")
    assert not bad, bad


# ── failures are not answers ────────────────────────────────────────────────

def test_a_failed_rag_answer_is_an_error():
    code = _code("api/rag_routes.py")
    assert code.count("_raise_if_answer_failed(") >= 3
    assert "query embedding unavailable" in code


def test_health_refresh_has_a_floor_because_the_probes_are_paid():
    code = _code("main.py")
    assert re.search(r"_ai_health_forced_ttl\s*=\s*[1-9]\d", code)
    assert "_ai_health_forced_ttl if force_refresh" in code


def test_error_reports_carry_no_credentials():
    tree = ast.parse(_code("main.py"))
    allowed = next(
        ast.literal_eval(n.value.args[0]) for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_REPORTABLE_HEADERS"
    )
    assert not {"authorization", "cookie", "x-cron-secret", "apikey", "x-api-key"} & {h.lower() for h in allowed}
    assert "dict(request.headers)" not in _code("main.py")


def test_sentry_debug_is_not_public():
    block = re.search(r'@app\.get\(\s*"/sentry-debug"[^\n]*', _code("main.py"))
    assert block and "require_admin" in block.group(0)


def test_removed_routes_stay_removed():
    for rel in ("api/user_feedback.py", "api/saved_searches_routes.py",
                "services/integrations/sentiment_analysis_service.py",
                "services/search/search_deduplication_service.py"):
        assert not (APP / rel).exists(), rel
    assert "trending" not in " ".join(_names("api/suggestions.py"))


# ── SSRF ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("host", ["100.64.0.1", "[::ffff:127.0.0.1]", "[::ffff:169.254.169.254]", "192.0.0.8"])
def test_ssrf_guard_refuses_every_non_global_address(host):
    guard = pytest.importorskip("app.utils.ssrf_guard")
    with pytest.raises(guard.SSRFError):
        guard.assert_safe_url(f"https://{host}/x")
