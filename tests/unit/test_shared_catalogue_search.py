"""Shared products: ranked beside the account's own, public facts only, off unless asked."""

import asyncio
import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


shared = _load("_shared_catalogue", "app/services/search/shared_catalogue.py")


class _Client:
    def __init__(self, data):
        self.data, self.calls = data, []

    def rpc(self, name, args):
        self.calls.append((name, args))
        return self

    def execute(self):
        return self


def test_each_source_is_searched_only_within_the_ids_the_rule_returned():
    seen = []

    async def search(owner, visible):
        seen.append((owner, visible))
        score = 0.4 if owner == "mine" else 0.9
        return {"results": [{"id": f"{owner}-1", "score": score}]}

    out = asyncio.run(shared.search_with_shared(
        search, "mine", [{"workspace_id": "root", "label": "MaterialsHub", "product_ids": ["root-1"]}], 10))
    assert seen == [("mine", None), ("root", {"root-1"})]
    assert [r["id"] for r in out["results"]] == ["root-1", "mine-1"]
    assert out["results"][0]["shared_from"] == "MaterialsHub"
    assert "shared_from" not in out["results"][1]


def test_a_failed_source_is_reported_not_read_as_no_match():
    async def search(owner, visible):
        return {"results": [], "error": "down"} if owner == "root" else {"results": []}

    out = asyncio.run(shared.search_with_shared(
        search, "mine", [{"workspace_id": "root", "label": "x", "product_ids": []}], 5))
    assert out["error"] == "down"


def test_a_shared_row_keeps_only_public_facts():
    client = _Client([{"id": "a", "metadata": {"finish": "matt"}, "attributes": None}])
    rows = asyncio.run(shared.keep_public_facts(client, [
        {"id": "own", "metadata": {"cost": 1}},
        {"id": "a", "shared_from": "MaterialsHub", "metadata": {"cost": 9}, "workspace_id": "root", "source_document_id": "d"},
        {"id": "gone", "shared_from": "MaterialsHub", "metadata": {"cost": 9}},
    ]))
    assert client.calls == [("public_product_facts", {"p_product_ids": ["a", "gone"]})]
    assert rows[0]["metadata"] == {"cost": 1}
    assert rows[1] == {"id": "a", "shared_from": "MaterialsHub", "metadata": {"finish": "matt"}, "attributes": {}}
    assert len(rows) == 2


def test_the_flag_defaults_off_and_the_route_uses_the_one_rule():
    budget = _load("comment_budget", "scripts/comment_budget.py")
    rag = budget.blank_comments((_ROOT / "app/api/rag_routes.py").read_text(encoding="utf-8"))
    aspect = budget.blank_comments((_ROOT / "app/api/search.py").read_text(encoding="utf-8"))
    for src in (rag, aspect):
        assert "include_shared_catalogue: bool = Field(False" in src
        assert "shared_sources(" in src
    assert rag.index("keep_public_facts(supabase_client") < rag.index("redact_internal_fields(supabase_client, enhanced_results)")
    assert 'r.get("product_id") in visible' in aspect
