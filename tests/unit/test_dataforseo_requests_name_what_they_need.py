"""Requests DataForSEO refuses or silently misreads, checked against its sandbox on 2026-12-31."""

import asyncio

import pytest

pytest.importorskip("httpx")

from tests.unit.test_dataforseo_free_refusal_retry import client_mod  # noqa: E402


def _call(method, items=(), **params):
    sent = []
    c = client_mod.DataForSEOUnifiedClient(sandbox=True)

    async def fake_call(path, body=None, **kw):
        sent.append((path, body))
        if path == "/dataforseo_labs/categories":
            return client_mod.DataForSEOResult(ok=True, items=[{"category_code": 7, "category_name": "Flooring"}])
        return client_mod.DataForSEOResult(ok=True, items=[dict(i) for i in items])

    c._call = fake_call
    return asyncio.run(getattr(c, method)(**params)), sent


def test_whois_filters_on_the_domain_asked_about():
    _, sent = _call("domain_whois", target="example.com")
    assert sent[0][1] == [{"limit": 1, "filters": ["domain", "=", "example.com"]}]


def test_app_keywords_use_the_engine_name_and_the_only_market_there_is():
    for store, engine in (("google_play", "google"), ("app_store", "apple")):
        _, sent = _call("labs_app_keywords", store=store, app_id="x", country_code="GR")
        assert sent[0][0] == f"/dataforseo_labs/{engine}/keywords_for_app/live"
        assert sent[0][1][0]["location_code"] == 2840
    res, sent = _call("labs_app_keywords", store="other", app_id="x")
    assert not res.ok and sent == []


@pytest.mark.parametrize("method", ["onpage_duplicate_tags", "onpage_duplicate_content", "onpage_microdata"])
def test_whole_site_problem_lists_come_from_the_page_list(method):
    _, sent = _call(method, task_id="t")
    path, body = sent[0]
    assert path == "/on_page/pages" and body[0]["filters"]


def test_broken_links_are_filtered_before_the_row_limit():
    _, sent = _call("onpage_links", task_id="t", broken_only=True)
    assert sent[0][1][0]["filters"] == ["is_broken", "=", True]
    _, sent = _call("onpage_links", task_id="t")
    assert "filters" not in sent[0][1][0]


def test_domain_categories_carry_names():
    res, _ = _call("labs_categories_for_domain", target="example.com", items=[{"categories": [7]}, {"categories": [99]}])
    assert [i["category_name"] for i in res.items] == ["Flooring", None]


def test_ai_answer_path_exists():
    _, sent = _call("serp_google_ai_summary", keyword="tiles")
    assert sent[0][0] == "/serp/google/ai_mode/live/advanced"


def test_maps_search_from_a_point_replaces_the_country():
    _, sent = _call("serp_google_maps", keyword="tiles", location_coordinate="37.97,23.72,14z", depth=20)
    assert sent[0][1] == [{"keyword": "tiles", "language_code": "en", "location_coordinate": "37.97,23.72,14z", "depth": 20}]
    _, sent = _call("serp_google_maps", keyword="tiles", country_code="GR")
    assert sent[0][1][0]["location_code"] and "depth" not in sent[0][1][0]
    res, sent = _call("serp_google_maps", keyword="tiles", location_coordinate="Athens")
    assert not res.ok and sent == []
