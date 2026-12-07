"""Guard: rank checks can use DataForSEO's Standard queue (#603)."""

import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_MOD = _ROOT / "app" / "services" / "integrations" / "dataforseo_serp_targeting.py"
_CLIENT = _ROOT / "app" / "services" / "integrations" / "dataforseo_unified_client.py"
_ROUTES = _ROOT / "app" / "api" / "seo_agent_routes.py"

_ID = "12070332-2844-0066-0000-8bacf9d1f5cd"


def _load():
    spec = importlib.util.spec_from_file_location("dataforseo_serp_targeting", _MOD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t = _load()


def _queued(**kw):
    base = dict(tag="row-1", keyword="πλακάκια", country_location=2300, language_code="el",
                depth=100, paa_depth=0)
    base.update(kw)
    return t.queued_organic_task(**base)


class TestQueuedTask:
    def test_normal_priority_and_tag_are_sent(self):
        task = _queued(resolve_poisoned=True, device="mobile")
        assert task["priority"] == 1
        assert task["tag"] == "row-1"
        assert task["device"] == "mobile"
        assert task["resolve_poisoned_results"] is True
        assert "people_also_ask_click_depth" not in task

    @pytest.mark.parametrize("bad", ["", None, "x" * 256])
    def test_a_task_without_a_usable_tag_is_refused(self, bad):
        with pytest.raises(ValueError):
            _queued(tag=bad)

    @pytest.mark.parametrize("bad", ["", None, "   "])
    def test_an_empty_keyword_is_refused_before_it_is_posted(self, bad):
        with pytest.raises(ValueError):
            _queued(keyword=bad)


class TestPostedTasks:
    # The reply DataForSEO gave on 2026-12-07 to one good and one bad task in a batch.
    RAW = {"status_code": 20000, "cost": 0.00525, "tasks_error": 1, "tasks": [
        {"id": _ID, "status_code": 20100, "status_message": "Task Created.", "cost": 0.00525,
         "data": {"tag": "row-1"}, "result": None},
        {"id": "12070332-2844-0066-0000-9a96edf07f3d", "status_code": 40501,
         "status_message": "Invalid Field: 'keyword'.", "cost": 0, "data": {"tag": "row-2"}},
    ]}

    def test_a_mixed_batch_keeps_the_created_task(self):
        rows = t.posted_tasks(self.RAW)
        assert [r["tag"] for r in rows] == ["row-1", "row-2"]
        assert rows[0]["created"] and rows[0]["id"] == _ID and rows[0]["cost_usd"] == 0.00525
        assert not rows[1]["created"] and rows[1]["id"] is None and rows[1]["cost_usd"] == 0.0

    @pytest.mark.parametrize("raw", [None, {}, {"tasks": None}, "nope"])
    def test_no_tasks_is_no_rows(self, raw):
        assert t.posted_tasks(raw) == []


class TestTaskGet:
    def test_path_takes_only_a_task_id(self):
        assert t.task_get_path(_ID) == f"/serp/google/organic/task_get/advanced/{_ID}"
        for bad in ("", None, "../x", _ID + "/../y", _ID.upper(), 5):
            with pytest.raises(ValueError):
                t.task_get_path(bad)

    def test_waiting_in_the_queue_is_not_a_failure(self):
        assert t.is_task_pending("dataforseo task 40601: Task Handed.")
        assert t.is_task_pending("dataforseo task 40602: Task In Queue.")
        assert not t.is_task_pending("dataforseo task 40101: Internal SE Error.")
        assert not t.is_task_pending(None)


def test_the_client_and_dispatcher_expose_the_queue():
    client = _CLIENT.read_text(encoding="utf-8")
    routes = _ROUTES.read_text(encoding="utf-8")
    for method in ("serp_google_organic_task_post", "serp_google_organic_tasks_ready",
                   "serp_google_organic_task_get"):
        assert f"async def {method}(" in client
        assert f'"{method}"' in routes
    assert '"/serp/google/organic/task_post"' in client
    assert "serp_targeting.task_get_path(task_id)" in client


def test_fetching_a_result_does_not_book_its_cost_a_second_time():
    client = _CLIENT.read_text(encoding="utf-8")
    assert "cost_usd=0.0 if already_billed else cost" in client
    get = client.split("async def serp_google_organic_task_get(")[1].split("async def ")[0]
    assert "already_billed=True" in get
