"""Monitoring never wakes a Modal GPU: /health and the GPU watch read state, they do not call endpoints."""

import importlib.util
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _code(rel: str) -> str:
    spec = importlib.util.spec_from_file_location("comment_budget", _ROOT / "scripts" / "comment_budget.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.blank_comments((_ROOT / rel).read_text(encoding="utf-8"))


def _health_handler() -> str:
    src = _code("app/main.py")
    start = src.index("async def health_check(")
    end = src.index("\n@app.", start)
    return src[start:end]


def test_health_never_calls_a_modal_endpoint():
    body = _health_handler()
    assert not re.search(r"slig_modal_url[^\n]*/health", body)
    assert not re.search(r"paddle_base_url[^\n]*/health", body)
    assert ".modal.run" not in body


def test_gpu_watch_reads_the_account_api_only():
    src = _code("app/api/gpu_watch_routes.py")
    assert not re.search(r"\b(httpx|requests|aiohttp)\b", src)
    assert "modal_url" not in src and ".modal.run" not in src
    assert '"container", "list"' in src and '"billing", "report"' in src


def test_gpu_watch_is_cron_gated():
    src = _code("app/api/gpu_watch_routes.py")
    assert "Depends(_verify_cron_secret)" in src
