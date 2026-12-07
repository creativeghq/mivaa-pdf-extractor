"""Who the SERP is fetched FOR: device and location. Stdlib only, so CI can test it."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

SERP_DEVICES = ("desktop", "mobile")

_COUNTRY_ISO = re.compile(r"^[A-Za-z]{2}$")
_TASK_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

#: DataForSEO accepts at most this many tasks in one task_post.
QUEUE_BATCH_MAX = 100
#: Standard queue, normal priority: resolves every GoTo URL (High and Live resolve about half).
QUEUE_PRIORITY_NORMAL = 1
#: "Task Created" for one queued task.
TASK_CREATED = 20100
#: "Task Handed" / "Task In Queue": the task exists and has no result yet.
TASK_PENDING_CODES = (40601, 40602)


def normalize_device(device: Optional[str]) -> str:
    value = (device or "desktop").strip().lower()
    if value not in SERP_DEVICES:
        raise ValueError(f"device must be one of {', '.join(SERP_DEVICES)}, got {device!r}")
    return value


def normalize_location_code(location_code: Any) -> Optional[int]:
    if location_code is None or location_code == "":
        return None
    if isinstance(location_code, bool):
        raise ValueError("location_code must be a positive integer")
    try:
        value = int(location_code)
    except (TypeError, ValueError):
        raise ValueError(f"location_code must be a positive integer, got {location_code!r}") from None
    if value <= 0 or str(value) != str(location_code).strip():
        raise ValueError(f"location_code must be a positive integer, got {location_code!r}")
    return value


def organic_task(
    *, keyword: str, country_location: int, language_code: str, depth: int, paa_depth: int,
    device: Optional[str] = None, location_code: Any = None, resolve_poisoned: bool = False,
) -> Dict[str, Any]:
    """A city `location_code` replaces the country one; it never combines with it.
    DataForSEO accepts a PAA click depth of 1-4 only, so 0 omits the field (40501 otherwise)."""
    city = normalize_location_code(location_code)
    task = {
        "keyword": keyword,
        "location_code": city if city is not None else country_location,
        "language_code": language_code,
        "device": normalize_device(device),
        "depth": depth,
    }
    if paa_depth and paa_depth > 0:
        task["people_also_ask_click_depth"] = min(int(paa_depth), 4)
    if resolve_poisoned:
        # Restores organic listings Google swapped for automated requests; +1 page charge.
        task["resolve_poisoned_results"] = True
    return task


def locations_path(country_code: Optional[str]) -> str:
    code = (country_code or "").strip()
    if not _COUNTRY_ISO.match(code):
        raise ValueError(f"country_code must be a two-letter ISO code, got {country_code!r}")
    return f"/serp/google/locations/{code.lower()}"


def queued_organic_task(*, tag: str, **kwargs: Any) -> Dict[str, Any]:
    """`organic_task` for the Standard queue. The tag is how a result finds its row again."""
    label = str(tag or "").strip()
    if not label or len(label) > 255:
        raise ValueError("a queued task needs a tag of 1-255 characters")
    if not str(kwargs.get("keyword") or "").strip():
        raise ValueError("a queued task needs a keyword")
    task = organic_task(**kwargs)
    task["priority"] = QUEUE_PRIORITY_NORMAL
    task["tag"] = label
    return task


def posted_tasks(raw: Any) -> List[Dict[str, Any]]:
    """One row per task of a task_post reply. A batch can mix created and refused tasks."""
    rows: List[Dict[str, Any]] = []
    for task in ((raw or {}).get("tasks") or []) if isinstance(raw, dict) else []:
        if not isinstance(task, dict):
            continue
        code = int(task.get("status_code") or 0)
        rows.append({
            "tag": (task.get("data") or {}).get("tag"),
            "id": task.get("id") if code == TASK_CREATED else None,
            "created": code == TASK_CREATED,
            "status_code": code,
            "status_message": task.get("status_message"),
            "cost_usd": float(task.get("cost") or 0.0),
        })
    return rows


def is_task_id(task_id: Any) -> bool:
    return isinstance(task_id, str) and bool(_TASK_ID.match(task_id))


def task_get_path(task_id: Any) -> str:
    if not is_task_id(task_id):
        raise ValueError(f"task_id is not a DataForSEO task id: {task_id!r}")
    return f"/serp/google/organic/task_get/advanced/{task_id}"


def is_task_pending(error: Optional[str]) -> bool:
    """True when a task_get failed only because the queue has not answered yet."""
    return any(f"task {code}" in str(error or "") for code in TASK_PENDING_CODES)
