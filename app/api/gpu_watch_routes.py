"""GPU watch: what is running and billing on Modal, read from Modal's ACCOUNT API only.

Never calls a GPU endpoint, so reading it can never wake a container. The verdict is
derived in SQL (`gpu_watch_verdict`); this route only reports facts.
"""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException

router = APIRouter(prefix="/api/internal/gpu-watch", tags=["Internal"])

_CLI_TIMEOUT_S = 60


def _verify_cron_secret(x_cron_secret: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("CRON_SECRET") or ""
    if not expected:
        raise HTTPException(status_code=500, detail="CRON_SECRET not configured")
    if x_cron_secret != expected:
        raise HTTPException(status_code=403, detail="Invalid x-cron-secret")


async def _modal(*args: str) -> Any:
    cli = os.getenv("MODAL_CLI") or "modal"
    proc = await asyncio.create_subprocess_exec(
        cli, *args, "--json",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=_CLI_TIMEOUT_S)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError(f"modal {' '.join(args)} timed out")
    if proc.returncode != 0:
        raise RuntimeError(f"modal {' '.join(args)} exited {proc.returncode}: {err.decode()[:300]}")
    return json.loads(out.decode() or "null")


def _iso(value: Any) -> Optional[str]:
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


async def _month_days(month_start: datetime, now: datetime) -> Any:
    if month_start.date() >= now.date():
        return []
    return await _modal("billing", "report", "--start", month_start.strftime("%Y-%m-%d"),
                        "--end", now.strftime("%Y-%m-%d"), "--resolution", "d")


@router.get("")
async def gpu_watch(_: None = Depends(_verify_cron_secret)) -> Dict[str, Any]:
    if not (os.getenv("MODAL_TOKEN_ID") and os.getenv("MODAL_TOKEN_SECRET")):
        return {"ok": False, "error": "MODAL_TOKEN_ID / MODAL_TOKEN_SECRET not set on the MIVAA host"}
    now = datetime.now(timezone.utc)
    hour_end = now.replace(minute=0, second=0, microsecond=0)
    hour_start = hour_end - timedelta(hours=25)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    try:
        apps, containers, hourly, daily = await asyncio.gather(
            _modal("app", "list"),
            _modal("container", "list"),
            _modal("billing", "report", "--start", hour_start.strftime("%Y-%m-%dT%H:%M:%S"),
                   "--end", hour_end.strftime("%Y-%m-%dT%H:%M:%S"), "--resolution", "h"),
            _month_days(month_start, now),
        )
    except Exception as e:  # noqa: BLE001 - reported as an unknown verdict, never as healthy
        return {"ok": False, "error": str(e)[:400]}

    def _bucket(rows: Any) -> List[Dict[str, Any]]:
        return [
            {"app": r.get("description"), "start": _iso(r.get("interval_start")), "usd": float(r.get("cost") or 0)}
            for r in (rows or [])
        ]

    return {
        "ok": True,
        "checked_at": now.isoformat(),
        "apps": [
            {"name": a.get("Description") or a.get("description"), "state": a.get("State") or a.get("state"),
             "tasks": a.get("Tasks") or a.get("tasks")}
            for a in (apps or [])
        ],
        "containers": [
            {"id": c.get("container_id"), "app": c.get("app_name"), "started_at": _iso(c.get("start_time"))}
            for c in (containers or [])
        ],
        "hourly": _bucket(hourly),
        "month_daily": _bucket(daily),
    }
