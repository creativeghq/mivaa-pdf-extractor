"""The renderer on our own server: one video at a time with bloodmotion, and Chrome on Modal for one that fails."""

import logging
import os
import tempfile
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import httpx

from video_engine import engine, web

MAX_WAITING = 3
KEEP_SECONDS = 3600
BACKUP_SECONDS = 480
log = logging.getLogger("uvicorn.error")
drawing = ThreadPoolExecutor(1)
# Waiting for Modal holds no processor, so it must not hold up the next video either.
waiting = ThreadPoolExecutor(4)
jobs: dict[str, tuple[Future, float]] = {}


def _backup(job: dict, auth: str, why: str) -> dict:
    base = os.environ.get("VIDEO_RENDER_BACKUP_URL", "").rstrip("/")
    if not base:
        raise RuntimeError(why)
    until = time.monotonic() + BACKUP_SECONDS
    with httpx.Client(headers={"Authorization": auth}, timeout=60) as http:
        asked = http.post(f"{base}/render", json={**job, "engine": "chrome"})
        if asked.status_code != 202:
            raise RuntimeError(f"{why} The backup renderer refused it too ({asked.status_code}).")
        while time.monotonic() < until:
            time.sleep(4)
            res = http.get(f"{base}/render/{asked.json()['id']}")
            if res.status_code == 200:
                return {"video": res.content, "engine": "chrome", "note": why}
            if res.status_code == 422:
                raise RuntimeError(str(res.json().get("detail", why)))
    raise RuntimeError(f"{why} The backup renderer took too long.")


def _draw(job: dict, auth: str, done: Future) -> None:
    begun = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = engine.make(job, ("bloodmotion",), Path(tmp))
        log.info("video drawn in %.1f s", time.monotonic() - begun)
        done.set_result(result)
    except Exception as e:  # noqa: BLE001
        why = str(e)[:400]
        log.warning("bloodmotion failed, Chrome takes over: %s", why)

        def take_over():
            try:
                done.set_result(_backup(job, auth, why))
            except Exception as failed:  # noqa: BLE001
                done.set_exception(failed)

        waiting.submit(take_over)


async def start(job: dict, auth: str) -> str:
    now = time.monotonic()
    for old in [k for k, (f, at) in jobs.items() if f.done() and now - at > KEEP_SECONDS]:
        del jobs[old]
    if sum(not f.done() for f, _ in jobs.values()) >= MAX_WAITING:
        raise web.Busy
    job_id, done = f"own-{uuid.uuid4()}", Future()
    jobs[job_id] = (done, now)
    drawing.submit(_draw, job, auth, done)
    return job_id


async def collect(job_id: str) -> dict | None:
    if job_id not in jobs:
        raise web.Lost
    done = jobs[job_id][0]
    return done.result() if done.done() else None


app = web.build(start, collect)
