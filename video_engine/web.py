"""The renderer's HTTP interface, the same on our server and on Modal; only how a job is queued differs."""

import hashlib
import hmac
import os
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from video_engine import engine


class Busy(Exception):
    """The queue is full; the caller takes the other renderer."""


class Lost(Exception):
    """No job has this id, as after a restart."""


class Job(BaseModel):
    html: str = Field(max_length=2_000_000)
    width: int = Field(ge=320, le=engine.MAX_SIDE)
    height: int = Field(ge=320, le=engine.MAX_SIDE)
    fps: int = Field(ge=12, le=30)
    duration: float = Field(gt=0, le=engine.MAX_SECONDS)
    sound: bool
    music: str | None = Field(default=None, pattern=r"^[a-z0-9-]{2,60}$")
    music_gain: float = Field(default=0.45, ge=0, le=1)
    # A voice-over, or the sound of the filmed clip.
    speech: str | None = Field(default=None, max_length=2000)
    speech_at: float = Field(default=0, ge=0, le=engine.MAX_SECONDS)
    clips: list[str] = Field(default_factory=list, max_length=5)
    three: bool = False
    engine: str | None = Field(default=None, pattern=r"^chrome$")


class Cover(BaseModel):
    url: str = Field(max_length=2000)
    at: float = Field(ge=0, le=60)


class Clip(BaseModel):
    url: str = Field(max_length=2000)


def build(start: Callable[[dict, str], Awaitable[str]], collect: Callable[[str], Awaitable[dict | None]]) -> FastAPI:
    """`start` queues a job and gives its id; `collect` gives the result, or None while it is drawn."""

    def key(authorization: str = Header(default="")) -> str:
        # Only the hash is stored here; the key itself lives in the platform's secret store.
        expected = os.environ.get("VIDEO_RENDER_KEY_SHA256", "")
        if not expected:
            raise HTTPException(503, "The renderer has no key configured.")
        if not hmac.compare_digest(hashlib.sha256(authorization.removeprefix("Bearer ").encode()).hexdigest(), expected):
            raise HTTPException(401, "Unauthorized")
        return authorization

    def with_file(url: str, what: str, use: Callable[[Path, Path], object]):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            try:
                engine._download(url, source, what)
                return use(source, Path(tmp) / "out")
            except (ValueError, RuntimeError) as e:
                raise HTTPException(422, str(e)[:400]) from e

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.post("/render", status_code=202)
    async def render(job: Job, auth: str = Depends(key)):
        try:
            return {"id": await start(job.model_dump(), auth)}
        except Busy as e:
            raise HTTPException(503, "The renderer is busy.") from e

    @api.get("/render/{job_id}", dependencies=[Depends(key)])
    async def result(job_id: str):
        try:
            done = await collect(job_id)
        except Lost as e:
            raise HTTPException(404, "The renderer no longer has this video.") from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, str(e)[:400]) from e
        if done is None:
            return Response(status_code=202)
        note = (done["note"] or "").encode("ascii", "replace").decode().replace("\n", " ").replace("\r", " ")
        return Response(done["video"], media_type="video/mp4", headers={"X-Render-Engine": done["engine"], "X-Render-Note": note})

    @api.post("/cover", dependencies=[Depends(key)])
    def cover(job: Cover):
        return Response(with_file(job.url, "The video", lambda source, out: engine.still(source, job.at, out.with_suffix(".jpg"))), media_type="image/jpeg")

    @api.post("/clip", dependencies=[Depends(key)])
    def clip(job: Clip):
        return with_file(job.url, "The clip", lambda source, _: engine.facts(source))

    @api.post("/sound", dependencies=[Depends(key)])
    def sound(job: Clip):
        return Response(with_file(job.url, "The clip", lambda source, out: engine.sound_of(source, out.with_suffix(".mp3"))), media_type="audio/mpeg")

    return api
