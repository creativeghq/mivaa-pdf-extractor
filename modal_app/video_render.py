"""Modal deployment: turns one HTML scene (`window.__scene.seek(t)`) into an MP4, on CPU."""

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

CPU = float(os.environ.get("VIDEO_RENDER_CPU", "8"))
MAX_CONTAINERS = int(os.environ.get("VIDEO_RENDER_MAX_CONTAINERS", "4"))
PLAYWRIGHT_VERSION = "1.49.1"
MAX_SECONDS = 30
MAX_SIDE = 1920
WORKERS = 6
MAX_CUES = 60
# The scene may load only our own storage and the pinned font files.
ALLOWED_HOSTS = {"bgbavxtjlbvgplozizxu.supabase.co", "cdn.jsdelivr.net"}
SOUND_HOST = "https://app.materialshub.gr/static/video-sounds/"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(f"playwright=={PLAYWRIGHT_VERSION}", "fastapi[standard]==0.115.6", "httpx==0.28.1")
    .run_commands("playwright install --with-deps chromium")
)
app = modal.App("video-render")


def _shoot(html: str, width: int, height: int, fps: int, frames: list[int], out: Path) -> list[dict]:
    from urllib.parse import urlparse

    from playwright.sync_api import sync_playwright

    failed: list[str] = []

    def route(r):
        url = urlparse(r.request.url)
        if url.scheme in ("data", "blob", "about") or (url.scheme == "https" and url.hostname in ALLOWED_HOSTS):
            r.continue_()
        else:
            r.abort()

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--force-color-profile=srgb", "--hide-scrollbars"])
        try:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page.route("**/*", route)
            page.on("requestfailed", lambda r: failed.append(r.url[:200]))
            page.set_content(html, wait_until="load", timeout=60_000)
            page.wait_for_function("window.__scene || window.__sceneError", timeout=60_000)
            error = page.evaluate("window.__sceneError || null")
            if error or failed:
                raise RuntimeError(f"The scene could not be drawn: {'a file did not load: ' + failed[0] if failed else error}")
            for i in frames:
                page.evaluate("t => window.__scene.seek(t)", i / fps)
                page.screenshot(path=str(out / f"{i:05d}.jpg"), type="jpeg", quality=95)
            return page.evaluate("window.__scene.cues || []")
        finally:
            browser.close()


def _sound_files(cues: list[dict], out: Path) -> dict[str, Path]:
    import httpx

    files = {}
    for name in sorted({c["sound"] for c in cues}):
        if not name.replace("-", "").isalpha():
            raise ValueError("Unknown sound name.")
        res = httpx.get(f"{SOUND_HOST}{name}.wav", timeout=20)
        if res.status_code != 200 or res.content[:4] != b"RIFF":
            raise RuntimeError(f"The sound {name} is not published.")
        files[name] = out / f"{name}.wav"
        files[name].write_bytes(res.content)
    return files


def encode(frame_dir: Path, fps: int, duration: float, cues: list[dict], sounds: dict[str, Path], ffmpeg: str = "ffmpeg") -> bytes:
    """Always writes an audio track: some networks reject a video that has none."""
    args = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "%05d.jpg"),
            "-f", "lavfi", "-t", f"{duration}", "-i", "anullsrc=r=48000:cl=stereo"]
    filters, labels = [], ["[1:a]"]
    for n, cue in enumerate(cues):
        args += ["-i", str(sounds[cue["sound"]])]
        gain = min(1.5, max(0.0, float(cue["gain"])))
        filters.append(f"[{n + 2}:a]aresample=48000,volume={gain},adelay={int(float(cue['at']) * 1000)}:all=1,"
                       f"aformat=channel_layouts=stereo[s{n}]")
        labels.append(f"[s{n}]")
    filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0,alimiter=limit=0.9[a]")
    target = frame_dir / "out.mp4"
    args += ["-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[a]",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-c:a", "aac", "-b:a", "160k", "-t", f"{duration}", "-movflags", "+faststart", str(target)]
    done = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise RuntimeError(f"The video could not be encoded: {done.stderr[-400:]}")
    return target.read_bytes()


@app.function(image=image, cpu=CPU, memory=8192, timeout=600, max_containers=MAX_CONTAINERS, scaledown_window=30)
def render(job: dict) -> bytes:
    fps, duration = int(job["fps"]), float(job["duration"])
    count = round(duration * fps)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        with ThreadPoolExecutor(WORKERS) as pool:
            shots = [pool.submit(_shoot, job["html"], job["width"], job["height"], fps, list(range(w, count, WORKERS)), out)
                     for w in range(WORKERS)]
            drawn = [s.result() for s in shots]
        cues = drawn[0][:MAX_CUES] if job["sound"] else []
        return encode(out, fps, duration, cues, _sound_files(cues, out))


@app.function(image=image, scaledown_window=60, max_containers=2, secrets=[modal.Secret.from_name("video-render-key")])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import hashlib
    import hmac

    from fastapi import Depends, FastAPI, Header, HTTPException, Response
    from pydantic import BaseModel, Field

    class Job(BaseModel):
        html: str = Field(max_length=2_000_000)
        width: int = Field(ge=320, le=MAX_SIDE)
        height: int = Field(ge=320, le=MAX_SIDE)
        fps: int = Field(ge=12, le=30)
        duration: float = Field(gt=0, le=MAX_SECONDS)
        sound: bool

    def key(authorization: str = Header(default="")):
        # Only the hash is stored here; the key itself lives in the platform's secret store.
        expected = os.environ.get("VIDEO_RENDER_KEY_SHA256", "")
        if not expected:
            raise HTTPException(503, "The renderer has no key configured.")
        if not hmac.compare_digest(hashlib.sha256(authorization.removeprefix("Bearer ").encode()).hexdigest(), expected):
            raise HTTPException(401, "Unauthorized")

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.post("/render", dependencies=[Depends(key)], status_code=202)
    async def start(job: Job):
        call = await render.spawn.aio(job.model_dump())
        return {"id": call.object_id}

    @api.get("/render/{call_id}", dependencies=[Depends(key)])
    async def collect(call_id: str):
        try:
            data = await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except TimeoutError:
            return Response(status_code=202)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, str(e)[:400]) from e
        return Response(data, media_type="video/mp4")

    return api
