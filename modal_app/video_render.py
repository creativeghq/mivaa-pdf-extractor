"""Modal deployment of the video renderer: 3D videos, and Chrome as the backup for the one on our server."""

import os
import sys
import tempfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/root")
sys.path.insert(0, str(ROOT))
from video_engine import engine  # noqa: E402

CPU = float(os.environ.get("VIDEO_RENDER_CPU", "8"))
MAX_CONTAINERS = int(os.environ.get("VIDEO_RENDER_MAX_CONTAINERS", "4"))
PLAYWRIGHT_VERSION = "1.49.1"

image = (
    # bloodmotion needs the C library of Ubuntu 24.04 or later.
    modal.Image.from_registry(f"mcr.microsoft.com/playwright/python:v{PLAYWRIGHT_VERSION}-noble")
    .apt_install("ffmpeg", "curl", "libegl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri")
    .add_local_file(ROOT / "video_engine" / "install-bloodmotion.sh", "/tmp/install-bloodmotion.sh", copy=True)
    .run_commands(f"bash /tmp/install-bloodmotion.sh {engine.BLOODMOTION_VERSION}")
    .pip_install(f"playwright=={PLAYWRIGHT_VERSION}", "fastapi[standard]==0.115.6", "httpx==0.28.1", extra_options="--break-system-packages")
    .add_local_python_source("video_engine")
)
app = modal.App("video-render")


@app.function(image=image, cpu=CPU, memory=8192, timeout=600, max_containers=MAX_CONTAINERS, scaledown_window=30)
def render(job: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        return engine.make(job, ("chrome",) if job["engine"] == "chrome" else ("bloodmotion", "chrome"), Path(tmp))


@app.function(image=image, scaledown_window=60, max_containers=2, secrets=[modal.Secret.from_name("video-render-key")])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from video_engine import web as interface

    async def start(job: dict, _auth: str) -> str:
        return (await render.spawn.aio(job)).object_id

    async def collect(job_id: str) -> dict | None:
        try:
            return await modal.FunctionCall.from_id(job_id).get.aio(timeout=0)
        except TimeoutError:
            return None

    return interface.build(start, collect)
