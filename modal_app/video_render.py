"""Modal deployment: turns one HTML scene (`window.__scene.seek(t)`) into an MP4, on CPU."""

import json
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
MUSIC_HOST = "https://app.materialshub.gr/static/video-music/"
STORAGE_PREFIX = "https://bgbavxtjlbvgplozizxu.supabase.co/storage/v1/object/public/"
CLIP_HOST = "clip.local"
MAX_CLIP_BYTES = 100 * 1024 * 1024
FROZEN_SECONDS = 2.5
FLAT_SPREAD = 1.5
SILENT_DB = -45.0
# The level the social networks play at; louder is turned down by them, quieter sounds weak.
TARGET_LUFS = -14.0
MAX_GAIN_DB = 12.0

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(f"playwright=={PLAYWRIGHT_VERSION}", "fastapi[standard]==0.115.6", "httpx==0.28.1")
    .run_commands("playwright install --with-deps chromium")
)
app = modal.App("video-render")


def _download(url: str, target: Path, what: str) -> None:
    """Streams one of our own public files to disk, refusing anything stored elsewhere or too large."""
    import httpx

    if not url.startswith(STORAGE_PREFIX):
        raise ValueError(f"{what} must be stored on the platform.")
    size = 0
    with httpx.stream("GET", url, timeout=60) as res, target.open("wb") as f:
        if res.status_code != 200:
            raise RuntimeError(f"{what} did not load ({res.status_code}).")
        for chunk in res.iter_bytes():
            size += len(chunk)
            if size > MAX_CLIP_BYTES:
                raise RuntimeError(f"{what} is larger than 100 MB.")
            f.write(chunk)


def still(video: Path, at: float, out: Path, ffmpeg: str = "ffmpeg") -> bytes:
    """The picture at one moment of a video; past the end it is the last one."""
    for args in (["-ss", f"{at}"], ["-sseof", "-0.2"]):
        done = subprocess.run([ffmpeg, "-y", "-loglevel", "error", *args, "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out)],
                              capture_output=True, text=True, timeout=60)
        if done.returncode == 0 and out.exists() and out.stat().st_size:
            return out.read_bytes()
    raise RuntimeError(f"The picture could not be taken: {done.stderr[-200:]}")


def facts(source: Path, ffmpeg: str = "ffmpeg") -> dict:
    """How long a clip is, whether it has sound, and whether a phone filmed it in HDR."""
    import re

    # Without an output ffmpeg always exits with an error, after printing what the file holds.
    report = subprocess.run([ffmpeg, "-hide_banner", "-protocol_whitelist", "file", "-i", str(source)], capture_output=True, text=True, timeout=60).stderr
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", report)
    if not length or "Video:" not in report:
        raise RuntimeError("The clip could not be read.")
    hours, minutes, seconds = length.groups()
    return {"seconds": int(hours) * 3600 + int(minutes) * 60 + float(seconds), "sound": "Audio:" in report,
            "hdr": next((curve for curve in ("arib-std-b67", "smpte2084") if curve in report), None)}


def sound_of(source: Path, out: Path, ffmpeg: str = "ffmpeg") -> bytes:
    """A clip's own sound as MP3, which the speech reader and the browser both take."""
    if not facts(source, ffmpeg)["sound"]:
        raise RuntimeError("The clip has no sound.")
    _run([ffmpeg, "-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(source), "-vn", "-t", str(MAX_SECONDS),
          "-ar", "48000", "-b:a", "160k", str(out)], "The sound could not be read")
    return out.read_bytes()


# An HDR picture shown as it is looks grey and washed out on every network.
HDR_TO_SDR = ("zscale=pin=bt2020:min=bt2020nc:tin={}:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
              "zscale=t=bt709:m=bt709:r=pc,format=yuvj420p,")


def _clip_frames(urls: list[str], width: int, height: int, fps: int, duration: float, out: Path) -> dict[str, dict]:
    """Chromium here has no MP4 decoder, so each clip becomes numbered JPEGs at the output rate."""
    clips = {}
    for n, url in enumerate(urls):
        folder = out / f"clip{n}"
        folder.mkdir()
        source = folder / "source"
        _download(url, source, "A clip")
        hdr = facts(source)["hdr"]
        tone = HDR_TO_SDR.format(hdr) if hdr else ""
        done = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(source), "-t", f"{duration}",
             "-vf", f"fps={fps},{tone}scale={width}:{height}:force_original_aspect_ratio=increase", "-q:v", "2", str(folder / "%d.jpg")],
            capture_output=True, text=True, timeout=180)
        count = len(list(folder.glob("*.jpg")))
        if done.returncode != 0 or not count:
            raise RuntimeError(f"A clip could not be read: {done.stderr[-200:]}")
        clips[url] = {"base": f"https://{CLIP_HOST}/{n}/", "count": count, "fps": fps}
    return clips


def _shoot(html: str, width: int, height: int, fps: int, frames: list[int], out: Path) -> list[dict]:
    from urllib.parse import urlparse

    from playwright.sync_api import sync_playwright

    failed: list[str] = []

    def route(r):
        url = urlparse(r.request.url)
        if url.hostname == CLIP_HOST:
            clip, frame = url.path.strip("/").split("/")
            r.fulfill(path=out / f"clip{int(clip)}" / f"{int(frame.removesuffix('.jpg'))}.jpg", content_type="image/jpeg")
        elif url.scheme in ("data", "blob", "about") or (url.scheme == "https" and url.hostname in ALLOWED_HOSTS):
            r.continue_()
        else:
            r.abort()

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--force-color-profile=srgb", "--hide-scrollbars", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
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
                page.evaluate("async t => { window.__scene.seek(t); await Promise.all([...document.images].map((i) => i.decode())); }", i / fps)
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


def _music_file(name: str, out: Path) -> Path:
    import httpx

    res = httpx.get(f"{MUSIC_HOST}{name}.mp3", timeout=30)
    if res.status_code != 200 or not res.headers.get("content-type", "").startswith("audio/"):
        raise RuntimeError(f"The music track {name} is not published.")
    path = out / "music.mp3"
    path.write_bytes(res.content)
    return path


def _run(args: list[str], failure: str) -> str:
    done = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise RuntimeError(f"{failure}: {done.stderr[-400:]}")
    return done.stderr


def _mix(out: Path, duration: float, cues: list[dict], sounds: dict[str, Path], music: tuple[Path, float] | None, ffmpeg: str,
         speech: tuple[Path, float] | None = None) -> Path:
    """One stereo track: the music dips under each effect and under speech, then the whole track is brought to TARGET_LUFS."""
    import re

    args = [ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-t", f"{duration}", "-i", "anullsrc=r=48000:cl=stereo"]
    filters, labels = [], ["[0:a]"]
    for n, cue in enumerate(cues):
        args += ["-i", str(sounds[cue["sound"]])]
        gain = min(1.5, max(0.0, float(cue["gain"])))
        filters.append(f"[{n + 1}:a]aresample=48000,volume={gain},adelay={int(float(cue['at']) * 1000)}:all=1,"
                       f"aformat=channel_layouts=stereo[s{n}]")
        labels.append(f"[s{n}]")
    if speech:
        args += ["-i", str(speech[0])]
        filters.append(f"[{len(cues) + 1}:a]aresample=48000,loudnorm=I=-16:TP=-2:LRA=11,aresample=48000,"
                       f"adelay={int(speech[1] * 1000)}:all=1,aformat=channel_layouts=stereo[voice]")
        labels.append("[voice]")
    effects = f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0"
    if music:
        args += ["-stream_loop", "-1", "-i", str(music[0])]
        fade = min(1.5, duration / 4)
        filters += [f"{effects},asplit[fx][key]",
                    f"[{len(cues) + (2 if speech else 1)}:a]aresample=48000,atrim=0:{duration},volume={music[1]},"
                    f"afade=t=out:st={duration - fade}:d={fade},aformat=channel_layouts=stereo[m]",
                    "[m][key]sidechaincompress=threshold=0.02:ratio=5:attack=8:release=280[bed]",
                    "[fx][bed]amix=inputs=2:duration=first:normalize=0[a]"]
    else:
        filters.append(f"{effects}[a]")
    mixed = out / "mix.wav"
    _run([*args, "-filter_complex", ";".join(filters), "-map", "[a]", "-c:a", "pcm_f32le", str(mixed)], "The sound could not be mixed")

    gain = 0.0
    if music or speech:
        # Only a bed or a voice has a loudness worth matching; a few taps on silence would be pushed far too loud.
        report = _run([ffmpeg, "-hide_banner", "-nostats", "-i", str(mixed), "-af", "ebur128", "-f", "null", "-"], "The sound could not be measured")
        loudness = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", report)[-1])
        if loudness > -60:
            gain = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, TARGET_LUFS - loudness))
    track = out / "track.wav"
    _run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mixed), "-af", f"volume={gain:.2f}dB,alimiter=limit=0.7:level=disabled",
          "-ar", "48000", str(track)], "The sound could not be levelled")
    return track


def encode(frame_dir: Path, fps: int, duration: float, cues: list[dict], sounds: dict[str, Path],
           music: tuple[Path, float] | None = None, ffmpeg: str = "ffmpeg", speech: tuple[Path, float] | None = None) -> bytes:
    """Always writes an audio track: some networks reject a video that has none."""
    track = _mix(frame_dir, duration, cues, sounds, music, ffmpeg, speech)
    target = frame_dir / "out.mp4"
    _run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "%05d.jpg"), "-i", str(track),
          "-map", "0:v", "-map", "1:a",
          "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
          "-c:a", "aac", "-b:a", "160k", "-t", f"{duration}", "-movflags", "+faststart", str(target)], "The video could not be encoded")
    return target.read_bytes()


def problems(frame_dir: Path, video: Path, width: int, height: int, fps: int, duration: float, audible: bool,
             ffmpeg: str = "ffmpeg") -> list[str]:
    """What a viewer would notice in the finished file; the caller refuses the video when any is found."""
    import hashlib
    import re
    import statistics

    found = []
    frames = sorted(frame_dir.glob("[0-9]*.jpg"))
    first = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(frames[0]), "-vf", "scale=64:64,format=gray", "-f", "rawvideo", "-"],
                           capture_output=True, timeout=60)
    if first.returncode != 0 or len(first.stdout) != 64 * 64:
        raise RuntimeError("The first frame could not be read.")
    if statistics.pstdev(first.stdout) < FLAT_SPREAD:
        found.append("it opens on an empty picture")

    longest = run = 1
    last = None
    for frame in frames:
        digest = hashlib.sha256(frame.read_bytes()).digest()
        run = run + 1 if digest == last else 1
        longest, last = max(longest, run), digest
    if longest / fps > FROZEN_SECONDS:
        found.append(f"the picture stands still for {longest / fps:.1f} seconds")

    report = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(video), "-map", "0:a", "-af", "volumedetect", "-f", "null", "-"],
                            capture_output=True, text=True, timeout=60).stderr
    peak = re.search(r"max_volume: (-?[\d.]+|-inf) dB", report)
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", report)
    if not length or f"{width}x{height}" not in report or not peak:
        found.append("the file is incomplete")
        return found
    hours, minutes, seconds = length.groups()
    if abs(int(hours) * 3600 + int(minutes) * 60 + float(seconds) - duration) > 0.2:
        found.append("it has the wrong length")
    if audible and float(peak.group(1)) < SILENT_DB:
        found.append("its sound is silent")
    return found


@app.function(image=image, cpu=CPU, memory=8192, timeout=600, max_containers=MAX_CONTAINERS, scaledown_window=30)
def render(job: dict) -> bytes:
    fps, duration = int(job["fps"]), float(job["duration"])
    count = round(duration * fps)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        clips = _clip_frames(job["clips"], job["width"], job["height"], fps, duration, out)
        html = job["html"].replace("<head>", f"<head><script>window.__clips={json.dumps(clips)}</script>", 1)
        music = (_music_file(job["music"], out), job["music_gain"]) if job["music"] else None
        speech = None
        if job["speech"]:
            spoken = out / "speech"
            _download(job["speech"], spoken, "The voice")
            speech = (spoken, job["speech_at"])
        with ThreadPoolExecutor(WORKERS) as pool:
            shots = [pool.submit(_shoot, html, job["width"], job["height"], fps, list(range(w, count, WORKERS)), out)
                     for w in range(WORKERS)]
            drawn = [s.result() for s in shots]
        cues = drawn[0][:MAX_CUES] if job["sound"] else []
        video = encode(out, fps, duration, cues, _sound_files(cues, out), music, speech=speech)
        found = problems(out, out / "out.mp4", job["width"], job["height"], fps, duration, bool(cues or music or speech))
        if found:
            raise RuntimeError(f"The finished video did not pass our check: {', and '.join(found)}.")
        return video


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
        music: str | None = Field(default=None, pattern=r"^[a-z0-9-]{2,60}$")
        music_gain: float = Field(default=0.45, ge=0, le=1)
        # A voice-over, or the sound of the filmed clip.
        speech: str | None = Field(default=None, max_length=2000)
        speech_at: float = Field(default=0, ge=0, le=MAX_SECONDS)
        clips: list[str] = Field(default_factory=list, max_length=5)

    class Cover(BaseModel):
        url: str = Field(max_length=2000)
        at: float = Field(ge=0, le=60)

    class Clip(BaseModel):
        url: str = Field(max_length=2000)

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

    @api.post("/cover", dependencies=[Depends(key)])
    def cover(job: Cover):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                _download(job.url, Path(tmp) / "video", "The video")
                data = still(Path(tmp) / "video", job.at, Path(tmp) / "cover.jpg")
            except (ValueError, RuntimeError) as e:
                raise HTTPException(422, str(e)[:400]) from e
        return Response(data, media_type="image/jpeg")

    @api.post("/clip", dependencies=[Depends(key)])
    def clip(job: Clip):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                _download(job.url, Path(tmp) / "clip", "The clip")
                return facts(Path(tmp) / "clip")
            except (ValueError, RuntimeError) as e:
                raise HTTPException(422, str(e)[:400]) from e

    @api.post("/sound", dependencies=[Depends(key)])
    def sound(job: Clip):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                _download(job.url, Path(tmp) / "clip", "The clip")
                data = sound_of(Path(tmp) / "clip", Path(tmp) / "sound.mp3")
            except (ValueError, RuntimeError) as e:
                raise HTTPException(422, str(e)[:400]) from e
        return Response(data, media_type="audio/mpeg")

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
