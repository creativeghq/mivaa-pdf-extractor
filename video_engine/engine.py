"""Turns one HTML scene (`window.__scene.seek(t)`) into an MP4. The same code runs on our server and on Modal."""

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

# Pinned: a new version is taken only after every template was compared again.
BLOODMOTION_VERSION = "0.5.0"
BLOODMOTION = os.environ.get("BLOODMOTION", "/opt/bloodmotion/bloodmotion/bloodmotion")
BLOODMOTION_SECONDS = 270
# Every clip picture stays in memory, about 8 MB each, until the process ends; the server allows 1.8 GB.
PIECE_SECONDS = 3


def _download(url: str, target: Path, what: str) -> None:
    """Streams one of our own public files to disk, refusing anything stored elsewhere or too large."""
    if not url.startswith(STORAGE_PREFIX):
        raise ValueError(f"{what} must be stored on the platform.")
    import httpx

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
        done = subprocess.run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", *args, "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out)],
                              capture_output=True, text=True, timeout=60)
        if done.returncode == 0 and out.exists() and out.stat().st_size:
            return out.read_bytes()
    raise RuntimeError(f"The picture could not be taken: {done.stderr[-200:]}")


def facts(source: Path, ffmpeg: str = "ffmpeg") -> dict:
    """How long a clip is, whether it has sound, and whether a phone filmed it in HDR."""
    # Without an output ffmpeg always exits with an error, after printing what the file holds.
    report = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-protocol_whitelist", "file", "-i", str(source)], capture_output=True, text=True, timeout=60).stderr
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", report)
    if not length or "Video:" not in report:
        raise RuntimeError("The clip could not be read.")
    hours, minutes, seconds = length.groups()
    matrix = re.search(r"Video:.*?\b(bt709|smpte170m|bt470bg|bt2020nc|gbr)\b", report)
    size = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", report)
    # A clip that does not name its colours is read as players do: HD is bt709, smaller is smpte170m.
    hdr = next((curve for curve in ("arib-std-b67", "smpte2084") if curve in report), None)
    usual = "bt2020nc" if hdr else "bt709" if size and min(map(int, size.groups())) >= 720 else "smpte170m"
    return {"seconds": int(hours) * 3600 + int(minutes) * 60 + float(seconds), "sound": "Audio:" in report, "hdr": hdr,
            "matrix": matrix.group(1) if matrix else usual}


def sound_of(source: Path, out: Path, ffmpeg: str = "ffmpeg") -> bytes:
    """A clip's own sound as MP3, which the speech reader and the browser both take."""
    if not facts(source, ffmpeg)["sound"]:
        raise RuntimeError("The clip has no sound.")
    _run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(source), "-vn", "-t", str(MAX_SECONDS),
          "-ar", "48000", "-b:a", "160k", str(out)], "The sound could not be read")
    return out.read_bytes()


def _clip_filter(found: dict, width: int, height: int, fps: int) -> str:
    """Covers the output with the clip, in the colours a JPEG is read in (smpte170m); ffmpeg's own `scale` leaves those of the clip."""
    resize = (f"fps={fps},zscale=w='ceil(max({width},iw*{height}/ih)/2)*2':h='ceil(max({height},ih*{width}/iw)/2)*2':f=bicubic:min={found['matrix']}")
    if not found["hdr"]:
        return f"{resize}:m=smpte170m:r=pc,format=yuvj420p"
    # An HDR picture shown as it is looks grey on every network. Resized first: converting every pixel of a 4K clip takes twice as long.
    return (f"{resize}:pin=bt2020:tin={found['hdr']},zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=smpte170m:r=pc,format=yuvj420p")


def _clip_frames(urls: list[str], width: int, height: int, fps: int, duration: float, out: Path, ffmpeg: str = "ffmpeg") -> dict[str, dict]:
    """Neither engine reads MP4 here, so each clip becomes numbered JPEGs at the output rate."""
    clips = {}
    for n, url in enumerate(urls):
        folder = out / f"clip{n}"
        folder.mkdir()
        source = folder / "source"
        _download(url, source, "A clip")
        done = subprocess.run(
            [ffmpeg, "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(source), "-t", f"{duration}",
             "-vf", _clip_filter(facts(source, ffmpeg), width, height, fps), "-q:v", "2", str(folder / "%d.jpg")],
            capture_output=True, text=True, timeout=180)
        count = len(list(folder.glob("*.jpg")))
        if done.returncode != 0 or not count:
            raise RuntimeError(f"A clip could not be read: {done.stderr[-200:]}")
        clips[url] = {"base": f"clip{n}/", "count": count, "fps": fps}
    return clips


def _shoot(html: str, width: int, height: int, fps: int, frames: list[int], film: Path, out: Path) -> list[dict]:
    from urllib.parse import urlparse

    from playwright.sync_api import sync_playwright

    failed: list[str] = []

    def route(r):
        url = urlparse(r.request.url)
        if url.hostname == CLIP_HOST:
            clip, frame = url.path.strip("/").split("/")
            r.fulfill(path=film / f"clip{int(clip)}" / f"{int(frame.removesuffix('.jpg'))}.jpg", content_type="image/jpeg")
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
    args = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-t", f"{duration}", "-i", "anullsrc=r=48000:cl=stereo"]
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
        report = _run([ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-i", str(mixed), "-af", "ebur128", "-f", "null", "-"], "The sound could not be measured")
        loudness = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", report)[-1])
        if loudness > -60:
            gain = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, TARGET_LUFS - loudness))
    track = out / "track.wav"
    _run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(mixed), "-af", f"volume={gain:.2f}dB,alimiter=limit=0.7:level=disabled",
          "-ar", "48000", str(track)], "The sound could not be levelled")
    return track


def join(picture: Path, track: Path, out: Path, ffmpeg: str = "ffmpeg") -> Path:
    """Puts the sound under a finished picture without touching the picture."""
    _run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(picture), "-i", str(track), "-map", "0:v", "-map", "1:a",
          "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)], "The sound could not be added")
    return out


def encode(frame_dir: Path, fps: int, out: Path, ffmpeg: str = "ffmpeg") -> Path:
    _run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "%05d.jpg"),
          "-vf", "scale=in_range=pc:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
          # Social networks ask for a keyframe every two seconds; x264 alone leaves up to eight.
          "-g", str(fps * 2),
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
          str(out)], "The video could not be encoded")
    return out


def _longest_still(shown: list[str], duration: float) -> float:
    """The longest time in which the picture is exactly the same; `shown` names the picture at each of its evenly spaced moments."""
    longest = run = 1
    for before, now in zip(shown, shown[1:], strict=False):
        run = run + 1 if now == before else 1
        longest = max(longest, run)
    return longest * duration / len(shown)


def problems(video: Path, shown: list[str], width: int, height: int, duration: float, audible: bool, ffmpeg: str = "ffmpeg") -> list[str]:
    """What a viewer would notice in the finished file; the caller refuses the video when any is found."""
    import statistics

    found = []
    first = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(video), "-frames:v", "1", "-vf", "scale=64:64,format=gray", "-f", "rawvideo", "-"],
                           capture_output=True, timeout=60)
    if first.returncode != 0 or len(first.stdout) != 64 * 64:
        raise RuntimeError("The first frame could not be read.")
    if statistics.pstdev(first.stdout) < FLAT_SPREAD:
        found.append("it opens on an empty picture")

    still_for = _longest_still(shown, duration)
    if still_for > FROZEN_SECONDS:
        found.append(f"the picture stands still for {still_for:.1f} seconds")

    report = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-i", str(video), "-map", "0:a", "-af", "volumedetect", "-f", "null", "-"],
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


# The picture, the sounds the scene asks for, and a name for what it shows at evenly spaced moments.
Drawn = tuple[Path, list[dict], list[str]]
MOMENTS_PER_SECOND = 4


def _with_clips(html: str, clips: dict[str, dict], host: str = "") -> str:
    shown = {url: {**c, "base": f"{host}{c['base']}"} for url, c in clips.items()}
    return html.replace("<head>", f"<head><script>window.__clips={json.dumps(shown)}</script>", 1)


def _shown_in(frames: Path) -> list[str]:
    return [hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(frames.glob("[0-9]*.jpg"))]


def _chrome(job: dict, clips: dict[str, dict], film: Path, out: Path) -> Drawn:
    count = round(job["duration"] * job["fps"])
    html = _with_clips(job["html"], {url: {**c, "base": c["base"].removeprefix("clip")} for url, c in clips.items()}, f"https://{CLIP_HOST}/")
    frames = out / "frames"
    frames.mkdir()
    with ThreadPoolExecutor(WORKERS) as pool:
        shots = [pool.submit(_shoot, html, job["width"], job["height"], job["fps"], list(range(w, count, WORKERS)), film, frames) for w in range(WORKERS)]
        drawn = [s.result() for s in shots]
    return encode(frames, job["fps"], out / "chrome.mp4"), drawn[0], _shown_in(frames)


def outside_hosts(html: str) -> set[str]:
    return set(re.findall(r"https?:\\?/\\?/([^/\"'`\\\s)<>?#]+)", html)) - ALLOWED_HOSTS - {"www.w3.org"}


def _blood_run(args: list[str], film: Path, env: dict[str, str]) -> str:
    """Runs bloodmotion so that the page reads its own folder and the web only, and stops every process it started when it is late."""
    keep = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR") if k in os.environ}
    home = film.parent / "home"
    home.mkdir(exist_ok=True)
    run = subprocess.Popen([BLOODMOTION, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True,
                           env={**keep, "HOME": str(home), "BM_INSIDE": str(film), **env})
    try:
        said, _ = run.communicate(timeout=BLOODMOTION_SECONDS)
    except subprocess.TimeoutExpired as e:
        os.killpg(run.pid, signal.SIGKILL)
        run.communicate()
        raise RuntimeError(f"bloodmotion took longer than {BLOODMOTION_SECONDS} seconds.") from e
    if run.returncode != 0:
        why = [line for line in said.splitlines() if line.startswith("not supported")] or [said[-400:]]
        raise RuntimeError(f"bloodmotion: {'; '.join(why)[:400]}")
    return said


def pieces(duration: float, filmed: bool) -> list[tuple[float, float]]:
    """The stretches a film is drawn in, one process each: a film with a clip in it would not fit in memory whole."""
    if not filmed or duration <= PIECE_SECONDS:
        return [(0, duration)]
    count = math.ceil(duration / PIECE_SECONDS)
    # A last piece under one second joins the one before it.
    count -= 1 if duration - (count - 1) * PIECE_SECONDS < 1 else 0
    return [(n * PIECE_SECONDS, duration if n == count - 1 else (n + 1) * PIECE_SECONDS) for n in range(count)]


def _blood(job: dict, clips: dict[str, dict], film: Path, out: Path) -> Drawn:
    if "data-composition-id" not in job["html"]:
        raise RuntimeError("This page was not made for bloodmotion.")
    if strange := outside_hosts(job["html"]):
        raise RuntimeError(f"The page names a file outside our storage: {sorted(strange)[0][:80]}")
    page = film / "index.html"
    page.write_text(_with_clips(job["html"], clips), encoding="utf-8")
    # Mesa draws 3D about twice as fast as the driver that bloodmotion brings along.
    env = {"BM_GL_FROM": "system"} if job.get("three") else {}
    moments = [f"{n / MOMENTS_PER_SECOND:g}" for n in range(int(job["duration"] * MOMENTS_PER_SECOND))]
    tell = "if (!window.__told) { window.__told = 1; console.log('cues:' + JSON.stringify(window.__scene.cues)) }"
    said = _blood_run([str(page), "--at", ",".join(moments), "--dry", "--eval", tell], film, env)
    cues = re.search(r"cues:(\[.*\])", said)
    shown = re.findall(r"shows (\w+)", said)
    if not cues or len(shown) != len(moments):
        raise RuntimeError(f"bloodmotion did not say what the scene shows and sounds like: {said[-300:].strip()}")
    parts = pieces(job["duration"], bool(clips))
    files = [out / f"blood{n}.mp4" for n in range(len(parts))]
    for file, (start, end) in zip(files, parts, strict=True):
        span = ["--start", f"{start:g}", "--end", f"{end:g}"] if len(parts) > 1 else []
        # --strict: without it a page with an error still ends as a video, and as a success.
        _blood_run(["render", str(film), "-o", str(file), "--fps", str(job["fps"]), "--quality", "high", "--strict", "--no-cache", *span], film, env)
    picture = files[0]
    if len(parts) > 1:
        names = out / "pieces.txt"
        names.write_text("".join(f"file '{f.name}'\n" for f in files), encoding="utf-8")
        picture = out / "blood.mp4"
        _run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-i", str(names), "-c", "copy", str(picture)], "The pieces could not be joined")
    return picture, json.loads(cues.group(1)), shown


ENGINES = {"bloodmotion": _blood, "chrome": _chrome}


def make(job: dict, engines: tuple[str, ...], tmp: Path, ffmpeg: str = "ffmpeg") -> dict:
    """The finished video, drawn by the first engine whose result passes our check, and why an earlier one did not."""
    fps, duration = int(job["fps"]), float(job["duration"])
    job = {**job, "fps": fps, "duration": duration}
    film = tmp / "film"
    film.mkdir()
    clips = _clip_frames(job["clips"], job["width"], job["height"], fps, duration, film, ffmpeg)
    music = (_music_file(job["music"], tmp), job["music_gain"]) if job["music"] else None
    speech = None
    if job["speech"]:
        spoken = tmp / "speech"
        _download(job["speech"], spoken, "The voice")
        speech = (spoken, job["speech_at"])
    note = None
    for engine in engines:
        out = tmp / engine
        out.mkdir()
        try:
            picture, cues, shown = ENGINES[engine](job, clips, film, out)
            cues = cues[:MAX_CUES] if job["sound"] else []
            track = _mix(out, duration, cues, _sound_files(cues, out), music, ffmpeg, speech)
            video = join(picture, track, out / "out.mp4", ffmpeg)
            found = problems(video, shown, job["width"], job["height"], duration, bool(cues or music or speech), ffmpeg)
            if found:
                raise RuntimeError(f"The finished video did not pass our check: {', and '.join(found)}.")
            return {"video": video.read_bytes(), "engine": engine, "note": note}
        except Exception as e:  # noqa: BLE001
            if engine == engines[-1]:
                raise
            note = f"{engine}: {e}"[:400]
            shutil.rmtree(out, ignore_errors=True)
    raise ValueError("No engine was asked for.")
