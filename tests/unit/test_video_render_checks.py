"""The renderer refuses a finished video with a fault a viewer would notice; the platform refunds a refused one."""

import importlib.util
import re
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "video_engine" / "engine.py"
W, H, FPS = 320, 400, 12


def _ffmpeg() -> str | None:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = _ffmpeg()


@pytest.fixture(scope="module")
def renderer():
    spec = importlib.util.spec_from_file_location("video_engine_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


JOB = {"html": "<head></head>", "width": W, "height": H, "fps": FPS, "duration": 4, "sound": False, "music": None, "music_gain": 0.4, "speech": None, "speech_at": 0, "clips": []}


def _film(path: Path, source: str) -> Path:
    joiner = ":" if "=" in source else "="
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", f"{source}{joiner}s={W}x{H}:r={FPS}", "-t", "4", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_the_next_engine_draws_what_the_first_one_got_wrong(renderer, tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("a script error")

    engines = {"crash": broken, "blank": lambda j, c, f, out: (_film(out / "p.mp4", "color=c=0x2B2B27"), [], ["a", "b"]), "good": lambda j, c, f, out: (_film(out / "p.mp4", "testsrc2"), [], ["a", "b"])}
    monkeypatch.setattr(renderer, "ENGINES", engines)
    for n, first in enumerate(("crash", "blank")):
        (tmp_path / str(n)).mkdir()
        done = renderer.make(JOB, (first, "good"), tmp_path / str(n), FFMPEG)
        assert done["engine"] == "good"
        assert first in done["note"]
        assert done["video"][4:8] == b"ftyp"
    (tmp_path / "last").mkdir()
    with pytest.raises(RuntimeError, match="empty picture"):
        renderer.make(JOB, ("blank",), tmp_path / "last", FFMPEG)


def test_bloodmotion_stops_on_a_page_error_and_reads_only_its_own_folder(renderer):
    source = SOURCE.read_text(encoding="utf-8")
    assert '"--strict"' in source.split("def _blood(", 1)[1]
    assert '"BM_INSIDE": str(film)' in source
    ours = "https://bgbavxtjlbvgplozizxu.supabase.co/a.jpg https://cdn.jsdelivr.net/x"
    assert renderer.outside_hosts(ours) == set()
    assert renderer.outside_hosts(f'{ours} "http://169.254.169.254/latest" https:\\/\\/evil.example\\/x') == {"169.254.169.254", "evil.example"}


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
@pytest.mark.parametrize(("source", "volume", "expected"), [
    ("testsrc2", 0.5, []),
    ("color=c=0x2B2B27", 0.5, ["empty picture", "stands still"]),
    ("testsrc2", 0.0, ["silent"]),
])
def test_each_fault_is_named(renderer, tmp_path, source, volume, expected):
    seconds = 4
    joiner = ":" if "=" in source else "="
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", f"{source}{joiner}s={W}x{H}:r={FPS}", "-t", str(seconds),
                    "-start_number", "0", str(tmp_path / "%05d.jpg")], check=True)
    beep = tmp_path / "beep.wav"
    with wave.open(str(beep), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(b"".join(struct.pack("<h", 12000 if n // 50 % 2 else -12000) for n in range(24000)))
    track = renderer._mix(tmp_path, seconds, [{"at": 0.5, "sound": "beep", "gain": volume}], {"beep": beep}, None, FFMPEG)
    video = renderer.join(renderer.encode(tmp_path, FPS, tmp_path / "picture.mp4", FFMPEG), track, tmp_path / "out.mp4", FFMPEG)
    found = renderer.problems(video, renderer._shown_in(tmp_path), W, H, seconds, True, FFMPEG)
    assert len(found) == len(expected)
    for fault, words in zip(found, expected, strict=True):
        assert words in fault


def _level(path: Path, start: float, length: float) -> float:
    report = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-ss", str(start), "-t", str(length), "-i", str(path), "-af",
                             "lowpass=f=300,lowpass=f=300,volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.search(r"mean_volume: (-?[\d.]+) dB", report).group(1))


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
@pytest.mark.parametrize("source_gain", [0.05, 0.9])
def test_the_music_reaches_the_target_level_and_dips_under_an_effect(renderer, tmp_path, source_gain):
    bed, tap = tmp_path / "bed.wav", tmp_path / "tap.wav"
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=150:r=48000:d=8", "-af", f"volume={source_gain * 8}", str(bed)], check=True)
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=4000:r=48000:d=0.4", "-af", "volume=3", str(tap)], check=True)
    track = renderer._mix(tmp_path, 8.0, [{"at": 4.0, "sound": "tap", "gain": 1}], {"tap": tap}, (bed, 0.45), FFMPEG)
    report = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(track), "-af", "ebur128=peak=true", "-f", "null", "-"],
                            capture_output=True, text=True).stderr
    assert float(re.findall(r"I:\s+(-?[\d.]+) LUFS", report)[-1]) == pytest.approx(renderer.TARGET_LUFS, abs=1.0)
    # AAC adds up to 1.6 dB on top of this, and the file must stay under -1.
    assert float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", report)[-1]) < -2.6
    assert _level(track, 4.1, 0.25) < _level(track, 2.0, 1.0) - 3


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_a_cover_is_a_picture_even_past_the_end(renderer, tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r={FPS}:d=2", str(video)], check=True, timeout=60)
    first, late = (renderer.still(video, at, tmp_path / f"{at}.jpg", FFMPEG) for at in (0.5, 30))
    assert first[:2] == late[:2] == b"\xff\xd8"
    assert first != late


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_the_music_dips_under_a_voice_that_starts_where_it_should(renderer, tmp_path):
    bed, voice = tmp_path / "bed.wav", tmp_path / "voice.wav"
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=150:r=48000:d=8", "-af", "volume=3", str(bed)], check=True)
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=4000:r=44100:d=3", str(voice)], check=True)
    track = renderer._mix(tmp_path, 8.0, [], {}, (bed, 0.45), FFMPEG, (voice, 3.0))
    assert _level(track, 4.0, 1.0) < _level(track, 1.0, 1.0) - 3
    assert _level(track, 6.6, 0.5) > _level(track, 4.0, 1.0) + 3


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_a_clip_says_how_long_it_is_and_whether_it_has_sound(renderer, tmp_path):
    clip = tmp_path / "c.mp4"
    subprocess.run([FFMPEG, "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r={FPS}:d=3", "-f", "lavfi", "-i", "sine=d=3", str(clip)], check=True, timeout=60)
    found = renderer.facts(clip, FFMPEG)
    assert found["seconds"] == pytest.approx(3, abs=0.15)
    assert found["sound"] is True
    assert found["hdr"] is None
    assert len(renderer.sound_of(clip, tmp_path / "s.mp3", FFMPEG)) > 10_000
    with pytest.raises(RuntimeError):
        renderer.facts(Path(__file__), FFMPEG)


def test_only_our_own_files_are_downloaded(renderer, tmp_path):
    with pytest.raises(ValueError):
        renderer._download("https://example.com/v.mp4", tmp_path / "v", "The video")


def _middle(path: Path, matrix: str) -> list[int]:
    """The colour in the middle of a picture, for a reader that expects `matrix`."""
    return list(subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-i", str(path), "-frames:v", "1", "-vf",
                                f"crop=2:2,zscale=min={matrix}:m=gbr:r=pc,format=gbrp,format=rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout[:3])


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
@pytest.mark.parametrize("colour", [(200, 60, 40), (40, 160, 60), (40, 80, 200), (200, 160, 120)])
@pytest.mark.parametrize("kind", ["hd", "untagged", "small", "hdr"])
def test_a_clip_keeps_its_colours(renderer, tmp_path, monkeypatch, colour, kind):
    clip = tmp_path / "c.mp4"
    size, matrix = ("320x180", "smpte170m") if kind == "small" else ("1280x720", "bt709")
    tags = [] if kind in ("untagged", "small") else ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    change, codec = f"zscale=min=gbr:m={matrix}:r=tv,format=yuv420p", ["-c:v", "libx264", "-crf", "8"]
    if kind == "hdr":
        change = "zscale=min=gbr:pin=bt709:tin=bt709:p=bt2020:t=arib-std-b67:m=bt2020nc:r=tv:npl=100,format=yuv420p10le"
        codec, tags = ["-c:v", "libx265", "-x265-params", "log-level=error"], ["-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67"]
    subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", f"color=0x{bytes(colour).hex()}:s={size}:r={FPS}:d=0.3,format=gbrp",
                    "-vf", change, *codec, *tags, str(clip)], check=True)
    monkeypatch.setattr(renderer, "_download", lambda url, target, what: shutil.copy(clip, target))
    made = renderer._clip_frames(["a"], W, H, FPS, 1, tmp_path, FFMPEG)["a"]
    assert made["count"] >= 3
    shown = _middle(tmp_path / "clip0" / "1.jpg", "smpte170m")
    if kind == "hdr":
        # Tone mapping darkens; what must hold is the balance between the three colours.
        found = renderer.facts(clip, FFMPEG)
        straight = renderer._clip_filter(found, W, H, FPS).replace("m=smpte170m:r=pc,format=yuvj420p", "m=gbr:r=pc,format=gbrp")
        subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-i", str(clip), "-vf", straight, "-frames:v", "1", str(tmp_path / "r.png")], check=True)
        colour = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-i", str(tmp_path / "r.png"), "-vf", "crop=2:2,format=rgb24", "-f", "rawvideo", "-"],
                                capture_output=True, check=True).stdout[:3]
    assert shown == pytest.approx(list(colour), abs=4)


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_the_backup_engine_sets_a_keyframe_every_two_seconds(renderer, tmp_path):
    subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r={FPS}:d=5", "-start_number", "0", str(tmp_path / "%05d.jpg")], check=True)
    video = renderer.encode(tmp_path, FPS, tmp_path / "v.mp4", FFMPEG)
    said = subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-skip_frame", "nokey", "-i", str(video), "-vf", "showinfo", "-f", "null", "-"], capture_output=True, text=True).stderr
    times = [float(at) for at in re.findall(r"pts_time:([\d.]+)", said)]
    assert len(times) >= 3
    assert max(b - a for a, b in zip(times, times[1:], strict=False)) <= 2


@pytest.mark.parametrize("duration", [2, 3, 3.5, 9.5, 11, 15, 30])
def test_a_film_with_a_clip_is_drawn_in_pieces_that_cover_it_once(renderer, duration):
    parts = renderer.pieces(duration, True)
    assert parts[0][0] == 0 and parts[-1][1] == duration
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:], strict=False))
    assert all(1 <= end - start < renderer.PIECE_SECONDS + 1 for start, end in parts)
    assert renderer.pieces(duration, False) == [(0, duration)]
