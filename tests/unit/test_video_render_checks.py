"""The renderer refuses a finished video with a fault a viewer would notice; the platform refunds a refused one."""

import importlib.util
import re
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "modal_app" / "video_render.py"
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
    real = sys.modules.get("modal")
    sys.modules["modal"] = MagicMock()
    try:
        spec = importlib.util.spec_from_file_location("video_render", SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if real is None:
            del sys.modules["modal"]
        else:
            sys.modules["modal"] = real
    return module


def test_a_video_is_checked_before_it_is_returned():
    body = SOURCE.read_text(encoding="utf-8").split("def render(job", 1)[1].split("\n@app.function", 1)[0]
    assert body.index("encode(") < body.index("problems(") < body.index("raise RuntimeError") < body.index("return video")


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
    renderer.encode(tmp_path, FPS, seconds, [{"at": 0.5, "sound": "beep", "gain": volume}], {"beep": beep}, None, FFMPEG)
    found = renderer.problems(tmp_path, tmp_path / "out.mp4", W, H, FPS, seconds, True, FFMPEG)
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
