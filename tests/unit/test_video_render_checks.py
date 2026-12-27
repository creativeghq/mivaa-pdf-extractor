"""The renderer refuses a finished video with a fault a viewer would notice; the platform refunds a refused one."""

import importlib.util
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
