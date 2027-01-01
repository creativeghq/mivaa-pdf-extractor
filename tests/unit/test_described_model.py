"""A piece made from a description reaches a room only after it was measured and judged clean."""

import asyncio
import base64
import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "app/services/generation/described_model.py"
_spec = importlib.util.spec_from_file_location("described_model_under_test", _SRC)
dm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dm
_spec.loader.exec_module(dm)

SIZE = {"width": 800.0, "depth": 300.0, "height": 2000.0}
CLEAN = {"right_object": True, "missing_parts": [], "wrong_colour_or_material": [], "visible_faults": [], "show_to_customer": True, "fixes": []}
WRITTEN = {"can_make": True, "why_not": "", "label": "White Bookcase", "generic": True, "parts": ["shelf"], "main_hex": "#FFFFFF", "script": 'a = box(1,1,1) | mat("paint", color="#ffffff")'}


def built(**measured):
    return {"log": "ok", "glb": base64.b64encode(b"glTF").decode(), "views": {k: "" for k in "abcd"},
            "measured": {"width_m": 0.8, "depth_m": 0.3, "height_m": 2.0, "triangles": 500, "open_parts": 0, **measured}}


def run(written=None, verdicts=(CLEAN,), pieces=None):
    verdicts, pieces, builds, judged = iter(verdicts), iter(pieces or [built()] * 3), [], []

    async def ask(task, *_):
        if task == "described_model_write":
            return {**WRITTEN, **(written or {})}
        judged.append(task)
        return next(verdicts)

    async def build(script):
        builds.append(script)
        return next(pieces)

    made = asyncio.run(dm.make("a white bookcase", SIZE, None, writer_prompt="w", judge_prompt="j", ask=ask, build=build))
    return made, len(builds), len(judged)


def test_a_clean_piece_is_made():
    made, builds, judged = run()
    assert (made.status, made.glb, made.main_hex, builds, judged) == ("made", b"glTF", "#ffffff", 1, 1)


def test_a_refusal_builds_nothing_and_says_why():
    made, builds, _ = run({"can_make": False, "why_not": "Too soft."})
    assert (made.status, made.reason, builds) == ("refused", "Too soft.", 0)


def test_a_piece_with_a_listed_fault_never_passes_even_when_the_judge_would_show_it():
    made, builds, _ = run(verdicts=[{**CLEAN, "visible_faults": ["a hole in the side"]}] * 3)
    assert (made.status, made.glb, builds) == ("failed", None, dm.MAX_TRIES)


def test_a_wrong_size_is_sent_back_before_anyone_judges_it():
    made, builds, judged = run(pieces=[built(height_m=1.2), built()])
    assert (made.status, builds, judged) == ("made", 2, 1)
    assert "height" in made.tries[0]["problems"][0]


def test_a_script_cannot_read_files_or_paint_a_look_that_the_file_loses():
    for bad in ('load("x.glb")', 'a = box(1,1,1) | mat("m", texture="../x.png")', 'a = box(1,1,1) | mat("m", shader="wood")', 'a = box(1,1,1) | mat("marble")'):
        assert dm.script_problem(bad), bad
    assert dm.script_problem('# load(x)\na = box(1,1,1) | unwrap() | mat("timber", color="#ffffff", texture="oak.jpg")') is None
