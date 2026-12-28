"""A PDF the upload accepted is never refused by a later step."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "app"


def _assigned(relative: str, target: str) -> list:
    """Every value assigned to `target` in the file."""
    out = []
    for node in ast.walk(ast.parse((ROOT / relative).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == target:
            out.append(node.value)
        elif isinstance(node, ast.AnnAssign) and ast.unparse(node.target) == target:
            out.append(node.value)
    return out


def test_the_shared_limit_is_what_upload_accepts():
    (shared,) = _assigned("utils/ssrf_guard.py", "MAX_PDF_BYTES")
    (field,) = _assigned("config.py", "max_file_size")
    default = next(k.value for k in field.keywords if k.arg == "default")
    assert ast.unparse(default) == ast.unparse(shared)


def test_the_processor_uses_the_shared_limit():
    values = [ast.unparse(v) for v in _assigned("services/pdf/pdf_processor.py", "self.max_file_size")]
    assert values == ["MAX_PDF_BYTES"]
