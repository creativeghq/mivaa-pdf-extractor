"""A PDF the upload accepted is never refused by a later step."""

import ast
from pathlib import Path

from app.config import Settings
from app.utils.ssrf_guard import MAX_PDF_BYTES

PROCESSOR = Path(__file__).resolve().parents[2] / "app/services/pdf/pdf_processor.py"


def test_the_shared_limit_is_what_upload_accepts():
    assert Settings.model_fields["max_file_size"].default == MAX_PDF_BYTES


def test_the_processor_uses_the_shared_limit():
    values = [
        ast.unparse(node.value)
        for node in ast.walk(ast.parse(PROCESSOR.read_text(encoding="utf-8")))
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self.max_file_size"
    ]
    assert values == ["MAX_PDF_BYTES"]
