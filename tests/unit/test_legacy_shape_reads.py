"""Reads of product / image shapes that no longer exist return None silently — this catches them.

products.metadata is FLAT (no design/commercial/performance/compliance sections) and
document_images.vision_analysis is schema v3. Source-based with comments blanked, because
MIVAA's CI installs pytest only and the app cannot be imported.
"""

import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]

#: Subset of RETIRED_FIELD_NAMES (src/config/retiredFieldNames.ts, platform repo) worth guarding here.
RETIRED = {
    "material_type": "material", "manufacturer": "factory_name", "surface_finish": "finish",
    "finish_type": "finish", "surface_pattern": "pattern", "patterns": "pattern",
    "available_colors": "color", "primary_color": "color", "applications": "application",
    "product_code": "mpn", "surface_texture": "texture", "body_material": "material",
    "origin_country": "country_of_origin",
}

#: Shrink-only. "path:key" -> why this read of a section is legitimate.
SECTION_READS_ALLOWED = {
    "app/api/pdf_processing/stage_4_products.py:design": "freshly extracted metadata, before it is flattened",
    "app/services/integrations/product_identity_service.py:commercial": "fallback after the flat sku_codes/vision_variants",
    "app/services/metadata/metadata_shape.py:compliance": "the normaliser that folds the legacy section away",
    "app/services/search/material_visual_search_service.py:visual_analysis": "placeholder DB fallback path",
    "app/services/search/rag_service.py:design": "fallback after the flat metadata.collection",
}

_HOLDER = r"\b(?:attributes|metadata|meta|md|attrs)\.get\(\s*[\"']"
_RETIRED_READ = re.compile(_HOLDER + r"(?P<key>" + "|".join(RETIRED) + r")[\"']")
_SECTION_READ = re.compile(_HOLDER + r"(?P<key>design|commercial|performance|compliance|visual_analysis)[\"']")
_WINDOW = 4


def _blank_comments():
    spec = importlib.util.spec_from_file_location("comment_budget", _ROOT / "scripts" / "comment_budget.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.blank_comments


_BLANK = _blank_comments()
_SOURCES = {
    p.relative_to(_ROOT).as_posix(): _BLANK(p.read_text(encoding="utf-8"))
    for p in (_ROOT / "app").rglob("*.py")
}


def test_no_retired_product_key_is_read_without_its_canonical_key():
    hits = []
    for path, src in _SOURCES.items():
        lines = src.split("\n")
        for i, line in enumerate(lines):
            m = _RETIRED_READ.search(line)
            if not m:
                continue
            around = "\n".join(lines[max(0, i - _WINDOW): i + _WINDOW + 1]).replace(m.group(0), "")
            if not re.search(r"\b" + RETIRED[m["key"]] + r"\b", around):
                hits.append(f"{path}:{i + 1}: {line.strip()[:140]}")
    assert hits == []


def test_no_product_metadata_section_is_read_that_no_product_carries():
    hits = [
        f"{path}:{i + 1}: {line.strip()[:140]}"
        for path, src in _SOURCES.items()
        for i, line in enumerate(src.split("\n"))
        if (m := _SECTION_READ.search(line)) and f"{path}:{m['key']}" not in SECTION_READS_ALLOWED
    ]
    assert hits == []


def test_every_allowed_section_read_still_exists():
    stale = [
        entry for entry in SECTION_READS_ALLOWED
        if not re.search(_HOLDER + entry.rsplit(":", 1)[1] + r"[\"']", _SOURCES.get(entry.rsplit(":", 1)[0], ""))
    ]
    assert stale == []
