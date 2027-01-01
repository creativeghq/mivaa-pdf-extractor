"""An approved document is handed to the website once it is embedded; a refusal leaves it queued."""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load("document_embed_run_under_test", "app/services/embeddings/document_embed_run.py")


class Table:
    def __init__(self, db, name):
        self.db, self.name = db, name

    def __getattr__(self, _):
        return lambda *a, **k: self

    def update(self, row):
        self.db.written.append((self.name, row))
        return self

    def execute(self):
        return SimpleNamespace(data=self.db.rows.get(self.name, []))


class Db:
    def __init__(self, rows):
        self.rows, self.written = rows, []

    def table(self, name):
        return Table(self, name)


def test_a_document_without_a_range_is_not_handed_over():
    db = Db({"product_tables": []})
    assert asyncio.run(run.hand_over_to_website(db, "d")) == "no range to hand over" and not db.written


def test_a_refused_start_leaves_the_document_queued_and_keeps_its_metadata(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    db = Db({"product_tables": [{"id": 1}], "documents": {"metadata": {"kept": 1}}, "background_agents": [{"id": "a"}]})
    assert asyncio.run(run.hand_over_to_website(db, "d")).startswith("queued: ")
    (table, row), = db.written
    assert table == "documents" and row["metadata"]["kept"] == 1 and row["metadata"]["website_handover_at"]
