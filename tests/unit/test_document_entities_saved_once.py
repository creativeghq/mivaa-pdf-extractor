"""A restarted ingestion finds its certificates again and must not store them a second time."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]


class Table:
    def __init__(self, rows):
        self.rows, self.new, self.where = rows, None, {}

    def select(self, *_):
        return self

    def limit(self, *_):
        return self

    def eq(self, key, value):
        self.where[key] = value
        return self

    def insert(self, row):
        self.new = {**row, "id": str(len(self.rows))}
        return self

    def execute(self):
        if self.new:
            self.rows.append(self.new)
            return SimpleNamespace(data=[self.new])
        return SimpleNamespace(data=[r for r in self.rows if all(r[k] == v for k, v in self.where.items())])


def test_saving_twice_returns_the_same_ids(monkeypatch):
    for name, attrs in {"supabase": {"Client": object}, "app": {}, "app.config": {"get_settings": lambda: None}}.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("document_entity_service_under_test", _ROOT / "app/services/discovery/document_entity_service.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    rows = []
    db = SimpleNamespace(client=SimpleNamespace(table=lambda _: Table(rows)))
    service = module.DocumentEntityService(db)
    found = [SimpleNamespace(entity_type="certificate", name=n, description=None, page_range=[], content=None, metadata=None,
                             factory_name=None, factory_group=None, manufacturer=None) for n in ("CCC", "UKCA")]
    first = asyncio.run(service.save_entities(found, "doc", "ws"))
    assert asyncio.run(service.save_entities(found, "doc", "ws")) == first and len(rows) == 2
