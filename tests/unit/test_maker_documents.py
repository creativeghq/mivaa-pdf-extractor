"""A certificate reaches only the products it covers, and a text is published only with printed figures."""

import importlib.util
import sys
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


md = _load("maker_documents_under_test", "app/services/knowledge/maker_documents.py")
TODAY = date(2027, 1, 2)


def cert(**over):
    return {"standard": "CE marking", "number": None, "issuer": None, "scope": None, "valid_from": None, "valid_until": None,
            "covers_all": False, "covers": [], "max_thickness_mm": None, "page": 1, **over}


def product(pid, body, use=None, thickness=None):
    return {"id": pid, "name": pid, "metadata": {"body_type": body, "application": use, "thickness_mm": thickness}}


def test_only_certificates_and_guides_are_collected():
    base = "https://maker.example/uploads/"
    links = [(base + n, "") for n in ("CE_EN_2025.pdf", "FLOOR_SCORE.pdf", "Garantia-Ingles.pdf", "General-Catalogue-2026.pdf", "Moon-series.pdf")]
    links += [(base + "a.jpg", "certificate"), (base + "CE_EN_2025.pdf", "again")]
    assert [u.rsplit("/", 1)[-1] for u in md.wanted_files(links)] == ["CE_EN_2025.pdf", "FLOOR_SCORE.pdf", "Garantia-Ingles.pdf"]


def test_an_ended_certificate_is_never_used():
    got = md.checked_certificates([cert(number="EPD-002", valid_until="2025-01-27"), cert(number="EPD-003", valid_until="2028-06-13")], "EPD-002 EPD-003", today=TODAY)
    assert [c["number"] for c in got["usable"]] == ["EPD-003"] and [c["number"] for c in got["expired"]] == ["EPD-002"]


def test_a_number_the_file_does_not_print_is_refused():
    got = md.checked_certificates([cert(number="SCS-FS-06089")], "Registration # SCS-FS-06088", today=TODAY)
    assert not got["usable"] and got["refused"]


def test_a_scan_needs_two_readings_that_agree():
    first = [cert(number="No.GEO.001"), cert(number="No.GEO.002")]
    got = md.checked_certificates(first, None, [cert(number="GEO.001".join(["No.", ""])), cert(number="No.GEO.009")], today=TODAY)
    assert [c["number"] for c in got["usable"]] == ["GEO.001"]


def test_coverage_follows_material_use_and_thickness():
    wall, floor, slab = product("wall", "white body", "Wall"), product("floor", "red body", "floor"), product("slab", "porcelain", "both", 6)
    thick = product("thick", ["porcelain"], "both", 20)
    everything = [wall, floor, slab, thick]
    assert md.covered(cert(covers=["white body", "red body"], use="walls"), everything) == ["wall"]
    assert md.covered(cert(covers=["red body"], use="floors"), everything) == ["floor"]
    assert md.covered(cert(covers=["porcelain"], use="any", max_thickness_mm=7.5), everything) == ["slab"]
    assert md.covered(cert(covers=["porcelain"], use="any"), [product("glazed", "glazed porcelain")]) == []
    assert md.covered(cert(covers=["red body"], use="walls"), [product("unknown use", "red body")]) == []
    assert md.covered(cert(covers_all=True), everything) == ["wall", "floor", "slab", "thick"]
    assert md.covered(cert(), everything) == []


def test_the_same_mark_is_not_added_twice():
    assert md.family("Ceramics of Italy mark") == md.family("Ceramics of Italy")
    held = {"a": [{"standard": "CE marking", "certificate_number": "GEO.001"}]}
    assert md.new_rows(cert(standard="CE (EN 14411)"), ["a"], held) == []
    assert len(md.new_rows(cert(standard="Declaration of Performance", number="GEO.002"), ["a", "b"], held)) == 2
    assert md.new_rows(cert(standard="Declaration of Performance", number="GEO.002"), ["a", "b"], held) == []


def test_figures_must_be_printed():
    printed = "Breaking strength > 1300 N, water absorption 0,1 %, joint 2 mm"
    assert md.unprinted("1,300 N and 0.1% with a 2 mm joint", printed) == []
    assert md.unprinted("12000 revolutions", printed) == ["12000"]


def test_the_body_is_read_from_the_page():
    assert md.printed_body("Alba Porcelain | Porcelánico") == "porcelain"
    assert md.printed_body("Pasta Blanca · Porcelain") == ["porcelain", "white body"]
    assert md.printed_body("Sena · GLAZED PORCELAIN 60x120") == "glazed porcelain"
    assert md.printed_body("Alba 60x120") is None


def test_a_guide_printed_in_two_languages_is_published_once_in_english():
    files = [{"answer": {"language": lang, "kind": kind, "knowledge_markdown": text}} for lang, kind, text in
             (("Spanish", "warranty", "x"), ("English", "warranty", "x"), ("Spanish", "care", "x"), ("Spanish", "certificate", None))]
    got = {(r["answer"]["language"], r["answer"]["kind"]): repeated for r, repeated in md.in_one_language(files)}
    assert got == {("English", "warranty"): False, ("Spanish", "warranty"): True, ("Spanish", "care"): False, ("Spanish", "certificate"): False}


def test_one_certificate_in_two_languages_is_one_row():
    held = {}
    dates = {"valid_from": "2025-06-14", "valid_until": "2028-06-13"}
    assert len(md.new_rows(cert(standard="ISO 14001:2015", number="10696691", **dates), ["a"], held)) == 1
    assert md.new_rows(cert(standard="ISO 14001:2015", number="10696681", **dates), ["a"], held) == []


def test_a_general_page_is_not_tied_to_the_series_it_mentions():
    assert md.only_about("Slip resistance classes", ["Loft"]) == []
    assert md.only_about("Royal PVD care", ["Royal", "Baku"]) == ["Royal"]
    assert len(md.only_about("Test values by series", [f"S{i}" for i in range(12)])) == 12


def test_a_file_read_before_still_reaches_a_series_added_later():
    run = md.Settler(None, {"id": "d", "workspace_id": "w"}, None, None, apply=False)
    run.maker, run.maker_id = {"name": "Geotiles"}, "m"
    run.products = [product("new", "porcelain")]
    run.certificates, run.attached = {}, {"guide": {"old"}}
    run.published = [{"id": "guide", "metadata": {"source_document_id": "file", "for_all_products": True}}]
    mark = {"certificates": [cert(covers=["porcelain"], use="any"), cert(standard="FloorScore", covers_all=True, valid_until="2020-01-01")]}
    run.reuse("file", mark, "site")
    assert len(run.certificates["new"]) == 1 and run.ended == {"floorscore"}
    assert "new" in run.attached["guide"]


def test_a_numbered_certificate_replaces_only_our_own_unnumbered_mention():
    ours = {"id": "1", "product_id": "p", "standard": "CE marking (EN 14411)", "certificate_number": None, "document_id": None, "notes": "Source: catalogue, page 9"}
    typed = {**ours, "id": "2", "notes": "Seen on the box"}
    other = {**ours, "id": "3", "standard": "ISO 9001"}
    rows = [{"product_id": "p", "standard": "CE, Declaration of Performance", "certificate_number": "G1"}]
    assert [h["id"] for h in md.superseded(rows, {"p": [ours, typed, other]})] == ["1"]
    assert md.superseded([{**rows[0], "certificate_number": None}], {"p": [ours]}) == []


def test_floor_certificate_reaches_porcelain_unless_it_is_for_walls():
    floors = cert(covers=["porcelain"], use="floors")
    assert md.covered(floors, [product("open", "porcelain"), product("wall", "porcelain", "Wall")]) == ["open"]


def test_a_certificate_behind_a_redirect_link_is_found():
    link = "https://maker.com/link.php?link=https%3A%2F%2Fcdn.net%2Ffiles%2FCertificate_ISO9001.pdf&code=7e"
    assert md.wanted_files([(link, "")]) == ["https://cdn.net/files/Certificate_ISO9001.pdf"]
    assert md.wanted_files([(link.replace("Certificate_ISO9001", "CAT_GENERAL"), "")]) == []
    assert md.wanted_files([(link.replace("Certificate_ISO9001", "GlobalEPD_EN_17160"), "")])
