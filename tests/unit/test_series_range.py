"""A series' rows are kept only where its pages print them; Keros, Ceramica Euro and a dot grid are the cases."""

import importlib.util
import sys
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


for _pkg in ("app", "app.services", "app.services.discovery"):
    sys.modules.setdefault(_pkg, types.ModuleType(_pkg))
sys.modules["app.services.discovery"].series_reconcile = _load("app.services.discovery.series_reconcile", "app/services/discovery/series_reconcile.py")
sr = _load("series_range_under_test", "app/services/discovery/series_range.py")

BONN = {34: "BONN\nBonn Gris\n60x120 cm · C2\n60x120 cm · Antislip · C3\nM176\nPeldaño Extrusionado Bonn Gris 33x120 cm · Antislip",
        92: "BRESCIA\nModula Brescia Taupe\nMODULA | 44x66 cm\nPeldaño Extrusionado\nPortobello Verde\n33x33 cm"}
NAMES = ["Bonn", "Brescia", "Portobello"]


def row(kind, size, colour=None, name=None, **more):
    return {"kind": kind, "name": name, "piece_type": None, "colour": colour, "size": size, "finish": None, "thickness_mm": None,
            "slip": None, "code": None, **more}


def test_a_row_stays_only_when_its_colour_and_size_are_printed_together():
    got = sr.verify_rows([row("item", "60x120", "Gris", slip="C2"), row("item", "60x120", "Gris", slip="R13"), row("item", "90x90", "Gris"),
                          row("item", "60x120", "Azul"), row("piece", "33x120", "Gris", "Peldaño Extrusionado")], {34: BONN[34]}, "Bonn", NAMES)
    assert [(r["kind"], r["size"], r["slip"], r["page"]) for r in got["rows"]] == [
        ("item", "60x120", "C2", 34), ("piece", "33x120", None, 34)]
    assert [r["why"] for r in got["refused"]] == ["size not printed", "colour and size are not printed together"]


def test_a_colour_printed_for_another_series_on_the_page_is_refused_and_a_decor_name_is_kept():
    got = sr.verify_rows([row("decor", "44x66", "Taupe", "Modula"), row("piece", "33x33", "Verde", "Peldaño Extrusionado")], {92: BONN[92]}, "Brescia", NAMES)
    assert [r["name"] for r in got["rows"]] == ["Modula"] and len(got["refused"]) == 1


def test_all_colours_needs_the_page_to_say_so():
    page = "ELYSIUM COLLECTION\nAvailable in all colors\nSTEP *\n33x120x3 13\"x48\""
    assert sr.verify_rows([row("piece", "33x120", "all", "Step")], {41: page}, "Elysium")["rows"]
    assert not sr.verify_rows([row("piece", "33x120", "all", "Step")], {41: page.replace("Available in all colors", "")}, "Elysium")["rows"]


def test_a_printed_dot_grid_gives_items_without_a_model():
    table = {"headers": ["Size", "Gris", "Beige"], "table_data": {"rows": [["60x120", "●", ""], ["90x90", "●", "●"]]}}
    assert [(r["size"], r["colour"]) for r in sr.grid_rows([table], ["gris", "beige"])] == [("60x120", "Gris"), ("90x90", "Gris"), ("90x90", "Beige")]


def test_tables_carry_their_kind_and_a_shared_or_short_code_is_never_stored():
    rows = [{**row("item", "60x120", c, code=code), "page": 34} for c, code in (("Gris", "80049"), ("Beige", "80049"), ("Acero", "80050"), ("Azul", "M176"))]
    table = sr.build_tables(rows)[0]
    assert table["metadata"]["kind"] == "items" and [r[0] for r in table["table_data"]["rows"]] == [None, None, "80050", None]
    assert "M176" not in str(table) and "80049" not in str(table)


def test_a_part_prepared_by_hand_is_left_alone():
    by_hand = {"extractor": "cereuro-prep", "headers": ["Item code", "Colour", "Size (cm)"], "metadata": {"title": "Items"}}
    assert sr.prepared_kinds([by_hand, {**by_hand, "extractor": sr.EXTRACTOR}]) == {"items"}
    assert sr.prepared_kinds([{**by_hand, "extractor": sr.EXTRACTOR}, {**by_hand, "extractor": "paddleocr-vl"}]) == set()


def test_a_joint_width_is_not_a_thickness_and_a_vaguer_twin_is_dropped():
    page = "bronx\n33x33 cm\n3 mm\nBronx Cuero"
    got = sr.verify_rows([row("item", "33x33", "Cuero", thickness_mm=3), row("item", "33x33", "Cuero", code="bronx")], {154: page}, "Bronx")["rows"]
    assert len(got) == 1 and got[0]["thickness_mm"] is None and got[0]["code"] == "bronx"


def test_a_misprinted_series_name_still_owns_its_step():
    page = "ESPLIEGO\nPeldaño Extrusionado Espiego Beige 33x120 cm"
    got = sr.verify_rows([row("piece", "33x120", "Beige", "Peldaño Extrusionado")], {28: page}, "Espliego", ["Espliego", "Peldaño Extrusionado"])
    assert len(got["rows"]) == 1


def test_a_step_captioned_alone_a_spaced_size_and_a_set_without_one_size_are_kept():
    page = "NEW YORK\nPeldaño Extrusionado\nNew York Beige\n33x33 cm\nMosaico 5 $ \\times $5 su Rete\n30x30\nModula New York Beige"
    got = sr.verify_rows([row("piece", "33x33", "Beige", "Peldaño Extrusionado"), row("piece", "30x30", None, "Mosaico 5x5 su Rete"),
                          row("decor", None, "Beige", "Modula")], {5: page}, "New York", ["New York", "Peldaño Extrusionado"])
    assert [(r["name"], r["size"]) for r in got["rows"]] == [("Peldaño Extrusionado", "33x33"), ("Mosaico 5x5 su Rete", "30x30"), ("Modula", None)]


def test_the_page_printing_most_of_a_row_is_its_page_and_a_decor_name_leaves_the_colour():
    pages = {33: "Bonn Gris\n60x120 cm", 34: BONN[34], 35: "Bonn Alba Blue\n60x120 cm"}
    got = sr.verify_rows([row("item", "60x120", "Gris", finish="Antislip", slip="C3"), row("decor", "60x120", "Alba Blue", "Alba")], pages, "Bonn", NAMES)["rows"]
    assert (got[0]["page"], got[0]["finish"], got[0]["slip"]) == (34, "Antislip", "C3") and got[1]["colour"] == "Blue"


def test_an_item_carries_no_name_and_one_named_after_another_series_is_refused():
    got = sr.verify_rows([row("item", "60x120", "Gris", "Bonn Gris"), row("item", "60x120", "Gris", "Brescia")], {34: BONN[34]}, "Bonn", NAMES)
    assert [r["name"] for r in got["rows"]] == [None] and [r["why"] for r in got["refused"]] == ["another series"]


def test_a_page_headed_by_the_series_is_its_own_however_many_others_it_lists():
    pages = {230: "HOME", 231: "PALETTE\nMATCHING FLOOR TILES\nALCHEMY AREA COUNTRY DOCKS", 232: "SPATULA\n30x90"}
    assert list(sr.headed_pages(pages, "PALETTE", [230, 231])) == [231] and list(sr.headed_pages(pages, "SPATULA 30x90", [231])) == [232]


def test_a_colour_naming_another_series_is_refused_and_one_that_only_shares_its_name_stays():
    page = "BOUQUET\nBouquet Cotto\n25x25\nCalma Blanco\n25x25\nZen Menta 7.5x30"
    got = sr.verify_rows([row("item", "25x25", "Calma Blanco"), row("item", "25x25", "Cotto"), row("decor", "7.5x30", "Menta", "Zen")],
                         {1: page}, "Bouquet", ["Bouquet", "Calma", "Cotto", "Zen"])
    assert [r["colour"] for r in got["rows"]] == ["Cotto"] and len(got["refused"]) == 2
