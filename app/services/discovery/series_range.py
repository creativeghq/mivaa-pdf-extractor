"""What one series is sold in, as rows: each colour in each size and finish, its decors, its special pieces.

A model reads the series' own pages into rows; code keeps a row only when its colour and its size are
printed together on one page, and drops what belongs to another series. Nothing is written over a
table a loader prepared by hand.
"""

from __future__ import annotations

import html
import json
import logging
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.services.discovery.series_reconcile import colours_of_others, fold, normalize_text, one_slip, own_pages, sizes_in

logger = logging.getLogger(__name__)

TASK = "series_range"
EXTRACTOR = "series-range"
BATCH_CHARS = 4000
TOGETHER_LINES = 12
MAX_TOKENS = 8000
DOTS = {"•", "·", "●", "∙", "■", "✓", "✔", "x", "X"}
FACTS = ("finish", "slip", "thickness_mm", "code")
PIECE_TYPES = ("Step", "Corner Step", "Skirting", "Mosaic", "Edge Piece", "Other")
SPECIAL_WORDS = re.compile(
    r"decor|mosai|malla|skirting|rodapi|battiscopa|plinth|pelda[nñ]|\bsteps?\b|gradino|zocalo|bullnose|listel|cenefa|moldura|hexa|modula", re.I)
THICKNESS_WORDS = re.compile(r"thick|spessore|espesor|[eé]paisseur|st[aä]rke|slab|lastra", re.I)
ALL_COLOURS = re.compile(r"all (the )?colou?rs|tutti i colori|todos los colores|toutes les couleurs|allen farben", re.I)

_TEXT = {"type": ["string", "null"]}
OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["rows"],
    "properties": {"rows": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["kind", "name", "piece_type", "colour", "size", "finish", "thickness_mm", "slip", "code"],
        "properties": {
            "kind": {"type": "string", "enum": ["item", "decor", "piece"]},
            "name": _TEXT, "piece_type": {"anyOf": [{"type": "string", "enum": list(PIECE_TYPES)}, {"type": "null"}]},
            "colour": _TEXT, "size": _TEXT, "finish": _TEXT,
            "thickness_mm": {"type": ["number", "null"]}, "slip": _TEXT, "code": _TEXT,
        }}}},
}


def page_lines(text: str) -> List[str]:
    """One printed line or table row per entry, without markup."""
    text = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", normalize_text(text or ""))
    text = re.sub(r"\s*\$?\s*\\+times\s*\$?\s*|×", "x", text)
    text = html.unescape(re.sub(r"<[^>]+>", "\n", re.sub(r"</tr>", "\n", text)))
    return [" ".join(line.split()) for line in text.split("\n") if line.strip()]


def _has(name: str, line: str) -> bool:
    return bool(re.search(r"\b" + re.escape(_tight(name)) + r"\b", _tight(line)))


def _tight(text: str) -> str:
    """"5 x 5" and "5x5" are one word."""
    return re.sub(r"(?<=\d)\s*x\s*(?=\d)", "x", fold(text))


def _other_series(line: str, name: str, others: Sequence[str]) -> bool:
    if _has(name, line) or " " not in name and any(one_slip(w, fold(name)) for w in line.split()):
        return False
    return any(_has(o, line) for o in others)


def verify_rows(rows: Iterable[Dict[str, Any]], pages: Dict[int, str], name: str, others: Sequence[str] = ()) -> Dict[str, Any]:
    """The rows the pages print, each with its page, and the ones refused with the reason."""
    others = [o for o in others if fold(o) != fold(name) and len(fold(o)) > 2 and not SPECIAL_WORDS.search(o)]
    lines = {pg: page_lines(t) for pg, t in pages.items()}
    folded = {pg: [fold(line) for line in ls] for pg, ls in lines.items()}
    sizes = {pg: [sizes_in(line) for line in ls] for pg, ls in lines.items()}
    kept: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()

    def place(row: Dict[str, Any], size: Optional[str]) -> Tuple[List[int], str]:
        colour = fold(row.get("colour") or "")
        label = fold(row.get("name") or "")
        why, on = "size not printed", []
        for pg, per_line in sizes.items():
            label_at = [i for i, line in enumerate(folded[pg]) if label and _has(label, line) and not _other_series(line, name, others)]
            at = [i for i, found in enumerate(per_line) if size in found] if size else label_at
            if not at:
                continue
            if row["kind"] != "item" and not label_at:
                why = "name not printed beside this series"
                continue
            if not colour:
                on.append(pg)
                continue
            if colour == "all":
                if any(ALL_COLOURS.search(line) for line in folded[pg]):
                    on.append(pg)
                why = "the page does not say all colours"
                continue
            spots = [i for i, line in enumerate(folded[pg]) if _has(colour, line) and not _other_series(line, name, others)]
            if any(abs(i - j) <= TOGETHER_LINES for i in at for j in spots):
                on.append(pg)
            why = "colour and size are not printed together"
        return on, why

    for raw in rows or []:
        row = {k: (v.strip() or None) if isinstance(v, str) else v for k, v in raw.items()}
        found = sorted(sizes_in(row.get("size") or ""))
        if row.get("kind") not in ("item", "decor", "piece") or not found and (row["kind"] == "item" or row.get("size")):
            refused.append({**row, "why": "no size"})
            continue
        if row["kind"] == "item" and not row.get("colour") or row["kind"] != "item" and not row.get("name"):
            refused.append({**row, "why": "no colour" if row["kind"] == "item" else "no name"})
            continue
        if row["kind"] == "item":
            # «Calma Blanco» is Blanco of Calma; a colour that only shares a series' name («Cotto») is a colour.
            said = [v for v in (row.get("name"), row["colour"] if " " in row["colour"] else None) if v]
            if any(_other_series(fold(v), name, others) for v in said):
                refused.append({**row, "why": "another series"})
                continue
            row["name"] = None
        on, why = place(row, found[0] if found else None)
        if not on:
            refused.append({**row, "why": why})
            continue
        # A series stands on several pages: the one that prints most of the row is its page.
        pg = max(on, key=lambda p: sum(_printed(row, k, folded[p]) for k in FACTS))
        for key in FACTS:
            if not _printed(row, key, folded[pg]):
                row[key] = None
        row["colour"] = _without_name(row.get("colour"), row.get("name"))
        row["size"] = re.sub(r"\s*cm\b.*", "", (row["size"] or "").replace("×", "x").replace(",", "."), flags=re.I).replace(" ", "").rstrip("rRpP") or None
        row["page"] = pg
        key = (row["kind"], fold(row.get("name")), fold(row.get("colour")), found[0] if found else None, fold(row.get("finish")), fold(row.get("slip")), row.get("thickness_mm"), row.get("code"))
        if key not in seen:
            seen.add(key)
            kept.append({**row, "size_key": found[0] if found else None})
    return {"rows": [r for r in kept if not any(_vaguer(r, other) for other in kept)], "refused": refused}


def _printed(row: Dict[str, Any], key: str, lines: Sequence[str]) -> bool:
    value, text = row.get(key), "\n".join(lines)
    if value is None:
        return False
    if key != "thickness_mm":
        return fold(value) in text
    # "3 mm" beside a tile is its joint; a thickness that small is named as one.
    return (value >= 5 or bool(THICKNESS_WORDS.search(text))) and bool(
        re.search(r"(?<![\d.,])" + re.escape(f"{value:g}").replace(r"\.", "[.,]") + r"\s*mm", text))


def _without_name(colour: Optional[str], name: Optional[str]) -> Optional[str]:
    """The colour of "Victorian Blue", when Victorian is the decor, is Blue."""
    if not colour or not name or not fold(colour).startswith(fold(name) + " "):
        return colour
    return colour[len(name):].strip()


def _vaguer(row: Dict[str, Any], other: Dict[str, Any]) -> bool:
    """The same article as `other`, saying less about it."""
    if row is other or any(fold(row.get(k)) != fold(other.get(k)) for k in ("kind", "name", "colour")):
        return False
    if row.get("size_key") not in (None, other.get("size_key")):
        return False
    facts = ("size_key", *FACTS)
    return all(row.get(k) in (None, other.get(k)) for k in facts) and any(other.get(k) is not None and row.get(k) is None for k in facts)


def grid_rows(tables: Iterable[Dict[str, Any]], colours: Sequence[str]) -> List[Dict[str, Any]]:
    """Rows of a printed grid: sizes down the side, colours across, a dot where it is made. No model."""
    wanted = [fold(c) for c in colours]
    out: List[Dict[str, Any]] = []
    for t in tables:
        headers = t.get("headers") or []
        at = {i: str(h).strip() for i, h in enumerate(headers) if any(one_slip(fold(str(h)), c) for c in wanted)}
        if not at:
            continue
        for r in (t.get("table_data") or {}).get("rows") or []:
            first = str(r[0]) if r else ""
            found = sizes_in(first)
            if len(found) != 1 or len(r) != len(headers):
                continue
            for i, colour in at.items():
                if str(r[i]).strip() in DOTS:
                    out.append({"kind": "item", "name": None, "piece_type": None, "colour": colour, "size": first.split("·")[0],
                                "finish": None, "thickness_mm": None, "slip": None, "code": None})
    return out


HEADERS = {
    "item": ["Item code", "Colour", "Size (cm)", "Finish", "Thickness (mm)", "Slip rating", "Catalogue page"],
    "decor": ["Item code", "Decor", "Colour", "Size (cm)", "Finish", "Thickness (mm)", "Slip rating", "Catalogue page"],
    "piece": ["Item code", "Type", "Piece", "Colour", "Size (cm)", "Finish", "Slip rating", "Catalogue page"],
}
TITLES = {"item": "Colours, sizes and item codes", "decor": "Decors and reliefs", "piece": "Steps, skirting and mosaics"}
KINDS = {"item": "items", "decor": "decors", "piece": "pieces"}


def build_tables(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """product_tables payloads. A short code, or one shared by several rows, is a price group: never stored."""
    colours_of: Dict[str, Set[str]] = defaultdict(set)
    for r in rows:
        if r.get("code"):
            colours_of[r["code"]].add(f"{fold(r.get('colour'))}|{fold(r.get('name'))}|{r['size']}")
    out = []
    for kind, headers in HEADERS.items():
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        cells = []
        for r in mine:
            own = r.get("code") if r.get("code") and len(colours_of[r["code"]]) == 1 and re.fullmatch(r"(?=.*\d)[A-Z0-9]{5,}", r["code"]) else None
            value = {"Item code": own, "Colour": "All colours" if fold(r.get("colour")) == "all" else r.get("colour"),
                     "Size (cm)": r["size"], "Finish": r.get("finish"), "Thickness (mm)": r.get("thickness_mm"), "Slip rating": r.get("slip"),
                     "Decor": r.get("name"), "Piece": r.get("name"), "Type": r.get("piece_type") or "Other", "Catalogue page": r["page"]}
            cell = [value[h] for h in headers]
            if cell not in cells:
                cells.append(cell)
        out.append({"page_number": mine[0]["page"], "headers": headers, "table_type": "comparison", "confidence": 0.9, "extractor": EXTRACTOR,
                    "table_data": {"headers": headers, "rows": cells, "num_cols": len(headers), "num_rows": len(cells)},
                    "metadata": {"title": TITLES[kind], "kind": KINDS[kind], "set_by": TASK,
                                 "source": "Read from the series' own catalogue pages; every row was found printed there. No prices."}})
    return out


def prepared_kinds(tables: Iterable[Dict[str, Any]]) -> Set[str]:
    """Which parts of the range a loader already prepared, and this step must leave alone."""
    out: Set[str] = set()
    for t in tables:
        meta = t.get("metadata") or {}
        if t.get("extractor") in ("paddleocr-vl", EXTRACTOR) or not meta.get("title"):
            continue
        heads = [str(h).strip().lower() for h in t.get("headers") or []]
        if meta.get("kind"):
            out.add(meta["kind"])
        elif "decor" in heads:
            out.add("decors")
        elif "piece" in heads:
            out.add("pieces")
        elif "colour" in heads and any(h.startswith("size") for h in heads):
            out.add("items")
    return out


def headed_pages(pages: Dict[int, str], name: str, page_range: Iterable[Any]) -> Dict[int, str]:
    """Pages of its range headed by the series' name: its own, however many other series they list to match."""
    title = fold(re.sub(r"\s*\d+\s*x\s*\d+\s*$", "", name, flags=re.I))
    near = {n + d for n in page_range if isinstance(n, int) for d in (0, 1)}
    return {pg: pages[pg] for pg in sorted(near) if fold((page_lines(pages.get(pg, "")) or [""])[0]) == title}


def batches(pages: Dict[int, str]) -> List[Dict[int, str]]:
    out: List[Dict[int, str]] = []
    used = BATCH_CHARS + 1
    for pg, text in sorted(pages.items()):
        if used + len(text) > BATCH_CHARS:
            out.append({})
            used = 0
        out[-1][pg] = text[:BATCH_CHARS]
        used += len(text)
    return out


async def read_rows(product: Dict[str, Any], pages: Dict[int, str], *, prompt: str, model: str, job_id: Optional[str],
                    user_id: Optional[str], workspace_id: Optional[str]) -> List[Dict[str, Any]]:
    from app.services.core.claude_tool_call import call_with_schema
    from app.services.utilities.prompt_registry import render
    meta = product.get("metadata") or {}
    known = {"colours": meta.get("color"), "decors": meta.get("decorative_variant"), "sizes": meta.get("available_sizes")}
    rows: List[Dict[str, Any]] = []
    for batch in batches(pages):
        source = "\n\n".join(f"[page {pg}]\n" + "\n".join(page_lines(t)) for pg, t in batch.items())
        result = await call_with_schema(
            task=TASK, model=model, max_tokens=MAX_TOKENS, job_id=job_id, user_id=user_id, workspace_id=workspace_id, product_id=product["id"],
            messages=[{"role": "user", "content": render(prompt, series=product["name"], known=json.dumps(known, ensure_ascii=False), source=source)}],
            output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        rows += result.data.get("rows") or []
    return rows


async def build_range(supabase: Any, document_id: str, *, apply: bool = True, job_id: Optional[str] = None,
                      user_id: Optional[str] = None, product_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One document's products. Only a product still missing a part of its range costs a model call."""
    from app.services.core.claude_models import SONNET
    from app.services.discovery.series_facts import _all
    from app.services.utilities.prompt_registry import load_prompt
    db = getattr(supabase, "client", supabase)
    pages = {r["page_number"]: "\n".join(e.get("text_content") or "" for e in (r.get("layout_elements") or []))
             for r in _all(lambda: db.table("document_layout_analysis").select("page_number, layout_elements")
                           .eq("document_id", document_id).order("page_number"), 40)}
    products = _all(lambda: db.table("products").select("id, name, workspace_id, metadata").eq("source_document_id", document_id).order("id"))
    names = sorted({p["name"] for p in products})
    summary: Dict[str, Any] = {"products": 0, "asked": 0, "tables": 0, "rows": 0, "refused": 0, "failed": [], "per_product": []}
    prompt: Optional[str] = None
    for p in products:
        if product_ids is not None and p["id"] not in product_ids:
            continue
        summary["products"] += 1
        try:
            meta = p.get("metadata") or {}
            tables = db.table("product_tables").select("id, headers, table_data, extractor, metadata").eq("product_id", p["id"]).execute().data or []
            have = prepared_kinds(tables)
            own = {**own_pages(pages, p["name"], names, meta.get("page_range") or [], colours_of_others(products, p["name"])), **headed_pages(pages, p["name"], meta.get("page_range") or [])}
            if not own or ("items" in have and ("decors" in have or not SPECIAL_WORDS.search("\n".join(own.values())))):
                continue
            prompt = prompt or await load_prompt("extraction", TASK, stage="quality")
            summary["asked"] += 1
            checked = verify_rows(await read_rows(p, own, prompt=prompt, model=SONNET, job_id=job_id, user_id=user_id, workspace_id=p.get("workspace_id")),
                                  own, p["name"], names)
            if "pieces" in have:  # some makers print mosaics among their decors
                for r in checked["rows"]:
                    if r["piece_type"] == "Mosaic":
                        r["kind"] = "decor"
            rows = [r for r in checked["rows"] if KINDS[r["kind"]] not in have]
            if "items" not in have and not any(r["kind"] == "item" for r in rows):
                first = min(own)
                rows += [{**r, "page": first} for r in grid_rows([t for t in tables if t.get("extractor") == "paddleocr-vl"], meta.get("color") or [])]
            built = build_tables(rows)
            summary["rows"] += len(rows)
            summary["refused"] += len(checked["refused"])
            summary["tables"] += len(built)
            summary["per_product"].append({"product": p["name"], "rows": rows, "refused": checked["refused"]})
            if apply and built:
                db.table("product_tables").delete().eq("product_id", p["id"]).eq("extractor", EXTRACTOR).execute()
                db.table("product_tables").insert([{"product_id": p["id"], **t} for t in built]).execute()
        except Exception as e:
            logger.warning(f"series_range failed for {p['name']}: {e}")
            summary["failed"].append(f"{p['name']}: {type(e).__name__}: {str(e)[:160]}")
    return summary
