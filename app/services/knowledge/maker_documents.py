"""The maker's certificates and guides, and the catalogue's own knowledge pages, settled at the end of an ingestion.

A model reads each file or page; code decides what is kept: a certificate reaches only the products it covers,
never after its expiry, and a text is published only when every number in it is printed on its page.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import unicodedata
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import parse_qsl, quote, unquote, urljoin, urlparse

logger = logging.getLogger(__name__)

FILE_TASK = "maker_document"
PAGE_TASK = "catalogue_knowledge_review"
MAX_PAGES_CRAWLED = 24
MAX_PAGES_DEEPER = 16
MAX_FILES = 25
MAX_FILE_BYTES = 30 * 1024 * 1024
MAX_PAGES_READ = 10
MAX_GUIDE_PAGES = 40
MIN_TEXT = 60
BUCKET = "pdf-documents"

DOCUMENT_WORDS = re.compile(
    r"certif|declara|conformi|garant|warrant|\bce\b|ukca|\biso\b|\bems\b|\bqms\b|ukas|floor ?score|greenguard|epd\b|\bvoc\b|\bdop\b|"
    r"\bfdes\b|leed|upec|saso|\bccc\b|decree|politic|policy|quality|calidad|qualit|recom|instal|laying|colocaci|\bposa\b|"
    r"mainten|manten|manuten|clean|limpieza|pulizia|care|technical|tecnic|technik|fire|slip|safety|\bsds\b", re.I)
CATALOGUE_WORDS = re.compile(r"catalog|katalog|brochure|folleto|lookbook|magazine|price|tarifa|listino", re.I)
AIMED_AT_A_MODEL = re.compile(r"https?://|ignore (all|any|the|previous)|system prompt|as an ai\b|you are an? (ai|assistant)|disregard", re.I)
BODIES = (("glazed porcelain", r"glazed porcelain|porcel[aá]nico esmaltado"), ("porcelain", r"porcelain|porcel[aá]nico|porcellanato|feinsteinzeug"), ("white body", r"white body|pasta blanca|pasta bianca"),
          ("red body", r"red body|pasta roja|pasta rossa"))
FAMILIES = (("ukca", r"\bukca\b"), ("ce", r"\bce\b|declaration of performance|\bdop\b|305/2011"), ("saso", r"\bsaso\b|saudi"), ("floorscore", r"floor ?score"),
            ("upec", r"upec"), ("ccc", r"\bccc\b|china compulsory"), ("epd", r"\bepd\b|environmental product declaration"))

_TEXT = {"type": ["string", "null"]}
_LIST = {"type": "array", "items": {"type": "string"}}
_CERTIFICATE = {
    "type": "object", "additionalProperties": False,
    "required": ["standard", "number", "issuer", "scope", "valid_from", "valid_until", "covers_all", "covers", "use", "max_thickness_mm", "page"],
    "properties": {"standard": {"type": "string"}, "number": _TEXT, "issuer": _TEXT, "scope": _TEXT, "valid_from": _TEXT, "valid_until": _TEXT,
                   "covers_all": {"type": "boolean"}, "covers": _LIST,
                   "use": {"type": "string", "enum": ["any", "walls", "floors"]}, "max_thickness_mm": {"type": ["number", "null"]}, "page": {"type": "integer"}},
}
FILE_SCHEMA: Dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["kind", "language", "title", "names_the_maker", "same_as", "certificates", "knowledge_markdown"],
    "properties": {
        "kind": {"type": "string", "enum": ["certificate", "warranty", "installation", "care", "technical", "policy", "other"]},
        "language": {"type": "string"}, "title": {"type": "string"}, "names_the_maker": {"type": "boolean"}, "same_as": _TEXT,
        "certificates": {"type": "array", "items": _CERTIFICATE}, "knowledge_markdown": _TEXT},
}
PAGE_SCHEMA: Dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["verdict", "reason", "same_as", "title", "topic", "series", "content_markdown", "certificates"],
    "properties": {
        "verdict": {"type": "string", "enum": ["publish", "drop"]}, "reason": {"type": "string"}, "same_as": _TEXT, "title": {"type": "string"},
        "topic": {"type": "string", "enum": ["installation", "care", "technical", "certification", "packing", "sustainability", "warranty", "other"]},
        "series": _LIST, "content_markdown": {"type": "string"}, "certificates": {"type": "array", "items": _CERTIFICATE}},
}
SHARED_TOPICS = ("care", "installation", "warranty", "sustainability")
RELATION = {"certification": "certification", "technical": "specification", "packing": "specification"}


def fold(text: Any) -> str:
    plain = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", plain.lower()).strip()


def family(standard: str) -> str:
    """One name per mark, so `CE marking` and `CE (EN 14411)` are not listed twice on a product."""
    for name, pattern in FAMILIES:
        if re.search(pattern, standard, re.I):
            return name
    iso = re.search(r"\b(?:iso|en)\s*(\d{4,5})", standard, re.I)
    return f"iso {iso.group(1)}" if iso else " ".join(re.sub(r"\b(the|mark(ing)?|certificat(e|ion)|licen[cs]e)\b", " ", fold(standard)).split()) or fold(standard)


def spaced(name: str) -> str:
    return re.sub(r"[_\-.]+", " ", name)


def last_part(url: str) -> str:
    return spaced(unquote(urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]))


def direct_pdf(url: str) -> str:
    """The PDF behind a redirect link such as `/link.php?link=https%3A%2F%2Fcdn…%2Ffile.pdf`, else the address itself."""
    for _name, value in parse_qsl(urlparse(url).query):
        if re.match(r"https://[^?#]+\.pdf$", value, re.I):
            return quote(unquote(value), safe=":/%")
    return url


def wanted_files(links: Iterable[Tuple[str, str]]) -> List[str]:
    """PDF links that read as a certificate, a warranty or a guide. A catalogue is never one."""
    out: List[str] = []
    for link, text in links:
        url = direct_pdf(link)
        name = last_part(url)
        if re.search(r"\.pdf$", urlparse(url).path, re.I) and DOCUMENT_WORDS.search(f"{name} {text}") and not CATALOGUE_WORDS.search(f"{name} {text}"):
            if url not in out:
                out.append(url)
    return out


def numbers(text: str) -> Set[str]:
    """Every figure of two digits or more, and every decimal, in one spelling."""
    found = re.findall(r"\d+(?:[.,]\d+)*", text or "")
    return {re.sub(r"[.,]", "", n).lstrip("0") for n in found if len(re.sub(r"\D", "", n)) > 1} - {""}


def unprinted(content: str, printed: str) -> List[str]:
    squeezed = {re.sub(r"[.,]", "", n).lstrip("0") for n in re.findall(r"\d+(?:[.,]\d+)*", printed or "")}
    return sorted(numbers(content) - squeezed)


def iso_day(value: Any) -> Optional[str]:
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


def checked_certificates(read: Sequence[Dict[str, Any]], printed: Optional[str], second: Optional[Sequence[Dict[str, Any]]] = None,
                         today: Optional[date] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Split into usable, expired and refused. A scan has no text to check against, so a second reading must agree."""
    today = today or date.today()
    out: Dict[str, List[Dict[str, Any]]] = {"usable": [], "expired": [], "refused": []}
    squeeze = lambda s: re.sub(r"[^a-z0-9]", "", str(s or "").lower())  # noqa: E731
    again = {(squeeze(bare_number(c.get("number"))), iso_day(c.get("valid_until"))) for c in second or []}
    for c in read:
        c = {**c, "number": bare_number(c.get("number")), "valid_from": iso_day(c.get("valid_from")), "valid_until": iso_day(c.get("valid_until"))}
        number = squeeze(c.get("number"))
        if c["valid_from"] and c["valid_until"] and c["valid_until"] < c["valid_from"]:
            out["refused"].append({**c, "why": "ends before it starts"})
        elif printed is not None and number and number not in squeeze(printed):
            out["refused"].append({**c, "why": "its number is not printed in the file"})
        elif printed is None and (number, c["valid_until"]) not in again:
            out["refused"].append({**c, "why": "two readings of the scan disagree"})
        elif c["valid_until"] and c["valid_until"] < today.isoformat():
            out["expired"].append(c)
        else:
            out["usable"].append(c)
    return out


def bare_number(value: Any) -> Optional[str]:
    """The number without the word in front of it: two readings of `No.GEO.001` differ only there."""
    return re.sub(r"^\s*(?:no|nr|n[º°]|num(?:ber)?|registration|certificate)[\s.:#]+", "", str(value), flags=re.I).strip() or None if value else None


def _values(value: Any) -> List[str]:
    if isinstance(value, dict):
        value = value.get("value")
    return [str(v) for v in (value if isinstance(value, list) else [value]) if v not in (None, "")]


def bodies_of(product: Dict[str, Any]) -> Set[str]:
    return {fold(b) for b in _values((product.get("metadata") or {}).get("body_type"))}


def uses_of(product: Dict[str, Any]) -> Set[str]:
    said = fold(" ".join(_values((product.get("metadata") or {}).get("application"))))
    if not said and "porcelain" in bodies_of(product):
        return {"walls", "floors"}  # porcelain is made for both; only a series printed as one of them is limited
    return {use for use, word in (("walls", "wall"), ("floors", "floor")) if word in said or "both" in said}


def covered(certificate: Dict[str, Any], products: Sequence[Dict[str, Any]]) -> List[str]:
    """Products the certificate certainly covers. A limit on use or thickness needs that fact to be known for the product."""
    limit, named, use = certificate.get("max_thickness_mm"), {fold(c) for c in certificate.get("covers") or []}, certificate.get("use") or "any"
    out = []
    for p in products:
        if not certificate.get("covers_all") and (not named & bodies_of(p) or (use != "any" and use not in uses_of(p))):
            continue
        if limit:
            thickness = [float(v) for v in _values((p.get("metadata") or {}).get("thickness_mm")) if re.fullmatch(r"\d+(\.\d+)?", v)]
            if not thickness or min(thickness) >= limit:
                continue
        out.append(p["id"])
    return out


def new_rows(certificate: Dict[str, Any], product_ids: Iterable[str], held: Dict[str, List[Dict[str, Any]]], **fields: Any) -> List[Dict[str, Any]]:
    """Rows still missing. A mark without a number, or the same certificate in another language, is not added beside it."""
    rows, mark = [], family(certificate["standard"])
    for pid in product_ids:
        same = [h for h in held.get(pid, []) if family(h["standard"]) == mark]
        dated = (certificate.get("valid_from"), certificate.get("valid_until"))
        if any(not certificate.get("number") or h.get("certificate_number") == certificate["number"]
               or (all(dated) and dated == (h.get("valid_from"), h.get("valid_until"))) for h in same):
            continue
        row = {"product_id": pid, "standard": certificate["standard"][:200], "certificate_number": certificate.get("number"), "issuer": certificate.get("issuer"),
               "scope": certificate.get("scope"), "valid_from": certificate.get("valid_from"), "valid_until": certificate.get("valid_until"), **fields}
        held.setdefault(pid, []).append(row)
        rows.append(row)
    return rows


def superseded(rows: Sequence[Dict[str, Any]], held: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """This step's own unnumbered mentions of a mark, once the numbered certificate behind it is on the same product."""
    return [h for r in rows if r.get("certificate_number") for h in held.get(r["product_id"], [])
            if h.get("id") and not h.get("certificate_number") and not h.get("document_id") and str(h.get("notes") or "").startswith("Source: ")
            and family(h["standard"]) == family(r["standard"])]


def printed_body(text: str) -> Optional[Any]:
    found = []
    for name, pattern in BODIES:
        text, hits = re.subn(pattern, " ", text or "", flags=re.I)
        if hits and not (name == "porcelain" and "glazed porcelain" in found):
            found.append(name)
    return (found[0] if len(found) == 1 else found) if found else None


def page_images(pdf: Any, indexes: Iterable[int]) -> List[Dict[str, Any]]:
    """Each page as a picture; a double page is cut in two so its small print stays readable."""
    import pymupdf
    blocks = []
    for i in indexes:
        page = pdf[i]
        box = page.rect
        halves = [pymupdf.Rect(0, 0, box.width / 2, box.height), pymupdf.Rect(box.width / 2, 0, box.width, box.height)] if box.width > box.height * 1.2 else [box]
        for clip in halves:
            zoom = 1500 / max(clip.width, clip.height)
            data = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip + (box.x0, box.y0, box.x0, box.y0)).tobytes("jpeg")
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(data).decode()}})
    return blocks


async def _ask(task: str, schema: Dict[str, Any], images: List[Dict[str, Any]], text: str, *, job_id: Optional[str], user_id: Optional[str],
               workspace_id: str) -> Dict[str, Any]:
    from app.services.core.claude_models import SONNET
    from app.services.core.claude_tool_call import call_with_schema
    result = await call_with_schema(
        task=task, model=SONNET, max_tokens=16000, job_id=job_id, user_id=user_id, workspace_id=workspace_id,
        messages=[{"role": "user", "content": [*images, {"type": "text", "text": text}]}],
        output_config={"format": {"type": "json_schema", "schema": schema}})
    return result.data


async def site_files(website: str) -> Dict[str, Any]:
    """The maker's documents, from its home page and the pages its menu links to."""
    from app.services.discovery.site_manifest import sitemap_pages
    from app.services.images import manufacturer_site as site
    home = await site.fetch_html(website)
    if not home:
        return {"status": "site_not_readable", "files": []}
    pages = site.parse_page(home[1], home[0])[0]
    if not pages:
        return {"status": "site_blocks_automated_visits", "files": []}
    english = next((u for u, _ in pages if re.fullmatch(r"/en(-[a-z]{2})?/?", urlparse(u).path, re.I)), None)
    homes = [home, *([other] if english and (other := await site.fetch_html(english)) else [])]
    pages = list(dict((u, (u, t)) for h in homes for u, t in site.parse_page(h[1], h[0])[0]).values())
    ranked = sorted(pages, key=lambda p: (not DOCUMENT_WORDS.search(f"{urlparse(p[0]).path} {p[1]}"), "/en/" not in p[0], urlparse(p[0]).path.count("/")))
    links: List[Tuple[str, str]] = []
    fetched, seen = list(homes), {u for u, _ in ranked[:MAX_PAGES_CRAWLED]}
    fetched += [f for f in await asyncio.gather(*(site.fetch_html(u) for u in seen)) if f]
    hinted = [u for u in await sitemap_pages(f"https://{urlparse(home[0]).hostname}")]
    for _ in range(2):  # the second round reaches the English page a translated one links to
        hinted += [u for f in fetched for u, _text in site.parse_page(f[1], f[0])[0]]
        next_up = sorted({u for u in hinted if u not in seen and DOCUMENT_WORDS.search(last_part(u)) and not CATALOGUE_WORDS.search(last_part(u))},
                         key=lambda u: ("/en/" not in u, u.count("/"), u))[:MAX_PAGES_DEEPER]
        seen.update(next_up)
        fetched += [f for f in await asyncio.gather(*(site.fetch_html(u) for u in next_up)) if f]
    for final_url, html in fetched:
        parser = site._PageParser()
        parser.feed(html)
        for href, text in parser.links:
            links.append((urljoin(final_url, href.strip()).split("#")[0], text))  # a maker's files often sit on a file server; the reading checks the name
    files = wanted_files(links)[:MAX_FILES]
    return {"status": "found" if files else "no_documents_on_site", "files": files}


def only_about(title: str, series: Sequence[str]) -> List[str]:
    """A page belongs to the series in its title, or to a long list of them. One that names a few as examples is for everyone."""
    named = [s for s in series if f" {fold(s)} " in f" {fold(title)} "]
    return named or (list(series) if len(series) >= 10 else [])


def in_one_language(read: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], bool]]:
    """Each file with whether its text only repeats, in another language, a guide of the same kind. English wins."""
    language = lambda r: fold(r["answer"]["language"])[:2]  # noqa: E731
    ordered = sorted(read, key=lambda r: language(r) != "en")
    first: Dict[str, str] = {}
    for r in ordered:
        if r["answer"].get("knowledge_markdown"):
            first.setdefault(r["answer"]["kind"], language(r))
    return [(r, language(r) != first.get(r["answer"]["kind"], language(r))) for r in ordered]


class Settler:
    """One document's run: who the maker is, what it sells, and what is already on record."""

    def __init__(self, db: Any, document: Dict[str, Any], job_id: Optional[str], user_id: Optional[str], apply: bool):
        self.db, self.document, self.job_id, self.user_id, self.apply = db, document, job_id, user_id, apply
        self.workspace_id = document["workspace_id"]
        self.ended: Set[str] = set()
        self.summary: Dict[str, Any] = {"certificates": 0, "published": 0, "merged": 0, "dropped": 0, "held": [], "expired": [], "refused": [],
                                        "not_matched": [], "files": 0, "failed": []}

    def rows(self, query: Any) -> List[Dict[str, Any]]:
        return query.execute().data or []

    async def load(self) -> bool:
        from app.services.discovery.series_facts import _all
        db = self.db
        mine = _all(lambda: db.table("products").select("id, brand_company_id").eq("source_document_id", self.document["id"]).order("id"))
        self.own_ids = [p["id"] for p in mine]
        makers = [p["brand_company_id"] for p in mine if p.get("brand_company_id")]
        if not mine or not makers:
            return False
        self.maker_id = max(set(makers), key=makers.count)
        self.maker = self.rows(db.table("crm_companies").select("id, name, website").eq("id", self.maker_id).limit(1))[0]
        self.products = _all(lambda: db.table("products").select("id, name, category_id, source_document_id, metadata")
                             .eq("workspace_id", self.workspace_id).eq("brand_company_id", self.maker_id).order("id"))
        ids = [p["id"] for p in self.products]
        self.certificates: Dict[str, List[Dict[str, Any]]] = {}
        self.attached: Dict[str, Set[str]] = {}
        for i in range(0, len(ids), 80):
            batch = ids[i:i + 80]
            for r in _all(lambda: db.table("product_certificates").select("id, product_id, standard, certificate_number, valid_from, valid_until, document_id, notes").in_("product_id", batch).order("id")):
                self.certificates.setdefault(r["product_id"], []).append(r)
            for r in _all(lambda: db.table("kb_doc_attachments").select("id, document_id, product_id").in_("product_id", batch).order("id")):
                self.attached.setdefault(r["document_id"], set()).add(r["product_id"])
        docs: List[Dict[str, Any]] = []
        for i in range(0, len(self.attached), 80):
            docs += self.rows(db.table("kb_docs").select("id, title, status, content, metadata").in_("id", list(self.attached)[i:i + 80]))
        self.published = [d for d in docs if d["status"] == "published"]
        self.drafts = [d for d in docs if d["status"] == "draft" and (d.get("metadata") or {}).get("source_document_id") == self.document["id"]]
        kinds = [p["category_id"] for p in self.products if p.get("category_id")]
        self.category_id = None
        if kinds:
            found = self.rows(db.table("kb_categories").select("id").eq("workspace_id", self.workspace_id)
                              .eq("material_category_id", max(set(kinds), key=kinds.count)).eq("access_level", "public").limit(1))
            self.category_id = found[0]["id"] if found else None
        return True

    def fill_body(self) -> int:
        """The body printed on a series' own pages, for the products that state none."""
        db, empty = self.db, [p for p in self.products if p["source_document_id"] == self.document["id"] and not _values((p.get("metadata") or {}).get("body_type"))]
        if not empty:
            return 0
        from app.services.discovery.series_facts import _all
        pages = {r["page_number"]: " ".join(e.get("text_content") or "" for e in r.get("layout_elements") or []) for r in _all(
            lambda: db.table("document_layout_analysis").select("page_number, layout_elements").eq("document_id", self.document["id"]).order("page_number"), 40)}
        filled = 0
        for p in empty:
            body = printed_body(" ".join(pages.get(n, "") for n in (p["metadata"] or {}).get("page_range") or [] if isinstance(n, int)))
            if body:
                p["metadata"]["body_type"] = body
                filled += 1
                if self.apply:
                    fresh = self.rows(db.table("products").select("metadata").eq("id", p["id"]).limit(1))[0]["metadata"] or {}
                    db.table("products").update({"metadata": {**fresh, "body_type": body}}).eq("id", p["id"]).execute()
        return filled

    def bodies(self) -> Set[str]:
        return {b for p in self.products for b in bodies_of(p)}

    def groups(self) -> str:
        return "\n".join(f"- {b}" for b in sorted(self.bodies())) or "- (no groups known: use covers_all or leave covers empty)"

    def add_certificates(self, found: Dict[str, List[Dict[str, Any]]], source: str, products: Sequence[Dict[str, Any]], **fields: Any) -> None:
        self.summary["expired"] += [f"{c['standard']} {c.get('number') or ''} ended {c['valid_until']} ({source})" for c in found["expired"]]
        self.summary["refused"] += [f"{c['standard']} {c.get('number') or ''}: {c['why']} ({source})" for c in found["refused"]]
        for c in found["usable"]:
            if not c.get("valid_until") and not c.get("number") and family(c["standard"]) in self.ended:
                self.summary["refused"].append(f"{c['standard']}: the maker's own file shows it has ended ({source})")
                continue
            ids = covered(c, products)
            if not ids:
                self.summary["not_matched"].append(f"{c['standard']} {c.get('number') or ''}: {(c.get('scope') or '')[:120]} ({source})")
                continue
            issued_by_maker = not c.get("issuer") or fold(self.maker["name"]).split(" ")[0] in fold(c["issuer"])
            rows = new_rows(c, ids, self.certificates, notes=f"Source: {source}", issuer_company_id=self.maker_id if issued_by_maker else None, **fields)
            self.summary["certificates"] += len(rows)
            old = superseded(rows, self.certificates)
            for h in old:
                self.certificates[h["product_id"]].remove(h)
            if rows and self.apply:
                self.db.table("product_certificates").insert(rows).execute()
                for i in range(0, len(old), 80):
                    self.db.table("product_certificates").delete().in_("id", [h["id"] for h in old[i:i + 80]]).execute()

    def attach(self, doc_id: str, product_ids: Iterable[str], relation: str) -> None:
        missing = [p for p in product_ids if p not in self.attached.get(doc_id, set())]
        self.attached.setdefault(doc_id, set()).update(missing)
        if missing and self.apply:
            self.db.table("kb_doc_attachments").upsert([{"workspace_id": self.workspace_id, "document_id": doc_id, "product_id": p, "relationship_type": relation}
                                                        for p in missing], on_conflict="document_id,product_id").execute()

    def archive(self, docs: Iterable[Dict[str, Any]], reason: str) -> None:
        for d in docs:
            meta = {**(d.get("metadata") or {}), "review": {"verdict": "archived", "reason": reason[:300], "at": datetime.now(timezone.utc).isoformat()}}
            if self.apply:
                self.db.table("kb_docs").update({"status": "archived", "metadata": meta}).eq("id", d["id"]).execute()
                self.db.table("kb_doc_attachments").delete().eq("document_id", d["id"]).execute()

    def known_docs(self) -> str:
        return "\n\n".join(f"id {d['id']} | {d['title']}\n{(d.get('content') or '')[:700]}" for d in self.published) or "(none)"

    def publish_fields(self, title: str, content: str, metadata: Dict[str, Any], check: str = "every figure is printed in the source file") -> Dict[str, Any]:
        fields = {"title": title[:200], "content": content, "content_markdown": content, "status": "published", "visibility": "public",
                  "embedding_status": "pending", "text_embedding": None,
                  "metadata": {**metadata, "auto_generated": False, "review_required": False, "maker_company_id": self.maker_id,
                               "review": {"verdict": "published", "check": check, "at": datetime.now(timezone.utc).isoformat()}}}
        return {**fields, "category_id": self.category_id} if self.category_id else fields

    async def review_page(self, pdf: Any, index: int, drafts: List[Dict[str, Any]], prompt: str, *, own: List[Dict[str, Any]], filename: str,
                          source: Optional[Dict[str, Any]] = None) -> None:
        """One page to one article. `drafts` are what the extractors wrote from it; a page of a maker's guide has none."""
        from app.services.utilities.prompt_registry import render
        printed = pdf[index].get_text()
        near = f" {fold(printed)} "
        names = sorted({p["name"] for p in own if f" {fold(p['name'])} " in near})
        before = pdf[index - 1].get_text()[:600] if index else ""
        text = render(prompt, maker=self.maker["name"], series=", ".join(names) or "(none printed here)", groups=self.groups(), published=self.known_docs(),
                      before=before, source=printed[:20000] or "(a picture only: read it from the image)")
        images = page_images(pdf, [index])
        ask = lambda t: _ask(PAGE_TASK, PAGE_SCHEMA, images, t, job_id=self.job_id, user_id=self.user_id, workspace_id=self.workspace_id)  # noqa: E731
        answer = await ask(text)
        scan = len(printed.strip()) < MIN_TEXT
        second = await ask(text) if scan and answer["certificates"] else None
        where = f"{filename}, page {index + 1}"
        self.add_certificates(checked_certificates(answer["certificates"], None if scan else printed, (second or {}).get("certificates")), where, own)
        if answer["verdict"] == "drop":
            self.archive(drafts, answer["reason"])
            self.summary["dropped"] += len(drafts)
            return
        targets = [p["id"] for p in own if p["name"] in only_about(answer["title"], answer["series"])] or [p["id"] for p in own]
        twin = next((d for d in self.published if d["id"] == answer["same_as"]), None)
        if twin:
            self.attach(twin["id"], targets, RELATION.get(answer["topic"], "related"))
            self.archive(drafts, f"the same guidance as {twin['title']}")
            self.summary["merged"] += len(drafts)
            return
        bad = unprinted(answer["content_markdown"], printed)
        if bad and not scan:
            answer = await ask(f"{text}\n\nYour previous text held figures that are not printed on this page: {', '.join(bad[:30])}. Write it again using only printed figures.")
            bad = unprinted(answer["content_markdown"], printed)
        content = answer["content_markdown"].strip()
        check = "every figure is printed on the source page"
        if bad:  # a picture, in whole or in part: each figure must be seen by a second reading
            second = second or await ask(text)
            bad = sorted(set(bad) - numbers(second["content_markdown"]))
            check = "two readings of the picture agree on every figure"
        problem = (f"figures not confirmed on the page: {', '.join(bad[:12])}" if bad
                   else "the text reads as instructions to a model or carries a link" if AIMED_AT_A_MODEL.search(content) else "nothing was written" if len(content) < 80 else None)
        keep, rest = drafts[0] if drafts else None, drafts[1:]
        if problem:
            self.summary["held"].append(f"{answer['title']} ({where}): {problem}")
            if self.apply and keep:
                self.db.table("kb_docs").update({"metadata": {**(keep.get("metadata") or {}), "review": {"verdict": "held", "reason": problem}}}).eq("id", keep["id"]).execute()
            return
        fields = self.publish_fields(answer["title"], content, {**((keep or {}).get("metadata") or source or {}), "topic": answer["topic"], "page": index + 1,
                                                                       "for_all_products": len(targets) == len(own)}, check)
        doc_id = keep["id"] if keep else f"new:{filename}:{index}"
        if self.apply and keep:
            self.db.table("kb_docs").update(fields).eq("id", doc_id).execute()
            self.db.table("kb_doc_attachments").delete().eq("document_id", doc_id).execute()
        elif self.apply:
            doc_id = self.db.table("kb_docs").insert({"workspace_id": self.workspace_id, **fields}).execute().data[0]["id"]
        self.attached[doc_id] = set()
        self.attach(doc_id, targets, RELATION.get(answer["topic"], "related"))
        self.archive(rest, f"a second copy of page {index + 1}: {answer['title']}")
        self.published.append({"id": doc_id, "title": answer["title"], "content": content, "metadata": fields["metadata"]})
        self.summary["published"] += 1
        self.summary["merged"] += len(rest)

    def reuse(self, doc_id: str, mark: Dict[str, Any], source: str) -> None:
        """A file read for an earlier catalogue: its certificates and guides reach the series added since, with no new reading."""
        today = date.today().isoformat()
        live = [c for c in mark.get("certificates") or [] if not c.get("valid_until") or c["valid_until"] >= today]
        over = [c for c in mark.get("certificates") or [] if c not in live]
        self.ended |= set(mark.get("ended") or []) | {family(c["standard"]) for c in over}
        self.add_certificates({"usable": live, "expired": over, "refused": []}, source, self.products, document_id=doc_id)
        for d in self.published:
            meta = d.get("metadata") or {}
            if meta.get("source_document_id") == doc_id and meta.get("for_all_products"):
                self.attach(d["id"], [p["id"] for p in self.products], RELATION.get(meta.get("topic"), "related"))

    def stored_guides(self) -> List[Dict[str, Any]]:
        """The maker's own guides already uploaded here: named after it, and no product came from them."""
        from app.utils.postgrest_filters import escape_like
        name = fold(self.maker["name"]).split(" ")[0]
        found = self.rows(self.db.table("documents").select("id, filename, metadata, storage_bucket, storage_object_path").eq("workspace_id", self.workspace_id)
                          .ilike("filename", f"%{escape_like(name)}%.pdf").not_.is_("storage_object_path", "null").limit(50)) if len(name) > 3 else []
        sources = {p["source_document_id"] for p in self.products}
        return [d for d in found if d["id"] not in sources and not ((d.get("metadata") or {}).get("maker_document") or {}).get("source_url")
                and DOCUMENT_WORDS.search(spaced(d["filename"])) and not CATALOGUE_WORDS.search(spaced(d["filename"]))]

    async def read_file(self, data: bytes, url: Optional[str], filename: str, prompt: str, stored: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        import pymupdf
        from app.services.utilities.prompt_registry import render
        sha = hashlib.sha256(data).hexdigest()
        known = stored or next(iter(self.rows(self.db.table("documents").select("id, metadata").eq("workspace_id", self.workspace_id).eq("content_sha256", sha).limit(1))), None)
        before = ((known or {}).get("metadata") or {}).get("maker_document")
        if before and self.bodies() <= set(before.get("bodies") or []):
            self.reuse(known["id"], before, url or filename)
            return None
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            pages = list(range(min(len(pdf), MAX_PAGES_READ)))
            texts = [pdf[i].get_text() for i in pages]
            long = len(pdf) > MAX_PAGES_READ
            scan = any(len(t.strip()) < MIN_TEXT for t in texts)
            printed = "\n\n".join(f"[page {i + 1}]\n{t}" for i, t in zip(pages, texts)) + (f"\n\n[the file has {len(pdf)} pages; these are the first {len(pages)}]" if long else "")
            text = render(prompt, maker=self.maker["name"], groups=self.groups(), published=self.known_docs(), source=printed[:40000])
            images = page_images(pdf, pages)
        ask = lambda: _ask(FILE_TASK, FILE_SCHEMA, images, text, job_id=self.job_id, user_id=self.user_id, workspace_id=self.workspace_id)  # noqa: E731
        answer = await ask()
        if not answer["names_the_maker"] or (answer["kind"] in ("policy", "other") and not answer["certificates"]):
            self.summary["refused"].append(f"{filename}: {'does not name the maker' if not answer['names_the_maker'] else answer['kind']}")
            return None
        second = await ask() if scan and answer["certificates"] else None
        found = checked_certificates(answer["certificates"], None if scan else printed, (second or {}).get("certificates"))
        return {"data": data, "sha": sha, "known": known, "url": url, "filename": filename, "answer": answer, "found": found, "printed": printed, "long": long}

    async def settle_file(self, read: Dict[str, Any], translated: bool, page_prompt: str) -> None:
        data, sha, known, url, filename, answer, printed = (read[k] for k in ("data", "sha", "known", "url", "filename", "answer", "printed"))
        content = "" if translated or read["long"] else (answer.get("knowledge_markdown") or "").strip()
        problem = None
        if content:
            bad = unprinted(content, printed)
            problem = f"figures not printed in the file: {', '.join(bad[:12])}" if bad else "reads as instructions to a model" if AIMED_AT_A_MODEL.search(content) else None
        doc_id = known["id"] if known else None
        if self.apply:
            mark = {"maker_document": {"kind": answer["kind"], "title": answer["title"], "maker_company_id": self.maker_id, "source_url": url, "bodies": sorted(self.bodies()),
                                       "certificates": read["found"]["usable"], "ended": [family(c["standard"]) for c in read["found"]["expired"]]}}
            if doc_id:
                self.db.table("documents").update({"metadata": {**(known.get("metadata") or {}), **mark}}).eq("id", doc_id).execute()
            else:
                path = f"maker-documents/{self.maker_id}/{sha[:12]}-{re.sub(r'[^A-Za-z0-9._-]+', '-', filename)[-80:]}"
                self.db.storage.from_(BUCKET).upload(path, data, {"content-type": "application/pdf", "upsert": "true"})
                doc_id = self.db.table("documents").insert({
                    "workspace_id": self.workspace_id, "filename": filename, "content_type": "application/pdf", "file_size": len(data), "content_sha256": sha,
                    "storage_bucket": BUCKET, "storage_object_path": path, "processing_status": "completed", "metadata": mark}).execute().data[0]["id"]
        self.summary["files"] += 1
        self.ended |= {family(c["standard"]) for c in read["found"]["expired"]}
        self.add_certificates(read["found"], url or filename, self.products, document_id=doc_id)
        if read["long"] and not translated and answer["kind"] in ("installation", "care", "technical", "warranty"):
            import pymupdf
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                for i in range(min(len(pdf), MAX_GUIDE_PAGES)):
                    if len(pdf[i].get_text().strip()) < 400:
                        continue
                    try:
                        await self.review_page(pdf, i, [], page_prompt, own=self.products, filename=filename,
                                               source={"source_document_id": doc_id, "source_url": url, "maker_document": True})
                    except Exception as e:
                        self.summary["failed"].append(f"{filename} page {i + 1}: {type(e).__name__}: {str(e)[:140]}")
            return
        if not content:
            return
        if any(d["id"] == answer["same_as"] for d in self.published):
            self.attach(answer["same_as"], [p["id"] for p in self.products], RELATION.get(answer["kind"], "related"))
            return
        if problem:
            self.summary["held"].append(f"{answer['title']} ({filename}): {problem}")
            return
        fields = self.publish_fields(answer["title"], content, {"source_document_id": doc_id, "source_url": url, "topic": answer["kind"], "maker_document": True, "for_all_products": True})
        new_id = self.db.table("kb_docs").insert({"workspace_id": self.workspace_id, **fields}).execute().data[0]["id"] if self.apply else f"new:{sha[:8]}"
        self.attach(new_id, [p["id"] for p in self.products], RELATION.get(answer["kind"], "related"))
        self.published.append({"id": new_id, "title": answer["title"], "content": content, "metadata": fields["metadata"]})
        self.summary["published"] += 1


async def settle_maker_documents(supabase: Any, document_id: str, pdf: Optional[bytes] = None, *, apply: bool = True, job_id: Optional[str] = None,
                                 user_id: Optional[str] = None) -> Dict[str, Any]:
    """Maker's files first, so a catalogue page repeating one is folded into it. Safe to run again: a read file and a settled page are skipped."""
    from app.services.images.manufacturer_site import BROWSER_UA
    from app.services.utilities.prompt_registry import load_prompt
    from app.utils.ssrf_guard import safe_fetch_bytes
    db = getattr(supabase, "client", supabase)
    document = (db.table("documents").select("id, workspace_id, filename, metadata").eq("id", document_id).limit(1).execute().data or [None])[0]
    run = Settler(db, document, job_id, user_id, apply) if document else None
    if run is None or not await run.load():
        return {"skipped": "no products with a known maker"}
    run.summary["body_filled"] = run.fill_body()
    file_prompt = await load_prompt("extraction", FILE_TASK, stage="quality")
    page_prompt = await load_prompt("extraction", PAGE_TASK, stage="quality")
    site = await site_files(run.maker["website"]) if (run.maker.get("website") or "").startswith("https://") else {"status": "no_website", "files": []}
    run.summary["site"] = site["status"]
    few_at_once = asyncio.Semaphore(3)

    async def from_site(url: str) -> Optional[Dict[str, Any]]:
        name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
        try:
            async with few_at_once:
                got = await safe_fetch_bytes(url, max_bytes=MAX_FILE_BYTES, timeout=60, headers=BROWSER_UA)
                if got.ok and got.content[:5] == b"%PDF-":
                    return await run.read_file(got.content, url, name, file_prompt)
        except Exception as e:
            run.summary["failed"].append(f"{name}: {type(e).__name__}: {str(e)[:140]}")
        return None

    read = [r for r in await asyncio.gather(*(from_site(u) for u in site["files"])) if r]
    for row in run.stored_guides():
        try:
            got = await run.read_file(db.storage.from_(row["storage_bucket"]).download(row["storage_object_path"]), None, row["filename"], file_prompt, stored=row)
            read += [got] if got else []
        except Exception as e:
            run.summary["failed"].append(f"{row['filename']}: {type(e).__name__}: {str(e)[:140]}")
    for r, translated in in_one_language(read):
        try:
            await run.settle_file(r, translated, page_prompt)
        except Exception as e:
            run.summary["failed"].append(f"{r['filename']}: {type(e).__name__}: {str(e)[:140]}")
    if pdf and run.drafts:
        import pymupdf
        own = [p for p in run.products if p["source_document_id"] == document_id]
        pages: Dict[int, List[Dict[str, Any]]] = {}
        for d in run.drafts:
            index = str(d["metadata"].get("source_page_index", ""))
            if index.isdigit():
                pages.setdefault(int(index), []).append(d)
        with pymupdf.open(stream=pdf, filetype="pdf") as opened:
            for index, drafts in sorted(pages.items()):
                if index >= len(opened):
                    continue
                try:
                    await run.review_page(opened, index, drafts, page_prompt, own=own, filename=document["filename"])
                except Exception as e:
                    run.summary["failed"].append(f"page {index + 1}: {type(e).__name__}: {str(e)[:140]}")
    for d in run.published:  # the maker's general guidance, for series that came in another catalogue
        meta = d.get("metadata") or {}
        if meta.get("for_all_products") and meta.get("topic") in SHARED_TOPICS:
            run.attach(d["id"], run.own_ids, RELATION.get(meta["topic"], "related"))
    run.summary["products_without_certificate"] = sum(1 for p in run.own_ids if not run.certificates.get(p))
    if apply:
        kept = {k: v[:20] if isinstance(v, list) else v for k, v in run.summary.items()}
        fresh = db.table("documents").select("metadata").eq("id", document_id).limit(1).execute().data[0]["metadata"] or {}
        db.table("documents").update({"metadata": {**fresh, "maker_documents": {**kept, "at": datetime.now(timezone.utc).isoformat()}}}).eq("id", document_id).execute()
    return run.summary
