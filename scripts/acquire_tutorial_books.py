"""Acquire open-licensed Indonesian & English tutorial books & technical textbooks.

Sources (all verified MIT / Apache-2.0 / CC-BY 4.0 / CC-BY-SA 4.0):
1. bellshade/Python, bellshade/SQL, bellshade/Rust (MIT, Bahasa Indonesia)
2. id.wikibooks.org (CC-BY-SA 4.0, Bahasa Indonesia): Pemrograman, Matematika, Statistika
3. The Carpentries open textbooks (CC-BY 4.0, English):
   - swcarpentry/python-novice-inflammation (Scientific Python & NumPy)
   - datacarpentry/python-ecology-lesson (Pandas, data frames & SQLite)
   - swcarpentry/sql-novice-survey (SQL queries, aggregation & joins)
4. rust-lang/book (MIT / Apache-2.0, English): The Rust Programming Language
5. en.wikibooks.org (CC-BY-SA 4.0, English): Statistics, R Programming, Python Programming, LaTeX

Outputs (under --out, default data/raw/tutorial_books):
- records.jsonl           : Rust pipeline compatible RawRecord rows
- tutorial_sections.jsonl : Clean tutorial chapters/sections for SFT explanation tasks
- source_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

from _acquire_common import (
    atomic_write_json,
    atomic_write_jsonl,
    chunk_by_headings_or_paragraphs,
    fetch_json,
    fetch_text,
    has_valid_existing_output,
    normalize_ws,
    sanitize_pii,
)

DEFAULT_OUT = Path("data/raw/tutorial_books")

_RE_YAML_FM = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_RE_CARP_FENCE = re.compile(r"^:{3,}.*$", re.MULTILINE)
_RE_ATTR_LIST = re.compile(r"\{:\s*[^}]+\}")
_RE_RUSTDOC = re.compile(r"\{\{#[^}]+\}\}")


def _clean_tutorial_markdown(raw: str) -> str:
    txt = _RE_YAML_FM.sub("", raw or "")
    txt = _RE_HTML_COMMENT.sub("", txt)
    txt = _RE_CARP_FENCE.sub("", txt)
    txt = _RE_ATTR_LIST.sub("", txt)
    txt = _RE_RUSTDOC.sub("", txt)
    # Remove HTML navigation banners & anchors common in bellshade/README tutorials.
    txt = re.sub(r"<a\b[^>]*>.*?</a>", "", txt, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"</?(?:center|div|details|summary|h\d|table|tr|td|th|br)\b[^>]*>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", txt)
    return sanitize_pii(normalize_ws(txt, preserve_newlines=True))


def _alpha_ok(text: str, min_ratio: float = 0.48) -> bool:
    if len(text) < 120:
        return False
    alpha = sum(1 for ch in text if ch.isalpha())
    return (alpha / len(text)) >= min_ratio


def _github_repo_tree(repo: str, branch: str = "main") -> list[str]:
    tree = fetch_json(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
    return [str(n.get("path") or "") for n in (tree.get("tree") or []) if n.get("type") == "blob"]


def _append_book_doc(
    records: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    *,
    doc_prefix: str,
    book_name: str,
    chapter_title: str,
    raw_text: str,
    lang: str,
    topic: str,
    source_name: str,
    source_url: str,
    license_status: str,
) -> int:
    clean = sanitize_pii(normalize_ws(raw_text, preserve_newlines=True))
    if not _alpha_ok(clean):
        return 0
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{doc_prefix}_{chapter_title}").strip("_").lower()[:72]
    # Different lessons often share the same heading and chunk number.
    lesson = hashlib.sha256(f"{source_url}|{chapter_title}|{clean}".encode()).hexdigest()[:16]
    fam_id = f"book:{doc_prefix}:{slug}"
    chunks = chunk_by_headings_or_paragraphs(
        f"Buku Tutorial {book_name} - {chapter_title}",
        clean,
        max_chars=1850,
        min_chars=120,
    )
    kept = 0
    for idx, ch in enumerate(chunks):
        if not _alpha_ok(ch):
            continue
        records.append({
            "document_id": f"{doc_prefix}_{slug}_{lesson}_{idx:03d}",
            "family_id": fam_id,
            "text": ch,
            "language": lang,
            "topic": topic,
            "indicator": f"{book_name}: {chapter_title}",
            "region_code": None,
            "region_name": "Indonesia" if lang == "id" else None,
            "reference_period": None,
            "unit": None,
            "population": None,
            "source": source_name,
            "source_url": source_url,
            "license_status": license_status,
            "scheme": "tutorial_book",
            "code": slug,
        })
        kept += 1
    if kept > 0 and len(clean) >= 240:
        sections.append({
            "section_id": f"{doc_prefix}_{slug}_{lesson}",
            "family_id": fam_id,
            "book": book_name,
            "chapter": chapter_title,
            "language": lang,
            "topic": topic,
            "content": clean[:2400],
            "source_url": source_url,
            "license_status": license_status,
        })
    return kept


def _fetch_github_books(scale: float, delay: float, retries: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    warnings: list[str] = []

    specs = [
        # (repo, branch, path_regex, lang, book_name, topic, source_name, license_status, base_cap)
        ("bellshade/Python", "main", r"^(?:Basic|Intermediate|Advanced|Algorithms)/.*\.md$", "id", "Pemrograman Python Bellshade", "tutorial_python_id", "Bellshade Python Tutorial (MIT)", "mit", 75),
        ("bellshade/SQL", "main", r"^(?:Basic|Intermediate|Advanced)/.*\.md$", "id", "Basis Data & SQL Bellshade", "tutorial_sql_id", "Bellshade SQL Tutorial (MIT)", "mit", 65),
        ("bellshade/Rust", "main", r"^(?!\.github/).*(?<!CONTRIBUTING)(?<!CODE_OF_CONDUCT)\.md$", "id", "Pemrograman Rust Bellshade", "tutorial_rust_id", "Bellshade Rust Tutorial (MIT)", "mit", 25),
        ("swcarpentry/python-novice-inflammation", "main", r"^episodes/.*\.md$", "en", "Scientific Python & NumPy (Carpentries)", "tutorial_python_stat_en", "The Carpentries Python Tutorial (CC-BY 4.0)", "cc_by_4_0", 15),
        ("datacarpentry/python-ecology-lesson", "main", r"^episodes/.*\.md$", "en", "Python Data Analysis & Pandas (Carpentries)", "tutorial_pandas_en", "Data Carpentry Python Ecology (CC-BY 4.0)", "cc_by_4_0", 15),
        ("swcarpentry/sql-novice-survey", "main", r"^episodes/.*\.md$", "en", "SQL Data Analysis (Carpentries)", "tutorial_sql_en", "The Carpentries SQL Tutorial (CC-BY 4.0)", "cc_by_4_0", 15),
        ("rust-lang/book", "main", r"^src/ch\d\d-\d\d-.*\.md$", "en", "The Rust Programming Language", "tutorial_rust_en", "The Rust Book (MIT/Apache-2.0)", "mit", 45),
    ]

    for repo, branch, pat_str, lang, book_name, topic, src_name, lic, base_cap in specs:
        cap = max(3, int(round(base_cap * scale)))
        try:
            all_paths = _github_repo_tree(repo, branch)
        except Exception as exc:
            warnings.append(f"github:{repo}: {type(exc).__name__}: {exc}")
            continue
        pat = re.compile(pat_str)
        picked = [p for p in sorted(all_paths) if pat.match(p) and not p.endswith("/CONTRIBUTING.md")][:cap]
        prefix = re.sub(r"[^a-z0-9]+", "_", repo.lower()).strip("_")

        for rel in picked:
            raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{urllib.parse.quote(rel)}"
            try:
                md = fetch_text(raw_url, retries=retries, timeout=20)
            except Exception as exc:
                warnings.append(f"{repo}:{rel}: {type(exc).__name__}: {exc}")
                continue
            cleaned = _clean_tutorial_markdown(md)
            h1 = re.search(r"^#\s+(.+)$", cleaned, re.MULTILINE)
            ch_title = h1.group(1).strip() if h1 else Path(rel).parent.name or Path(rel).stem
            _append_book_doc(
                records,
                sections,
                doc_prefix=prefix,
                book_name=book_name,
                chapter_title=ch_title,
                raw_text=cleaned,
                lang=lang,
                topic=topic,
                source_name=src_name,
                source_url=f"https://github.com/{repo}/blob/{branch}/{rel}",
                license_status=lic,
            )
            time.sleep(max(0.0, delay))

    return records, sections, warnings


def _discover_wikibooks_titles(host: str, *, categories: list[str], prefixes: list[str], max_per_query: int, retries: int) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    api = f"https://{host}/w/api.php"

    for cat, topic in categories:
        try:
            d = fetch_json(
                api + "?" + urllib.parse.urlencode({"action": "query", "list": "categorymembers", "cmtitle": cat, "cmnamespace": 0, "cmlimit": max_per_query, "format": "json"}),
                retries=retries,
                timeout=20,
            )
            for item in (d.get("query") or {}).get("categorymembers") or []:
                t = str(item.get("title") or "").strip()
                if t and t not in seen and not t.endswith("/Print version"):
                    seen.add(t)
                    out.append((t, topic))
        except Exception:
            continue

    for pref, topic in prefixes:
        try:
            d = fetch_json(
                api + "?" + urllib.parse.urlencode({"action": "query", "list": "allpages", "apprefix": pref, "apnamespace": 0, "aplimit": max_per_query, "format": "json"}),
                retries=retries,
                timeout=20,
            )
            for item in (d.get("query") or {}).get("allpages") or []:
                t = str(item.get("title") or "").strip()
                if t and t not in seen and not t.endswith("/Print version"):
                    seen.add(t)
                    out.append((t, topic))
        except Exception:
            continue

    return out


def _fetch_wikibooks_books(scale: float, delay: float, retries: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    warnings: list[str] = []

    wiki_specs = [
        (
            "id.wikibooks.org",
            "id",
            "wb_id",
            "Wikibuku Indonesia (CC-BY-SA 4.0)",
            [("Kategori:Matematika", "tutorial_matematika_id"), ("Kategori:Pemrograman", "tutorial_pemrograman_id"), ("Kategori:Ilmu_komputer", "tutorial_komputer_id")],
            [("Pemrograman", "tutorial_pemrograman_id"), ("Matematika", "tutorial_matematika_id"), ("Statistika", "tutorial_statistika_id"), ("LaTeX", "tutorial_latex_id"), ("Linux", "tutorial_linux_id"), ("Basis data", "tutorial_sql_id")],
            max(8, int(round(35 * scale))),
        ),
        (
            "en.wikibooks.org",
            "en",
            "wb_en",
            "English Wikibooks Textbooks (CC-BY-SA 4.0)",
            [],
            [("Statistics/", "tutorial_statistics_en"), ("R_Programming/", "tutorial_r_en"), ("Python_Programming/", "tutorial_python_en"), ("SQL_Exercises/", "tutorial_sql_en")],
            max(6, int(round(22 * scale))),
        ),
    ]

    for host, lang, prefix, src_name, cats, prefs, cap in wiki_specs:
        targets = _discover_wikibooks_titles(host, categories=cats, prefixes=prefs, max_per_query=cap, retries=retries)
        # Keep overall count well bounded per host.
        for title, topic in targets[: max(12, cap * 3)]:
            try:
                d = fetch_json(
                    f"https://{host}/w/api.php?"
                    + urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title, "format": "json", "redirects": 1}),
                    retries=retries,
                    timeout=20,
                )
                pages = list(((d.get("query") or {}).get("pages") or {}).values())
            except Exception as exc:
                warnings.append(f"{host}:{title}: {type(exc).__name__}: {exc}")
                continue

            for pg in pages:
                if not isinstance(pg, dict) or "missing" in pg or pg.get("pageid") is None:
                    continue
                pid = int(pg["pageid"])
                pg_title = str(pg.get("title") or title).strip()
                ext = sanitize_pii(str(pg.get("extract") or ""))
                book_name = pg_title.split("/")[0].strip() if "/" in pg_title else pg_title
                ch_name = pg_title.split("/", 1)[1].strip() if "/" in pg_title else "Pengantar & Materi"
                _append_book_doc(
                    records,
                    sections,
                    doc_prefix=f"{prefix}_{pid}",
                    book_name=book_name,
                    chapter_title=ch_name,
                    raw_text=ext,
                    lang=lang,
                    topic=topic,
                    source_name=src_name,
                    source_url=f"https://{host}/wiki/{urllib.parse.quote(pg_title.replace(' ', '_'))}",
                    license_status="cc_by_sa_4_0",
                )
            time.sleep(max(0.0, delay))

    return records, sections, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire open-licensed tutorial books & technical chapters")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scale", type=float, default=1.0, help="Scaling factor for tutorial book chapter caps")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    sections_path = args.out / "tutorial_sections.jsonl"
    manifest_path = args.out / "source_manifest.json"

    gh_recs, gh_secs, gh_warns = _fetch_github_books(args.scale, args.delay, args.retries)
    wb_recs, wb_secs, wb_warns = _fetch_wikibooks_books(args.scale, args.delay, args.retries)

    records = gh_recs + wb_recs
    sections = gh_secs + wb_secs
    warnings = gh_warns + wb_warns
    for w in warnings:
        print(f"WARN {w}", flush=True)

    if not records:
        if has_valid_existing_output(records_path, manifest_path):
            print(f"WARN tutorial_books acquired 0 new records; keeping existing {args.out}", flush=True)
            return
        atomic_write_json(manifest_path, {
            "source_id": "tutorial_books",
            "source_name": "Open-Licensed Technical & Statistical Tutorial Books (MIT & CC-BY/SA)",
            "source_kind": "github_wikibooks_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "sha256": "",
            "checksums": {},
            "license_status": "cc_by_sa_4_0",
            "source_url": "https://id.wikibooks.org",
            "processing_status": "failed" if warnings else "empty",
            "record_count": 0,
            "warnings": warnings,
        })
        return

    records_sha = atomic_write_jsonl(records_path, records, required_keys=("document_id", "family_id", "text", "source"))
    sections_sha = atomic_write_jsonl(sections_path, sections, required_keys=("section_id", "family_id", "content"))

    by_lang: dict[str, int] = {}
    for r in records:
        by_lang[r["language"]] = by_lang.get(r["language"], 0) + 1

    manifest = {
        "source_id": "tutorial_books",
        "source_name": "Open-Licensed Technical & Statistical Tutorial Books (MIT & CC-BY/SA)",
        "source_kind": "github_wikibooks_api",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sha256": records_sha,
        "checksums": {"records.jsonl": records_sha, "tutorial_sections.jsonl": sections_sha},
        "license_status": "cc_by_sa_4_0",
        "source_url": "https://id.wikibooks.org",
        "processing_status": "partial" if warnings else "acquired",
        "record_count": len(records),
        "sections_count": len(sections),
        "by_language": by_lang,
        "warnings": warnings,
    }
    atomic_write_json(manifest_path, manifest)
    print(
        f"Acquired tutorial_books: records={len(records)} (github={len(gh_recs)}, wikibooks={len(wb_recs)}), "
        f"sections={len(sections)}, langs={by_lang}, sha256={records_sha[:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
