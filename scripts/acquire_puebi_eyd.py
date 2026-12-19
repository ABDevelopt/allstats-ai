"""Acquire open-licensed PUEBI & EYD V Indonesian orthography, punctuation, and grammar data.

Sources (verified open licenses):
1. gipsterya/eyd (MIT): EYD V Markdown chapters under docs/
2. ardianryan/eyd-v (MIT): EYD V Markdown guides under docs/, plus structured
   kata baku lexicon, rule chunks, academic writing edits, QA, and DPO pairs.
3. id.wikibooks.org (CC-BY-SA 4.0): Bahasa Indonesia grammar modules.

Outputs (under --out, default data/raw/puebi_eyd_id):
- records.jsonl         : Rust pipeline compatible RawRecord rows
- puebi_structured.jsonl: Structured rule QA, kata baku map, writing edits, DPO prefs
- source_manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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

DEFAULT_OUT = Path("data/raw/puebi_eyd_id")

_RE_YAML_FM = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_RE_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]+\)")


def _clean_eyd_markdown(raw: str) -> str:
    txt = _RE_YAML_FM.sub("", raw or "")
    txt = _RE_HTML_COMMENT.sub(" ", txt)
    txt = _RE_MD_IMAGE.sub("", txt)
    txt = re.sub(r"<details[^>]*>|</details>|<summary[^>]*>|</summary>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = txt.replace("INDONESIAYANG", "INDONESIA YANG")
    # Remove trailing empty EYD labels left in some scraped templates.
    txt = re.sub(r"(?:\n|^)(?:Contoh|Catatan)\s*:\s*(?=\n*(?:Contoh|Catatan|$))", "", txt)
    return sanitize_pii(normalize_ws(txt, preserve_newlines=True))


def _github_md_paths(repo: str, branch: str, prefixes: tuple[str, ...]) -> list[str]:
    tree = fetch_json(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
    out: list[str] = []
    for node in tree.get("tree") or []:
        if node.get("type") != "blob":
            continue
        p = str(node.get("path") or "")
        if not p.endswith(".md"):
            continue
        if any(p.startswith(pref) for pref in prefixes) or p in (
            "docs/kaidah-kalimat-efektif.md",
            "docs/kaidah-peluluhan-ktsp.md",
        ):
            out.append(p)
    return sorted(out)


def _fetch_gipsterya_eyd(delay: float, retries: int) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    try:
        paths = _github_md_paths("gipsterya/eyd", "main", ("docs/",))
    except Exception as exc:
        return [], [f"gipsterya/eyd tree: {type(exc).__name__}: {exc}"]

    for path in paths:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", path.removesuffix(".md")).strip("_").lower()
        raw_url = f"https://raw.githubusercontent.com/gipsterya/eyd/main/{urllib.parse.quote(path)}"
        try:
            md = fetch_text(raw_url, retries=retries, timeout=20)
        except Exception as exc:
            warnings.append(f"gipsterya/eyd:{path}: {type(exc).__name__}: {exc}")
            continue

        title_match = re.search(r"^title:\s*(.+)$", md, re.MULTILINE)
        title = title_match.group(1).strip().strip('"\'') if title_match else slug.replace("_", " ").title()
        clean = _clean_eyd_markdown(md)
        chunks = chunk_by_headings_or_paragraphs(f"Pedoman EYD V & PUEBI - {title}", clean, max_chars=1600, min_chars=80)
        fam_id = f"puebi:gipsterya:{slug}"
        doc_url = f"https://github.com/gipsterya/eyd/blob/main/{path}"
        for idx, ch in enumerate(chunks):
            records.append({
                "document_id": f"puebi_eyd_gip_{slug}_{idx:03d}",
                "family_id": fam_id,
                "text": ch,
                "language": "id",
                "topic": "puebi_eyd_kaidah",
                "indicator": title,
                "region_code": None,
                "region_name": "Indonesia",
                "reference_period": "EYD V",
                "unit": None,
                "population": None,
                "source": "EYD V / PUEBI (gipsterya/eyd, MIT)",
                "source_url": doc_url,
                "license_status": "mit",
                "scheme": "puebi_eyd",
                "code": slug,
            })
        time.sleep(max(0.0, delay))
    return records, warnings


def _fetch_ardianryan_eydv(delay: float, retries: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    structured: list[dict[str, Any]] = []
    warnings: list[str] = []
    base_raw = "https://raw.githubusercontent.com/ardianryan/eyd-v/main"

    # 1. Clean educational markdown guides
    try:
        paths = _github_md_paths(
            "ardianryan/eyd-v",
            "main",
            ("docs/00-pendahuluan/", "docs/01-penggunaan-huruf/", "docs/02-penulisan-kata/", "docs/03-penggunaan-tanda-baca/", "docs/04-penulisan-unsur-serapan/"),
        )
    except Exception as exc:
        paths = []
        warnings.append(f"ardianryan/eyd-v tree: {type(exc).__name__}: {exc}")

    for path in paths:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", path.removesuffix(".md")).strip("_").lower()
        try:
            md = fetch_text(f"{base_raw}/{urllib.parse.quote(path)}", retries=retries, timeout=20)
        except Exception as exc:
            warnings.append(f"ardianryan/eyd-v:{path}: {type(exc).__name__}: {exc}")
            continue
        clean = _clean_eyd_markdown(md)
        title = slug.replace("_", " ").title()
        first_h1 = re.search(r"^#\s+(.+)$", clean, re.MULTILINE)
        if first_h1:
            title = first_h1.group(1).strip()
        chunks = chunk_by_headings_or_paragraphs(f"Kaidah Bahasa Indonesia (EYD V) - {title}", clean, max_chars=1600, min_chars=80)
        fam_id = f"puebi:ardianryan:{slug}"
        doc_url = f"https://github.com/ardianryan/eyd-v/blob/main/{path}"
        for idx, ch in enumerate(chunks):
            records.append({
                "document_id": f"puebi_eyd_ard_{slug}_{idx:03d}",
                "family_id": fam_id,
                "text": ch,
                "language": "id",
                "topic": "puebi_eyd_kaidah",
                "indicator": title,
                "region_code": None,
                "region_name": "Indonesia",
                "reference_period": "EYD V",
                "unit": None,
                "population": None,
                "source": "EYD V Indonesia (ardianryan/eyd-v, MIT)",
                "source_url": doc_url,
                "license_status": "mit",
                "scheme": "puebi_eyd",
                "code": slug,
            })
        time.sleep(max(0.0, delay))

    # 2. Structured Kata Baku lexicon -> corpus doc chunks + structured lexicon rows
    try:
        lex_raw = json.loads(fetch_text(f"{base_raw}/data/leksikon-kata-baku.json", retries=retries, timeout=20))
        kb_map = lex_raw.get("kata_baku_map") if isinstance(lex_raw, dict) else {}
        if isinstance(kb_map, dict) and kb_map:
            baku_lines: list[str] = []
            for idx_b, (baku, nonbaku_list) in enumerate(sorted(kb_map.items())):
                b_clean = sanitize_pii(normalize_ws(str(baku)))
                nb_vals = [sanitize_pii(normalize_ws(str(x))) for x in (nonbaku_list if isinstance(nonbaku_list, list) else [nonbaku_list]) if str(x).strip()]
                if not b_clean or not nb_vals:
                    continue
                baku_lines.append(f"- Baku: {b_clean} (tidak baku: {', '.join(nb_vals)})")
                structured.append({
                    "item_id": f"eydv_kb_{idx_b:04d}",
                    "family_id": f"puebi:katabaku_blk:{(len(baku_lines) - 1) // 20}",
                    "kind": "kata_baku",
                    "baku": b_clean,
                    "nonbaku": nb_vals,
                })
            # Pack kata baku groups cleanly into corpus documents (no duplication).
            group_sz = 20
            for g_i in range(0, len(baku_lines), group_sz):
                blk = "\n".join(baku_lines[g_i : g_i + group_sz])
                text = f"Daftar Kata Baku Bahasa Indonesia Sesuai EYD V & KBBI (Bagian {g_i // group_sz + 1}):\n{blk}"
                records.append({
                    "document_id": f"puebi_katabaku_blk_{g_i // group_sz:03d}",
                    "family_id": f"puebi:katabaku_blk:{g_i // group_sz}",
                    "text": text,
                    "language": "id",
                    "topic": "puebi_kata_baku",
                    "indicator": "Kata Baku KBBI/EYD V",
                    "region_code": None,
                    "region_name": "Indonesia",
                    "reference_period": "EYD V",
                    "unit": None,
                    "population": None,
                    "source": "Leksikon Kata Baku EYD V (MIT)",
                    "source_url": "https://github.com/ardianryan/eyd-v/blob/main/data/leksikon-kata-baku.json",
                    "license_status": "mit",
                    "scheme": "puebi_eyd",
                    "code": f"kb_{g_i // group_sz}",
                })
    except Exception as exc:
        warnings.append(f"ardianryan/eyd-v:leksikon: {type(exc).__name__}: {exc}")

    # 3. Structured QA, Writing Edits, & DPO pairs
    def _load_jsonl_text(rel_path: str) -> list[dict[str, Any]]:
        try:
            raw = fetch_text(f"{base_raw}/{rel_path}", retries=retries, timeout=20)
            out: list[dict[str, Any]] = []
            for ln in raw.splitlines():
                s = ln.strip()
                if s:
                    out.append(json.loads(s))
            return out
        except Exception as exc:
            warnings.append(f"ardianryan/eyd-v:{rel_path}: {type(exc).__name__}: {exc}")
            return []

    for idx_q, row in enumerate(_load_jsonl_text("data/ai-learning/qa-evaluation.jsonl")):
        q = _clean_eyd_markdown(str(row.get("question") or ""))
        a = _clean_eyd_markdown(str(row.get("ground_truth") or ""))
        rid = str(row.get("id") or f"qa_{idx_q}")
        if q and a and len(a) >= 35:
            structured.append({
                "item_id": f"eydv_qa_{idx_q:04d}",
                "family_id": f"puebi:qa:{rid.split('#')[0]}",
                "kind": "rule_qa",
                "prompt": q,
                "answer": a,
                "category": str(row.get("category") or "eyd_v"),
            })

    for idx_w, row in enumerate(_load_jsonl_text("data/ai-learning/academic-writing-eval.jsonl")):
        inp = _clean_eyd_markdown(str(row.get("input") or ""))
        gt = _clean_eyd_markdown(str(row.get("ground_truth") or ""))
        exp = _clean_eyd_markdown(str(row.get("explanation") or ""))
        cat = str(row.get("category") or "PENYUNTINGAN")
        if inp and gt and inp != gt:
            ans = f"Perbaikan sesuai EYD V:\n\"{gt}\"" + (f"\n\nPenjelasan ({cat}): {exp}" if exp else "")
            structured.append({
                "item_id": f"eydv_edit_{idx_w:04d}",
                "family_id": f"puebi:edit:{row.get('id') or idx_w}",
                "kind": "writing_edit",
                "prompt": f"Sunting kalimat akademik berikut agar efektif dan sesuai kaidah PUEBI/EYD V:\n\"{inp}\"",
                "answer": ans,
                "bad_text": inp,
                "good_text": gt,
                "category": cat,
            })

    for idx_d, row in enumerate(_load_jsonl_text("data/ai-learning/dpo-preference.jsonl")):
        pr = _clean_eyd_markdown(str(row.get("prompt") or ""))
        ch = _clean_eyd_markdown(str(row.get("chosen") or ""))
        rj = _clean_eyd_markdown(str(row.get("rejected") or ""))
        if pr and ch and rj and ch != rj:
            structured.append({
                "item_id": f"eydv_dpo_{idx_d:04d}",
                "family_id": f"puebi:dpo:{idx_d}",
                "kind": "dpo_pref",
                "prompt": pr,
                "chosen": ch,
                "rejected": rj,
            })

    return records, structured, warnings


def _fetch_wikibooks_bahasa_indonesia(delay: float, retries: int) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    try:
        idx_data = fetch_json(
            "https://id.wikibooks.org/w/api.php?"
            + urllib.parse.urlencode({"action": "query", "list": "allpages", "apprefix": "Bahasa Indonesia", "aplimit": 50, "format": "json"}),
            retries=retries,
            timeout=20,
        )
    except Exception as exc:
        return [], [f"id.wikibooks Bahasa Indonesia list: {type(exc).__name__}: {exc}"]

    titles = [str(p.get("title") or "").strip() for p in (idx_data.get("query") or {}).get("allpages") or [] if p.get("title")]
    for title in titles[:40]:
        try:
            d = fetch_json(
                "https://id.wikibooks.org/w/api.php?"
                + urllib.parse.urlencode({
                    "action": "query",
                    "prop": "extracts|revisions",
                    "explaintext": 1,
                    "rvprop": "ids",
                    "titles": title,
                    "format": "json",
                    "redirects": 1,
                }),
                retries=retries,
                timeout=20,
            )
            pages = list(((d.get("query") or {}).get("pages") or {}).values())
        except Exception as exc:
            warnings.append(f"id.wikibooks:{title}: {type(exc).__name__}: {exc}")
            continue

        for pg in pages:
            if not isinstance(pg, dict) or "missing" in pg or pg.get("pageid") is None:
                continue
            pid = int(pg["pageid"])
            ext = sanitize_pii(str(pg.get("extract") or ""))
            chunks = chunk_by_headings_or_paragraphs(str(pg.get("title") or title), ext, max_chars=1600, min_chars=120)
            url = "https://id.wikibooks.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            for idx, ch in enumerate(chunks):
                records.append({
                    "document_id": f"wb_id_bi_{pid}_{idx:03d}",
                    "family_id": f"wb_id:{pid}",
                    "text": ch,
                    "language": "id",
                    "topic": "puebi_tata_bahasa_id",
                    "indicator": title,
                    "region_code": None,
                    "region_name": "Indonesia",
                    "reference_period": None,
                    "unit": None,
                    "population": None,
                    "source": "Wikibuku Bahasa Indonesia (CC-BY-SA 4.0)",
                    "source_url": url,
                    "license_status": "cc_by_sa_4_0",
                    "scheme": "puebi_eyd",
                    "code": str(pid),
                })
        time.sleep(max(0.0, delay))

    return records, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire open-licensed PUEBI / EYD V & Indonesian grammar data")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    struct_path = args.out / "puebi_structured.jsonl"
    manifest_path = args.out / "source_manifest.json"

    g_recs, g_warns = _fetch_gipsterya_eyd(args.delay, args.retries)
    a_recs, structured, a_warns = _fetch_ardianryan_eydv(args.delay, args.retries)
    w_recs, w_warns = _fetch_wikibooks_bahasa_indonesia(args.delay, args.retries)

    records = g_recs + a_recs + w_recs
    warnings = g_warns + a_warns + w_warns
    for w in warnings:
        print(f"WARN {w}", flush=True)

    if not records:
        if has_valid_existing_output(records_path, manifest_path):
            print(f"WARN puebi_eyd_id acquired 0 new records; keeping existing {args.out}", flush=True)
            return
        atomic_write_json(manifest_path, {
            "source_id": "puebi_eyd_id",
            "source_name": "PUEBI / EYD V & Tata Bahasa Indonesia (MIT & CC-BY-SA)",
            "source_kind": "github_wikibooks_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "sha256": "",
            "checksums": {},
            "license_status": "mit",
            "source_url": "https://github.com/ardianryan/eyd-v",
            "processing_status": "failed" if warnings else "empty",
            "record_count": 0,
            "warnings": warnings,
        })
        return

    records_sha = atomic_write_jsonl(records_path, records, required_keys=("document_id", "family_id", "text", "source"))
    struct_sha = atomic_write_jsonl(struct_path, structured, required_keys=("item_id", "family_id", "kind"))

    manifest = {
        "source_id": "puebi_eyd_id",
        "source_name": "PUEBI / EYD V & Tata Bahasa Indonesia (MIT & CC-BY-SA)",
        "source_kind": "github_wikibooks_api",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sha256": records_sha,
        "checksums": {"records.jsonl": records_sha, "puebi_structured.jsonl": struct_sha},
        "license_status": "mit",
        "source_url": "https://github.com/ardianryan/eyd-v",
        "processing_status": "partial" if warnings else "acquired",
        "record_count": len(records),
        "structured_count": len(structured),
        "breakdown": {"gipsterya_eyd": len(g_recs), "ardianryan_eyd_v": len(a_recs), "wikibooks_bi": len(w_recs)},
        "warnings": warnings,
    }
    atomic_write_json(manifest_path, manifest)
    print(
        f"Acquired puebi_eyd_id: records={len(records)} (gip={len(g_recs)}, ard={len(a_recs)}, wb={len(w_recs)}), "
        f"structured={len(structured)}, sha256={records_sha[:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
