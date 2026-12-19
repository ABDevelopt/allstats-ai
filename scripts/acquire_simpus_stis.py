"""Acquire public catalog research abstracts from Perpustakaan Politeknik Statistika STIS (SIMPus).

Uses ONLY the public, unauthenticated list API (`GET https://api-simpus.stis.ac.id/v2/koleksi`)
without accessing quota-restricted / login-only `/read` PDF endpoints. Strips personal author,
advisor, and library ID fields to strictly uphold Zero-PII / UU PDP hygiene.

Outputs (under --out, default data/raw/simpus_stis):
- records.jsonl      : Rust pipeline compatible RawRecord rows (license_status="bps_public_metadata")
- simpus_facts.jsonl : Anonymized thesis abstract & methodology facts for SFT generation
- source_manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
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
    detect_bps_entities,
    detect_stat_methods,
    fetch_json,
    has_valid_existing_output,
    looks_indonesian,
    normalize_ws,
    sanitize_pii,
)

DEFAULT_OUT = Path("data/raw/simpus_stis")
BASE_API = "https://api-simpus.stis.ac.id/v2/koleksi"


def _clean_abstract(raw: Any) -> str:
    txt = html.unescape(str(raw or ""))
    txt = re.sub(r"</?(?:p|br|div|li|ul|ol)\b[^>]*>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = sanitize_pii(normalize_ws(txt, preserve_newlines=True))
    return txt


def _parse_info(raw_info: Any) -> dict[str, Any]:
    if isinstance(raw_info, dict):
        return raw_info
    if isinstance(raw_info, str):
        try:
            parsed = json.loads(raw_info)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def fetch_simpus_skripsi(
    *,
    max_items: int = 0,
    page_size: int = 100,
    delay: float = 0.15,
    retries: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[str]]:
    """Pages through public SIMPus Skripsi catalog entries and keeps valid research abstracts."""
    records: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()

    total_count = 0
    offset = 0
    kept_theses = 0
    eff_size = max(10, min(100, int(page_size)))

    while True:
        if max_items > 0 and offset >= max_items:
            break
        req_size = eff_size if max_items <= 0 else min(eff_size, max_items - offset)
        url = BASE_API + "?" + urllib.parse.urlencode({
            "start": offset,
            "size": req_size,
            "jenis-pustaka": "Skripsi",
        })
        try:
            payload = fetch_json(url, retries=retries, timeout=25)
        except Exception as exc:
            warnings.append(f"offset={offset}: {type(exc).__name__}: {exc}")
            break

        if not isinstance(payload, dict):
            warnings.append(f"offset={offset}: unexpected payload type {type(payload).__name__}")
            break
        if total_count <= 0:
            total_count = int(payload.get("count") or 0)
        rows = payload.get("rows") or []
        if not rows:
            break

        for row in rows:
            if not isinstance(row, dict):
                continue
            uid = str(row.get("id") or "").strip()
            if not uid or uid in seen_ids:
                continue
            seen_ids.add(uid)

            # Omit personal author, pembimbing, and student library IDs intentionally.
            title = sanitize_pii(normalize_ws(str(row.get("judul") or "")))
            info = _parse_info(row.get("infoTambahan"))
            abstract = _clean_abstract(info.get("abstrak"))
            if len(title) < 12 or len(abstract) < 120:
                continue

            t_norm = re.sub(r"\W+", "", title.lower())[:120]
            if not t_norm or t_norm in seen_titles:
                continue
            seen_titles.add(t_norm)

            klas = sanitize_pii(normalize_ws(str(row.get("klasifikasi") or "Statistika")))
            klas_slug = re.sub(r"[^a-zA-Z0-9]+", "_", klas).strip("_").lower()[:40] or "umum"
            year_raw = row.get("tahunTerbit")
            year_str = str(year_raw).strip() if year_raw not in (None, "", 0) else ""
            if year_str and not re.fullmatch(r"(?:19|20)\d{2}", year_str):
                year_str = ""

            combined = f"{title}. {abstract}"
            entities = detect_bps_entities(combined)
            methods = detect_stat_methods(combined)
            lang = "id" if looks_indonesian(combined) else "en"
            src_url = f"https://simpus.stis.ac.id/koleksi/{uid}"
            fam_id = f"simpus:skripsi:{uid}"

            meta_line = f"Karya Ilmiah STIS ({klas})"
            if year_str:
                meta_line += f" | Tahun: {year_str}"
            if entities:
                meta_line += f" | Fokus BPS/Indikator: {', '.join(entities[:4])}"
            if methods:
                meta_line += f" | Metode: {', '.join(methods[:4])}"

            chunks = chunk_by_headings_or_paragraphs(
                f"Penelitian Statistik STIS: {title}\n{meta_line}",
                f"Abstrak:\n{abstract}",
                max_chars=1850,
                min_chars=120,
            )
            if not chunks:
                continue

            kept_theses += 1
            for idx_c, ch in enumerate(chunks):
                records.append({
                    "document_id": f"simpus_skripsi_{uid}_{idx_c:02d}",
                    "family_id": fam_id,
                    "text": ch,
                    "language": lang,
                    "topic": f"skripsi_stis_{klas_slug}",
                    "indicator": entities[0] if entities else (methods[0] if methods else klas),
                    "region_code": None,
                    "region_name": "Indonesia",
                    "reference_period": year_str or None,
                    "unit": None,
                    "population": None,
                    "source": "SIMPus Politeknik Statistika STIS (Publik)",
                    "source_url": src_url,
                    "license_status": "bps_public_metadata",
                    "scheme": "simpus_stis_skripsi",
                    "code": uid,
                })

            facts.append({
                "document_id": f"simpus_skripsi_{uid}_00",
                "family_id": fam_id,
                "title": title,
                "abstract": abstract,
                "year": year_str or None,
                "classification": klas,
                "language": lang,
                "bps_entities": entities,
                "methods": methods,
                "source_url": src_url,
                "license_status": "bps_public_metadata",
            })

        offset += len(rows)
        if offset % 1000 == 0 or (total_count > 0 and offset >= total_count):
            print(
                f"  [SIMPus STIS] scanned={offset:,}/{total_count:,} | valid_abstracts={kept_theses:,} | chunks={len(records):,}",
                flush=True,
            )
        if total_count > 0 and offset >= total_count:
            break
        time.sleep(max(0.0, delay))

    return records, facts, total_count, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire public anonymized STIS Skripsi abstracts from SIMPus")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-items", type=int, default=0, help="0 = scan all public Skripsi entries")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    facts_path = args.out / "simpus_facts.jsonl"
    manifest_path = args.out / "source_manifest.json"

    records, facts, catalog_total, warnings = fetch_simpus_skripsi(
        max_items=args.max_items,
        page_size=args.page_size,
        delay=args.delay,
        retries=args.retries,
    )
    for w in warnings:
        print(f"WARN {w}", flush=True)

    if not records:
        if has_valid_existing_output(records_path, manifest_path):
            print(f"WARN simpus_stis acquired 0 new records; preserving existing {args.out}", flush=True)
            return
        atomic_write_json(manifest_path, {
            "source_id": "simpus_stis",
            "source_name": "SIMPus Politeknik Statistika STIS (Public Anonymized Skripsi Abstracts)",
            "source_kind": "simpus_public_rest_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "sha256": "",
            "checksums": {},
            "license_status": "bps_public_metadata",
            "source_url": "https://simpus.stis.ac.id/koleksi",
            "processing_status": "failed" if warnings else "empty",
            "record_count": 0,
            "warnings": warnings,
        })
        return

    records_sha = atomic_write_jsonl(records_path, records, required_keys=("document_id", "family_id", "text", "source"))
    facts_sha = atomic_write_jsonl(facts_path, facts, required_keys=("document_id", "family_id", "title", "abstract"))

    by_lang: dict[str, int] = {}
    for r in records:
        by_lang[r["language"]] = by_lang.get(r["language"], 0) + 1

    manifest = {
        "source_id": "simpus_stis",
        "source_name": "SIMPus Politeknik Statistika STIS (Public Anonymized Skripsi Abstracts)",
        "source_kind": "simpus_public_rest_api",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sha256": records_sha,
        "checksums": {"records.jsonl": records_sha, "simpus_facts.jsonl": facts_sha},
        "license_status": "bps_public_metadata",
        "source_url": "https://simpus.stis.ac.id/koleksi",
        "processing_status": "partial" if warnings else "acquired",
        "catalog_total_skripsi": catalog_total,
        "unique_theses_kept": len(facts),
        "record_count": len(records),
        "by_language": by_lang,
        "warnings": warnings,
    }
    atomic_write_json(manifest_path, manifest)
    print(
        f"Acquired simpus_stis: theses={len(facts)}/{catalog_total}, chunks={len(records)}, "
        f"langs={by_lang}, sha256={records_sha[:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
