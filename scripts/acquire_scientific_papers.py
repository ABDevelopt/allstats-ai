"""Acquire open-access scientific papers & abstracts (focus: BPS Indonesia data & statistics).

Sources:
1. OpenAlex Works API (https://api.openalex.org/works) filtered strictly to CC-BY / CC-BY-SA / CC0
   open-access works with abstracts, prioritizing empirical studies citing Badan Pusat Statistik,
   Susenas, Sakernas, PDRB, IPM, PODES, Sensus Penduduk/Ekonomi/Pertanian, NTP, & statistical methodology.
2. Europe PMC REST API (https://www.ebi.ac.uk/europepmc/webservices/rest/search) filtered strictly to
   CC-BY / CC0 open-access works mentioning BPS / SUSENAS / SAKERNAS / Indonesia statistics.

Outputs (under --out, default data/raw/scientific_papers_bps):
- records.jsonl      : Rust pipeline compatible RawRecord rows with verified licenses
- paper_facts.jsonl  : Structured paper metadata + abstract facts for SFT/reasoning generation
- source_manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

from _acquire_common import (
    atomic_write_json,
    atomic_write_jsonl,
    detect_bps_entities,
    fetch_json,
    has_valid_existing_output,
    looks_indonesian,
    normalize_license,
    normalize_ws,
    sanitize_pii,
)

DEFAULT_OUT = Path("data/raw/scientific_papers_bps")

# OpenAlex query specs: (query_tag, openalex_filter, lang_override, target_cap)
OPENALEX_SPECS: list[tuple[str, str, str | None, int]] = [
    ("bps_core_id", 'abstract.search:"Badan Pusat Statistik",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 280),
    ("bps_susenas_id", 'abstract.search:"Susenas",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 180),
    ("bps_sakernas_id", 'abstract.search:"Sakernas",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 100),
    ("bps_pdrb_id", 'abstract.search:"PDRB",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 180),
    ("bps_ipm_id", 'abstract.search:"Indeks Pembangunan Manusia",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 140),
    ("bps_sensus_id", 'abstract.search:"Sensus Penduduk",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 100),
    ("bps_ntp_id", 'abstract.search:"Nilai Tukar Petani",has_abstract:true,language:id,best_oa_location.license:cc-by|cc-by-sa|cc0', "id", 80),
    ("bps_core_en", 'abstract.search:"Badan Pusat Statistik",has_abstract:true,language:en,best_oa_location.license:cc-by|cc-by-sa|cc0', "en", 180),
    ("stat_sae_en", 'abstract.search:"small area estimation",has_abstract:true,language:en,best_oa_location.license:cc-by|cc-by-sa|cc0', "en", 90),
    ("stat_survey_en", 'abstract.search:"complex survey sampling",has_abstract:true,language:en,best_oa_location.license:cc-by|cc-by-sa|cc0', "en", 80),
]

EPMC_QUERIES: list[tuple[str, str, int]] = [
    ("epmc_bps", '("Badan Pusat Statistik" OR "SUSENAS" OR "SAKERNAS") AND OPEN_ACCESS:Y', 80),
    ("epmc_ind_stat", '("Central Bureau of Statistics Indonesia" OR "Indonesian Family Life Survey") AND OPEN_ACCESS:Y', 60),
]


def _reconstruct_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    """Reconstructs clean abstract text from OpenAlex inverted index."""
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ""
    pos_tokens: list[tuple[int, str]] = []
    for tok, positions in inv_idx.items():
        if not isinstance(positions, list) or not tok:
            continue
        for pos in positions:
            try:
                pos_tokens.append((int(pos), str(tok)))
            except (TypeError, ValueError):
                continue
    if not pos_tokens:
        return ""
    pos_tokens.sort(key=lambda x: x[0])
    joined = " ".join(t for _, t in pos_tokens)
    joined = re.sub(r"\s+([,.;:!?%)\]])", r"\1", joined)
    joined = re.sub(r"([(\[])\s+", r"\1", joined)
    return normalize_ws(joined)


def _strip_jats_tags(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    return normalize_ws(txt)


def _build_paper_doc_text(
    title: str,
    abstract: str,
    *,
    year: int | str | None,
    journal: str,
    doi_or_url: str,
    concepts: list[str],
    entities: list[str],
    lang: str,
) -> str:
    meta_parts: list[str] = []
    if journal:
        meta_parts.append(f"Jurnal/Sumber: {journal}" if lang == "id" else f"Journal/Source: {journal}")
    if year:
        meta_parts.append(f"Tahun: {year}" if lang == "id" else f"Year: {year}")
    if concepts:
        meta_parts.append(("Bidang: " if lang == "id" else "Topics: ") + ", ".join(concepts[:5]))
    if entities:
        meta_parts.append(("Fokus Data BPS/Statistik: " if lang == "id" else "BPS/Statistical Scope: ") + ", ".join(entities[:5]))
    if doi_or_url:
        meta_parts.append(f"Referensi: {doi_or_url}")
    header = " | ".join(meta_parts)
    if lang == "id":
        return f"Artikel Ilmiah: {title}\n{header}\n\nAbstrak:\n{abstract}".strip()
    return f"Scientific Paper: {title}\n{header}\n\nAbstract:\n{abstract}".strip()


def fetch_openalex_papers(
    max_scale: float = 1.0,
    delay: float = 0.12,
    retries: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Fetches open-licensed OpenAlex works matching BPS and statistical queries."""
    records: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_keys: set[str] = set()

    for tag, flt, lang_override, base_cap in OPENALEX_SPECS:
        cap = max(5, int(round(base_cap * max_scale)))
        fetched_for_tag = 0
        page = 1
        while fetched_for_tag < cap:
            per_page = min(100, max(25, (cap - fetched_for_tag) + 15))
            params = {
                "filter": flt,
                "sort": "cited_by_count:desc",
                "per-page": per_page,
                "page": page,
                "select": "id,doi,title,publication_year,language,cited_by_count,primary_location,best_oa_location,concepts,abstract_inverted_index",
            }
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            try:
                data = fetch_json(url, retries=retries, timeout=25)
            except Exception as exc:
                warnings.append(f"openalex:{tag}:page{page}: {type(exc).__name__}: {exc}")
                break

            results = data.get("results") or []
            if not results:
                break

            for w in results:
                if fetched_for_tag >= cap:
                    break
                oa_id = str(w.get("id") or "").split("/")[-1].strip()
                title = sanitize_pii(normalize_ws(str(w.get("title") or "")))
                abstract = sanitize_pii(_reconstruct_abstract(w.get("abstract_inverted_index")))
                if not oa_id or len(title) < 15 or len(abstract) < 140:
                    continue

                best_oa = w.get("best_oa_location") or {}
                prim = w.get("primary_location") or {}
                lic = normalize_license(best_oa.get("license") or prim.get("license"))
                if lic not in ("cc_by_4_0", "cc_by_sa_4_0", "public_domain"):
                    continue

                dedup_key = (str(w.get("doi") or "").strip().lower() or title.lower()[:120])
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                lang_raw = str(w.get("language") or lang_override or "id").lower()
                lang = "id" if looks_indonesian(f"{title} {abstract}") else ("en" if lang_raw == "en" else "id")
                journal = sanitize_pii(normalize_ws(str((prim.get("source") or {}).get("display_name") or "")))
                year = w.get("publication_year")
                concepts = [
                    normalize_ws(str(c.get("display_name") or ""))
                    for c in (w.get("concepts") or [])
                    if float(c.get("score") or 0.0) >= 0.30 and c.get("display_name")
                ][:6]
                combined = f"{title}. {abstract}"
                entities = detect_bps_entities(combined)
                src_url = str(w.get("doi") or best_oa.get("landing_page_url") or w.get("id") or "").strip()

                text = _build_paper_doc_text(
                    title,
                    abstract,
                    year=year,
                    journal=journal,
                    doi_or_url=src_url,
                    concepts=concepts,
                    entities=entities,
                    lang=lang,
                )
                doc_id = f"paper_oa_{oa_id}"
                fam_id = f"paper:{oa_id}"
                scheme = "scientific_bps_paper" if ("bps_" in tag or entities) else "scientific_stat_paper"
                records.append({
                    "document_id": doc_id,
                    "family_id": fam_id,
                    "text": text,
                    "language": lang,
                    "topic": f"artikel_ilmiah_{tag}",
                    "indicator": entities[0] if entities else None,
                    "region_code": None,
                    "region_name": "Indonesia" if lang == "id" or "bps" in tag else None,
                    "reference_period": str(year) if year else None,
                    "unit": None,
                    "population": None,
                    "source": "OpenAlex Scientific Papers (OA)",
                    "source_url": src_url or "https://api.openalex.org",
                    "license_status": lic,
                    "scheme": scheme,
                    "code": oa_id,
                })
                facts.append({
                    "document_id": doc_id,
                    "family_id": fam_id,
                    "title": title,
                    "abstract": abstract,
                    "year": year,
                    "journal": journal,
                    "language": lang,
                    "bps_entities": entities,
                    "topics": concepts,
                    "source_url": src_url,
                    "license_status": lic,
                    "cited_by_count": int(w.get("cited_by_count") or 0),
                })
                fetched_for_tag += 1

            page += 1
            if page > 6:
                break
            time.sleep(max(0.0, delay))

    return records, facts, warnings


def fetch_europepmc_papers(
    max_scale: float = 1.0,
    delay: float = 0.15,
    retries: int = 3,
    seen_titles: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Fetches open-licensed abstracts from Europe PMC REST API."""
    records: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen = seen_titles if seen_titles is not None else set()

    for tag, query, base_cap in EPMC_QUERIES:
        cap = max(5, int(round(base_cap * max_scale)))
        params = {
            "query": query,
            "resultType": "core",
            "pageSize": min(100, cap * 2),
            "format": "json",
            "sort": "CITED desc",
        }
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(params)
        try:
            data = fetch_json(url, retries=retries, timeout=25)
        except Exception as exc:
            warnings.append(f"epmc:{tag}: {type(exc).__name__}: {exc}")
            continue

        added = 0
        for it in (data.get("resultList") or {}).get("result") or []:
            if added >= cap:
                break
            lic = normalize_license(str(it.get("license") or ""))
            if lic not in ("cc_by_4_0", "cc_by_sa_4_0", "public_domain"):
                continue
            eid = str(it.get("pmcid") or it.get("id") or "").strip()
            title = sanitize_pii(normalize_ws(str(it.get("title") or "")))
            abstract = sanitize_pii(_strip_jats_tags(str(it.get("abstractText") or "")))
            if not eid or len(title) < 15 or len(abstract) < 140:
                continue
            tkey = title.lower()[:120]
            if tkey in seen:
                continue
            seen.add(tkey)

            lang = "id" if looks_indonesian(f"{title} {abstract}") else "en"
            journal = sanitize_pii(normalize_ws(str(((it.get("journalInfo") or {}).get("journal") or {}).get("title") or "")))
            year = it.get("pubYear")
            entities = detect_bps_entities(f"{title}. {abstract}")
            doi = str(it.get("doi") or "").strip()
            src_url = f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/MED/{eid}"

            text = _build_paper_doc_text(
                title,
                abstract,
                year=year,
                journal=journal,
                doi_or_url=src_url,
                concepts=[],
                entities=entities,
                lang=lang,
            )
            doc_id = f"paper_epmc_{eid}"
            fam_id = f"paper:epmc:{eid}"
            records.append({
                "document_id": doc_id,
                "family_id": fam_id,
                "text": text,
                "language": lang,
                "topic": f"artikel_ilmiah_{tag}",
                "indicator": entities[0] if entities else None,
                "region_code": None,
                "region_name": "Indonesia",
                "reference_period": str(year) if year else None,
                "unit": None,
                "population": None,
                "source": "Europe PMC Open Access",
                "source_url": src_url,
                "license_status": lic,
                "scheme": "scientific_bps_paper",
                "code": eid,
            })
            facts.append({
                "document_id": doc_id,
                "family_id": fam_id,
                "title": title,
                "abstract": abstract,
                "year": year,
                "journal": journal,
                "language": lang,
                "bps_entities": entities,
                "topics": [],
                "source_url": src_url,
                "license_status": lic,
                "cited_by_count": int(it.get("citedByCount") or 0),
            })
            added += 1
        time.sleep(max(0.0, delay))

    return records, facts, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire open-licensed scientific papers (BPS & statistics)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scale", type=float, default=1.0, help="Scaling factor for paper fetch quotas (e.g. 0.25..2.0)")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.12)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    facts_path = args.out / "paper_facts.jsonl"
    manifest_path = args.out / "source_manifest.json"

    oa_recs, oa_facts, oa_warns = fetch_openalex_papers(max_scale=args.scale, delay=args.delay, retries=args.retries)
    seen_titles = {str(f["title"]).lower()[:120] for f in oa_facts}
    ep_recs, ep_facts, ep_warns = fetch_europepmc_papers(
        max_scale=args.scale, delay=args.delay, retries=args.retries, seen_titles=seen_titles
    )

    records = oa_recs + ep_recs
    facts = oa_facts + ep_facts
    warnings = oa_warns + ep_warns
    for w in warnings:
        print(f"WARN {w}", flush=True)

    if not records:
        if has_valid_existing_output(records_path, manifest_path):
            print(f"WARN scientific_papers_bps acquired 0 new records; keeping existing {args.out}", flush=True)
            return
        atomic_write_json(manifest_path, {
            "source_id": "scientific_papers_bps",
            "source_name": "Open-Access Scientific Papers using BPS Data & Statistical Methodology",
            "source_kind": "openalex_epmc_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "sha256": "",
            "checksums": {},
            "license_status": "cc_by_4_0",
            "source_url": "https://api.openalex.org/works",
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
        "source_id": "scientific_papers_bps",
        "source_name": "Open-Access Scientific Papers using BPS Data & Statistical Methodology",
        "source_kind": "openalex_epmc_api",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sha256": records_sha,
        "checksums": {"records.jsonl": records_sha, "paper_facts.jsonl": facts_sha},
        "license_status": "cc_by_4_0",
        "source_url": "https://api.openalex.org/works",
        "processing_status": "partial" if warnings else "acquired",
        "record_count": len(records),
        "facts_count": len(facts),
        "by_language": by_lang,
        "warnings": warnings,
    }
    atomic_write_json(manifest_path, manifest)
    print(
        f"Acquired scientific_papers_bps: records={len(records)} (oa={len(oa_recs)}, epmc={len(ep_recs)}), "
        f"langs={by_lang}, sha256={records_sha[:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
