#!/usr/bin/env python3
"""
Stage 1 acquisition: fetch Indonesian public BPS Press Releases (BRS),
Publications (abstracts + optional PDF full text), Strategic Indicators,
BPS News, and Official Glossary via BPS Web API v1 (`https://webapi.bps.go.id/v1/api/`).

Zero hardcoded credentials: pass `--api-key` or set `$env:BPS_API_KEY`.
Never stores API keys in `records.jsonl`, `source_manifest.json`, or logs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import html
import io
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

BASE_URL = "https://webapi.bps.go.id/v1/api"
USER_AGENT = "AllstatsAI-Research/0.2 (Indonesian Statistical Foundation Model)"

DOMAIN_NAMES = {
    "0000": "Nasional (BPS Pusat)",
    "1100": "Provinsi Aceh",
    "1200": "Provinsi Sumatera Utara",
    "3100": "Provinsi DKI Jakarta",
    "3200": "Provinsi Jawa Barat",
    "3300": "Provinsi Jawa Tengah",
    "3400": "Provinsi DI Yogyakarta",
    "3500": "Provinsi Jawa Timur",
    "5100": "Provinsi Bali",
    "6400": "Provinsi Kalimantan Timur",
    "6409": "Kabupaten Penajam Paser Utara",
    "7300": "Provinsi Sulawesi Selatan",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "#" * width + "]"
    frac = max(0.0, min(1.0, done / float(total)))
    filled = int(round(frac * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def print_prog(tag: str, done: int, total: int, t0: float, extra: str = "") -> None:
    dt = max(time.perf_counter() - t0, 1e-6)
    rate = done / dt
    eta = max(0.0, (total - done) / max(rate, 1e-6)) if total > 0 else 0.0
    pct = (100.0 * done) / max(1, total)
    tail = f" | {extra}" if extra else ""
    print(
        f"  {tag} {fmt_bar(done, total)} {pct:5.1f}% ({done}/{total}) | ETA {eta:.1f}s{tail}",
        flush=True,
    )


def clean_html_text(raw: Optional[str]) -> str:
    if not raw:
        return ""
    txt = html.unescape(str(raw))
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</p\s*>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    # Strip public institutional BPS emails so public colophon/news pages stay clean
    txt = re.sub(r"\b[\w.+-]+@(?:[\w-]+\.)?bps\.go\.id\b", "", txt, flags=re.IGNORECASE)
    txt = txt.replace("\r", " ")
    return re.sub(r"\s+", " ", txt).strip()


def extract_year(date_str: Optional[str]) -> Optional[str]:
    if not date_str:
        return None
    m = re.search(r"(20\d{2}|19\d{2})", str(date_str))
    return m.group(1) if m else None


def fetch_json(url: str, timeout: int = 20, retries: int = 2) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and data.get("status") == "OK":
                    return data
                return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            return None
    return None


def fetch_bytes(url: str, timeout: int = 25, max_bytes: int = 12 * 1024 * 1024) -> Optional[bytes]:
    if not url or not url.startswith("http"):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return None
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                return None
            return data
    except Exception:
        return None


def extract_pdf_narrative_chunks(
    pdf_bytes: bytes, max_pages: int = 35, chunk_chars: int = 1800
) -> List[str]:
    pages_text: List[str] = []
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for idx, page in enumerate(doc):
            if idx >= max_pages:
                break
            pages_text.append(page.get_text("text"))
        doc.close()
    except ImportError:
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(pdf_bytes))
            for idx, page in enumerate(reader.pages):
                if idx >= max_pages:
                    break
                pages_text.append(page.extract_text() or "")
        except Exception:
            return []
    except Exception:
        return []

    clean_paras: List[str] = []
    for raw_page in pages_text:
        p = re.sub(r"\b[\w.+-]+@(?:[\w-]+\.)?bps\.go\.id\b", "", raw_page, flags=re.IGNORECASE)
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) < 200:
            continue
        low = p.lower()
        if "daftar isi" in low or "katalog bps" in low or "isbn:" in low or "issn:" in low:
            if low.count("....") >= 2 or len(p) < 450:
                continue
        alpha = sum(1 for c in p if c.isalpha())
        if (alpha / float(len(p))) < 0.55:
            continue
        clean_paras.append(p)

    chunks: List[str] = []
    cur = ""
    for para in clean_paras:
        if len(cur) + len(para) + 1 <= chunk_chars:
            cur = f"{cur} {para}".strip()
        else:
            if len(cur) >= 220:
                chunks.append(cur)
            if len(para) <= chunk_chars:
                cur = para
            else:
                start = 0
                while start < len(para):
                    end = min(len(para), start + chunk_chars)
                    if end < len(para):
                        dot = para.rfind(". ", start + chunk_chars // 2, end)
                        if dot != -1:
                            end = dot + 1
                    seg = para[start:end].strip()
                    if len(seg) >= 200:
                        chunks.append(seg)
                    start = end
                cur = ""
    if len(cur) >= 220:
        chunks.append(cur)
    return chunks


def make_record(
    document_id: str,
    family_id: str,
    text: str,
    topic: str,
    scheme: str,
    domain: str,
    source: str,
    source_url: Optional[str],
    indicator: Optional[str] = None,
    reference_period: Optional[str] = None,
    unit: Optional[str] = None,
    code: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "document_id": document_id,
        "family_id": family_id,
        "text": text,
        "language": "id",
        "topic": topic,
        "indicator": indicator,
        "region_code": domain,
        "region_name": DOMAIN_NAMES.get(domain, f"Domain BPS {domain}"),
        "reference_period": reference_period,
        "unit": unit,
        "population": None,
        "source": source,
        "source_url": source_url,
        "license_status": "bps_open_data",
        "scheme": scheme,
        "code": code,
    }


def _process_pdf_job(
    job: Tuple[str, str, str, str, str, Optional[str], str],
    max_pages_per_pdf: int,
) -> List[Dict[str, Any]]:
    pdf_url, fam_id, scheme, dom, title, year, item_id = job
    dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
    raw_pdf = fetch_bytes(pdf_url)
    if not raw_pdf:
        return []
    chunks = extract_pdf_narrative_chunks(raw_pdf, max_pages=max_pages_per_pdf)
    out = []
    for c_idx, chunk_txt in enumerate(chunks):
        doc_id = f"{scheme}:{dom}:{item_id}:p{c_idx}"
        labeled = (
            f"{title} ({dom_label}): {chunk_txt}"
            if c_idx == 0
            else f"Lanjutan {title}: {chunk_txt}"
        )
        out.append(
            make_record(
                document_id=doc_id,
                family_id=fam_id,
                text=labeled,
                topic="brs_publikasi_bps",
                scheme=scheme,
                domain=dom,
                source=f"BPS PDF ({dom_label})",
                source_url=None,
                indicator=title[:120] if title else None,
                reference_period=year,
                code=item_id,
            )
        )
    return out


def load_key_from_env_file(env_path: Path, var_name: str = "BPS_API_KEY") -> str:
    if not env_path.exists() or not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = line.strip().lstrip("\ufeff")
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() == var_name:
            return v.strip().strip('"').strip("'")
    return ""


def discover_province_domains(api_key: str) -> Dict[str, str]:
    url = f"{BASE_URL}/domain/type/prov/key/{api_key}/"
    res = fetch_json(url, timeout=20, retries=2)
    found: Dict[str, str] = {}
    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2 and isinstance(res["data"][1], list):
        for item in res["data"][1]:
            raw_did = str(item.get("domain_id") or "").strip()
            if not raw_did:
                continue
            did = raw_did.zfill(4)
            dname = clean_html_text(item.get("domain_name"))
            found[did] = dname or f"Domain {did}"
    return found


def verbalize_dynamic_table(
    dom: str, dom_label: str, var_meta: Dict[str, Any], payload: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Converts BPS Query Builder composite-key payload into clean Indonesian prose + numeric facts."""
    var_info = payload.get("var") or [var_meta]
    v0 = var_info[0] if isinstance(var_info, list) and var_info else var_meta
    var_id = str(v0.get("val") or var_meta.get("var_id") or "").strip()
    title = clean_html_text(v0.get("label") or var_meta.get("title"))
    unit = clean_html_text(v0.get("unit") or var_meta.get("unit"))
    subj = clean_html_text(v0.get("subj") or var_meta.get("sub_name") or "Statistik Resmi BPS")
    if not var_id or not title:
        return [], []

    vervars = payload.get("vervar") or []
    turvars = payload.get("turvar") or [{"val": 0, "label": ""}]
    tahuns = payload.get("tahun") or []
    turtahuns = payload.get("turtahun") or [{"val": 0, "label": ""}]
    datacontent = payload.get("datacontent") or {}
    if not isinstance(datacontent, dict) or not datacontent:
        return [], []

    # Sort years chronologically when numeric labels are present
    def _yr_key(t: Dict[str, Any]) -> Tuple[int, str]:
        lbl = str(t.get("label") or "").strip()
        if lbl.isdigit():
            return (int(lbl), lbl)
        m = re.search(r"\b(19\d{2}|20\d{2})\b", lbl)
        return (int(m.group(1)), lbl) if m else (0, lbl)

    tahuns_sorted = sorted(tahuns, key=_yr_key)[-6:]
    prose_recs: List[Dict[str, Any]] = []
    num_facts: List[Dict[str, Any]] = []

    for vv in vervars[:20]:
        vv_id = str(vv.get("val") or "")
        vv_lbl = clean_html_text(vv.get("label")) or dom_label
        for tv in turvars[:4]:
            tv_id = str(tv.get("val") or "0")
            tv_lbl = clean_html_text(tv.get("label"))
            if tv_lbl.lower() in ("tidak ada", "none", "-"):
                tv_lbl = ""
            pts: List[Tuple[str, float]] = []
            for th in tahuns_sorted:
                th_id = str(th.get("val") or "")
                th_lbl = clean_html_text(th.get("label"))
                for tt in turtahuns[:4]:
                    tt_id = str(tt.get("val") or "0")
                    tt_lbl = clean_html_text(tt.get("label"))
                    if tt_lbl.lower() in ("tahun", "tidak ada", "-"):
                        tt_lbl = ""
                    ckey = f"{vv_id}{var_id}{tv_id}{th_id}{tt_id}"
                    if ckey not in datacontent or datacontent[ckey] is None:
                        continue
                    try:
                        val_f = float(datacontent[ckey])
                    except (TypeError, ValueError):
                        continue
                    period_lbl = f"{tt_lbl} {th_lbl}".strip() if tt_lbl else th_lbl
                    pts.append((period_lbl, val_f))

            if len(pts) < 2:
                continue
            unit_txt = f" {unit}" if unit else ""
            cat_txt = f" kategori {tv_lbl}" if tv_lbl else ""
            series_desc = ", ".join(f"periode {p} sebesar {v:g}{unit_txt}" for p, v in pts[-5:])
            p_prev, v_prev = pts[-2]
            p_last, v_last = pts[-1]
            diff = v_last - v_prev
            trend_txt = (
                f"Terjadi perubahan dari {p_prev} ({v_prev:g}{unit_txt}) ke {p_last} ({v_last:g}{unit_txt}) "
                f"sebesar {diff:+g}{unit_txt}"
            )
            if abs(v_prev) > 1e-9:
                pct = (diff / abs(v_prev)) * 100.0
                trend_txt += f" (atau {pct:+.2f} persen)"
            trend_txt += "."

            body = (
                f"Data Statistik Resmi BPS {dom_label} ({subj}) untuk indikator {title}{cat_txt} "
                f"pada {vv_lbl} mencatat: {series_desc}. {trend_txt}"
            )
            doc_id = f"bps_dyn:{dom}:{var_id}:{vv_id}:{tv_id}"
            fam_id = f"dyn:{dom}:{var_id}:{vv_id}"
            prose_recs.append(
                make_record(
                    document_id=doc_id,
                    family_id=fam_id,
                    text=body,
                    topic="data_dinamis_bps",
                    scheme="bps_dinamis",
                    domain=dom,
                    source=f"BPS Tabel Dinamis ({dom_label})",
                    source_url=None,
                    indicator=title[:120],
                    reference_period=extract_year(p_last),
                    unit=unit or None,
                    code=var_id,
                )
            )
            num_facts.append(
                {
                    "document_id": doc_id,
                    "domain_label": dom_label,
                    "subject": subj,
                    "indicator": title,
                    "entity": vv_lbl,
                    "category": tv_lbl,
                    "unit": unit,
                    "points": pts[-5:],
                }
            )
    return prose_recs, num_facts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire Indonesian BPS BRS, Publications, Indicators, Static/Dynamic Tables, News, Glossary & PDFs"
    )
    parser.add_argument("--api-key", default=os.getenv("BPS_API_KEY", ""))
    parser.add_argument("--env-file", default="", help="Optional .env file containing BPS_API_KEY (never logged)")
    parser.add_argument("--domains", default="0000,6400,6409")
    parser.add_argument("--all-provinces", action="store_true", help="Auto-discover all BPS provinces + 0000 + 6409")
    parser.add_argument("--preset-v3", action="store_true", help="Massive v0.3 preset (38 provinces, static/dynamic tables, 450 PDFs)")
    parser.add_argument("--brs-pages", type=int, default=5)
    parser.add_argument("--pub-pages", type=int, default=5)
    parser.add_argument("--ind-pages", type=int, default=3)
    parser.add_argument("--news-pages", type=int, default=4)
    parser.add_argument("--statictable-pages", type=int, default=0)
    parser.add_argument("--dyn-vars", type=int, default=0, help="Dynamic Query Builder variables to verbalize per domain")
    parser.add_argument("--glosarium-pages", type=int, default=10)
    parser.add_argument("--extract-pdf", action="store_true")
    parser.add_argument("--max-pdfs", type=int, default=12)
    parser.add_argument("--max-pages-per-pdf", type=int, default=35)
    parser.add_argument("--pdf-workers", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.08)
    parser.add_argument("--out", type=Path, default=Path("data/raw/bps_webapi"))
    parser.add_argument("--dyn-out", type=Path, default=Path("data/raw/bps_dynamic_verbalized"))
    args = parser.parse_args()

    api_key = args.api_key.strip()
    if not api_key and args.env_file:
        api_key = load_key_from_env_file(Path(args.env_file)).strip()
    if not api_key:
        raise SystemExit("Error: BPS_API_KEY tidak ditemukan. Set $env:BPS_API_KEY, --api-key, atau --env-file.")

    if args.preset_v3:
        args.all_provinces = True
        args.brs_pages = max(args.brs_pages, 10)
        args.pub_pages = max(args.pub_pages, 10)
        args.ind_pages = max(args.ind_pages, 4)
        args.news_pages = max(args.news_pages, 4)
        args.statictable_pages = max(args.statictable_pages, 4)
        args.dyn_vars = max(args.dyn_vars, 8)
        args.glosarium_pages = max(args.glosarium_pages, 15)
        args.extract_pdf = True
        args.max_pdfs = max(args.max_pdfs, 320)
        args.max_pages_per_pdf = max(args.max_pages_per_pdf, 40)
        args.pdf_workers = max(args.pdf_workers, 6)
        args.delay = min(args.delay, 0.05)

    domains = [
        d.strip().zfill(4) if d.strip().isdigit() else d.strip()
        for d in args.domains.split(",")
        if d.strip()
    ]
    if args.all_provinces:
        prov_map = discover_province_domains(api_key)
        if prov_map:
            DOMAIN_NAMES.update(prov_map)
            merged = ["0000"] + sorted(k for k in prov_map if k != "0000") + ["6409"]
            seen_d = set()
            domains = [d for d in merged if not (d in seen_d or seen_d.add(d))]

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    manifest_path = args.out / "source_manifest.json"

    records: List[Dict[str, Any]] = []
    dyn_records: List[Dict[str, Any]] = []
    dyn_facts: List[Dict[str, Any]] = []
    brs_pdfs: List[Tuple[str, str, str, str, str, Optional[str], str]] = []
    pub_pdfs: List[Tuple[str, str, str, str, str, Optional[str], str]] = []
    seen_ids: set[str] = set()

    print(
        f"=== BPS Web API Acquisition (domains={len(domains)}, brs_pages={args.brs_pages}, "
        f"pub_pages={args.pub_pages}, statictable={args.statictable_pages}, dyn_vars={args.dyn_vars}, "
        f"extract_pdf={args.extract_pdf}, max_pdfs={args.max_pdfs}) ===",
        flush=True,
    )

    # 1. Berita Resmi Statistik (BRS / Press Release)
    if args.brs_pages > 0:
        t_brs = time.perf_counter()
        total_brs_tasks = len(domains) * args.brs_pages
        brs_step = 0
        for dom in domains:
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            max_pages = args.brs_pages
            for page in range(1, args.brs_pages + 1):
                if page <= max_pages:
                    url = f"{BASE_URL}/list/model/pressrelease/domain/{dom}/lang/ind/page/{page}/key/{api_key}/"
                    res = fetch_json(url)
                    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.brs_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            brs_id = str(item.get("brs_id", "")).strip()
                            if not brs_id:
                                continue
                            abstr = clean_html_text(item.get("abstract"))
                            pdf_url = str(item.get("pdf") or "").strip()
                            dobj: Dict[str, Any] = {}
                            if len(abstr) < 40 or (args.extract_pdf and not pdf_url.startswith("http")):
                                vurl = f"{BASE_URL}/view/domain/{dom}/model/pressrelease/lang/ind/id/{brs_id}/key/{api_key}/"
                                detail = fetch_json(vurl)
                                if detail and isinstance(detail.get("data"), dict):
                                    dobj = detail["data"]
                                time.sleep(args.delay)
                            title = clean_html_text(dobj.get("title") or item.get("title"))
                            subj = clean_html_text(
                                dobj.get("subj") or item.get("subj") or "Berita Resmi Statistik"
                            )
                            abstr = clean_html_text(dobj.get("abstract")) or abstr
                            rl_date = clean_html_text(dobj.get("rl_date") or item.get("rl_date"))
                            year = extract_year(rl_date)
                            body = (
                                f"Berita Resmi Statistik (BRS) BPS {dom_label}: {title} "
                                f"(Rilis: {rl_date}, Subjek: {subj}). {abstr}"
                            ).strip()
                            doc_id = f"bps_brs:{dom}:{brs_id}"
                            fam_id = f"brs:{dom}:{brs_id}"
                            if len(body) >= 40 and doc_id not in seen_ids:
                                seen_ids.add(doc_id)
                                records.append(
                                    make_record(
                                        document_id=doc_id,
                                        family_id=fam_id,
                                        text=body,
                                        topic="brs_publikasi_bps",
                                        scheme="bps_brs",
                                        domain=dom,
                                        source=f"BPS BRS ({dom_label})",
                                        source_url=f"https://webapi.bps.go.id/v1/api/view/domain/{dom}/model/pressrelease/lang/ind/id/{brs_id}/",
                                        indicator=title[:120] if title else None,
                                        reference_period=year,
                                        code=brs_id,
                                    )
                                )
                            pdf_url = str(dobj.get("pdf") or pdf_url).strip()
                            if args.extract_pdf and pdf_url.startswith("http"):
                                brs_pdfs.append(
                                    (pdf_url, fam_id, "bps_brs_pdf", dom, title, year, brs_id)
                                )
                brs_step += 1
                print_prog("[BRS]", brs_step, total_brs_tasks, t_brs, f"recs={len(records)}")
                time.sleep(args.delay)

    # 2. Publikasi BPS
    if args.pub_pages > 0:
        t_pub = time.perf_counter()
        total_pub_tasks = len(domains) * args.pub_pages
        pub_step = 0
        for dom in domains:
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            max_pages = args.pub_pages
            for page in range(1, args.pub_pages + 1):
                if page <= max_pages:
                    url = f"{BASE_URL}/list/model/publication/domain/{dom}/lang/ind/page/{page}/key/{api_key}/"
                    res = fetch_json(url)
                    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.pub_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            pub_id = str(item.get("pub_id", "")).strip()
                            if not pub_id:
                                continue
                            abstr = clean_html_text(item.get("abstract"))
                            pdf_url = str(item.get("pdf") or "").strip()
                            dobj: Dict[str, Any] = {}
                            if len(abstr) < 40 or (args.extract_pdf and not pdf_url.startswith("http")):
                                vurl = f"{BASE_URL}/view/domain/{dom}/model/publication/lang/ind/id/{pub_id}/key/{api_key}/"
                                detail = fetch_json(vurl)
                                if detail and isinstance(detail.get("data"), dict):
                                    dobj = detail["data"]
                                time.sleep(args.delay)
                            title = clean_html_text(dobj.get("title") or item.get("title"))
                            abstr = clean_html_text(dobj.get("abstract")) or abstr
                            rl_date = clean_html_text(dobj.get("rl_date") or item.get("rl_date"))
                            kat = clean_html_text(dobj.get("kat_no") or item.get("kat_no"))
                            issn = clean_html_text(dobj.get("issn") or item.get("issn"))
                            year = extract_year(rl_date)
                            meta_bits = [
                                b
                                for b in [
                                    f"Rilis: {rl_date}" if rl_date else "",
                                    f"Katalog: {kat}" if kat else "",
                                    f"ISSN/ISBN: {issn}" if issn else "",
                                ]
                                if b
                            ]
                            meta_str = f" ({', '.join(meta_bits)})" if meta_bits else ""
                            body = f"Publikasi BPS {dom_label}: {title}{meta_str}. {abstr}".strip()
                            doc_id = f"bps_pub:{dom}:{pub_id}"
                            fam_id = f"pub:{dom}:{pub_id}"
                            if len(body) >= 40 and doc_id not in seen_ids:
                                seen_ids.add(doc_id)
                                records.append(
                                    make_record(
                                        document_id=doc_id,
                                        family_id=fam_id,
                                        text=body,
                                        topic="brs_publikasi_bps",
                                        scheme="bps_pub",
                                        domain=dom,
                                        source=f"BPS Publikasi ({dom_label})",
                                        source_url=f"https://webapi.bps.go.id/v1/api/view/domain/{dom}/model/publication/lang/ind/id/{pub_id}/",
                                        indicator=title[:120] if title else None,
                                        reference_period=year,
                                        code=pub_id,
                                    )
                                )
                            pdf_url = str(dobj.get("pdf") or pdf_url).strip()
                            if args.extract_pdf and pdf_url.startswith("http"):
                                pub_pdfs.append(
                                    (pdf_url, fam_id, "bps_pub_pdf", dom, title, year, pub_id)
                                )
                pub_step += 1
                print_prog("[Publikasi]", pub_step, total_pub_tasks, t_pub, f"recs={len(records)}")
                time.sleep(args.delay)

    # 3. Indikator Strategis
    if args.ind_pages > 0:
        t_ind = time.perf_counter()
        total_ind_tasks = len(domains) * args.ind_pages
        ind_step = 0
        for dom in domains:
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            max_pages = args.ind_pages
            for page in range(1, args.ind_pages + 1):
                if page <= max_pages:
                    url = f"{BASE_URL}/list/model/indicators/domain/{dom}/lang/ind/page/{page}/key/{api_key}/"
                    res = fetch_json(url)
                    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.ind_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            iid = str(item.get("indicator_id") or item.get("id") or "").strip()
                            title = clean_html_text(item.get("title") or item.get("name"))
                            name = clean_html_text(item.get("name"))
                            val = clean_html_text(item.get("value"))
                            unit = clean_html_text(item.get("unit"))
                            src_svy = clean_html_text(item.get("data_source"))
                            sub_csa = clean_html_text(item.get("csa_subject"))
                            year = extract_year(name) or extract_year(title)
                            if not title:
                                continue
                            parts = [f"Indikator Strategis BPS {dom_label}: {title}."]
                            if sub_csa:
                                parts.append(f"Subjek: {sub_csa}.")
                            if val:
                                u_part = f" {unit}" if unit else ""
                                p_part = f" pada periode {name}" if name else ""
                                parts.append(f"Nilai resmi tercatat sebesar {val}{u_part}{p_part}.")
                            if src_svy:
                                parts.append(f"Sumber kegiatan: {src_svy}.")
                            body = " ".join(parts).strip()
                            iid_fallback = hashlib.blake2b(title.encode("utf-8"), digest_size=6).hexdigest()
                            doc_id = f"bps_ind:{dom}:{iid or iid_fallback}"
                            fam_id = f"ind:{dom}:{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')[:50]}"
                            if len(body) >= 35 and doc_id not in seen_ids:
                                seen_ids.add(doc_id)
                                records.append(
                                    make_record(
                                        document_id=doc_id,
                                        family_id=fam_id,
                                        text=body,
                                        topic="indikator_strategis_bps",
                                        scheme="bps_indikator",
                                        domain=dom,
                                        source=f"BPS Indikator Strategis ({dom_label})",
                                        source_url=None,
                                        indicator=title[:120],
                                        reference_period=year,
                                        unit=unit or None,
                                        code=iid or None,
                                    )
                                )
                ind_step += 1
                print_prog("[Indikator]", ind_step, total_ind_tasks, t_ind, f"recs={len(records)}")
                time.sleep(args.delay)

    # 4. Berita BPS (`news`)
    if args.news_pages > 0:
        t_news = time.perf_counter()
        total_news_tasks = len(domains) * args.news_pages
        news_step = 0
        for dom in domains:
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            max_pages = args.news_pages
            for page in range(1, args.news_pages + 1):
                if page <= max_pages:
                    url = f"{BASE_URL}/list/model/news/domain/{dom}/lang/ind/page/{page}/key/{api_key}/"
                    res = fetch_json(url)
                    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.news_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            nid = str(item.get("news_id") or "").strip()
                            if not nid:
                                continue
                            news_body = clean_html_text(item.get("news"))
                            dobj: Dict[str, Any] = {}
                            if len(news_body) < 40:
                                vurl = f"{BASE_URL}/view/domain/{dom}/model/news/lang/ind/id/{nid}/key/{api_key}/"
                                detail = fetch_json(vurl)
                                if detail and isinstance(detail.get("data"), dict):
                                    dobj = detail["data"]
                                time.sleep(args.delay)
                            title = clean_html_text(dobj.get("title") or item.get("title"))
                            news_body = clean_html_text(dobj.get("news")) or news_body
                            rl_date = clean_html_text(dobj.get("rl_date") or item.get("rl_date"))
                            cat = clean_html_text(dobj.get("newscat_name") or item.get("newscat_name"))
                            year = extract_year(rl_date)
                            cat_str = f", Kategori: {cat}" if cat else ""
                            body = (
                                f"Berita BPS {dom_label}: {title} (Tanggal: {rl_date}{cat_str}). {news_body}"
                            ).strip()
                            doc_id = f"bps_news:{dom}:{nid}"
                            fam_id = f"news:{dom}:{nid}"
                            if len(body) >= 40 and doc_id not in seen_ids:
                                seen_ids.add(doc_id)
                                records.append(
                                    make_record(
                                        document_id=doc_id,
                                        family_id=fam_id,
                                        text=body,
                                        topic="berita_bps",
                                        scheme="bps_news",
                                        domain=dom,
                                        source=f"BPS Berita ({dom_label})",
                                        source_url=f"https://webapi.bps.go.id/v1/api/view/domain/{dom}/model/news/lang/ind/id/{nid}/",
                                        indicator=title[:120] if title else None,
                                        reference_period=year,
                                        code=nid,
                                    )
                                )
                news_step += 1
                print_prog("[Berita]", news_step, total_news_tasks, t_news, f"recs={len(records)}")
                time.sleep(args.delay)

    # 5. Glosarium Statistik Resmi BPS
    if args.glosarium_pages > 0:
        t_glos = time.perf_counter()
        max_g_pages = args.glosarium_pages
        for page in range(1, args.glosarium_pages + 1):
            if page > max_g_pages:
                break
            url = f"{BASE_URL}/list/model/glosarium/page/{page}/perpage/50/key/{api_key}/"
            res = fetch_json(url)
            if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2:
                if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                    max_g_pages = min(args.glosarium_pages, int(res["data"][0]["pages"]))
                for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                    gid = str(item.get("id") or "").strip()
                    title = clean_html_text(item.get("title") or item.get("word"))
                    desc = clean_html_text(item.get("desc") or item.get("description"))
                    if not title or len(desc) < 15:
                        continue
                    body = f"Glosarium Statistik BPS: {title}. {desc}".strip()
                    gid_fallback = hashlib.blake2b(title.encode("utf-8"), digest_size=6).hexdigest()
                    doc_id = f"bps_glos:{gid or gid_fallback}"
                    fam_id = f"glos:{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')[:50]}"
                    if len(body) >= 35 and doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        records.append(
                            make_record(
                                document_id=doc_id,
                                family_id=fam_id,
                                text=body,
                                topic="glosarium_bps",
                                scheme="bps_glosarium",
                                domain="0000",
                                source="BPS Glosarium Resmi",
                                source_url=None,
                                indicator=title[:120],
                                code=gid or None,
                            )
                        )
            print_prog("[Glosarium]", page, max_g_pages, t_glos, f"recs={len(records)}")
            time.sleep(args.delay)

    # 5B. Tabel Statis (`statictable`)
    if args.statictable_pages > 0:
        t_st = time.perf_counter()
        total_st = len(domains) * args.statictable_pages
        st_step = 0
        for dom in domains:
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            max_pages = args.statictable_pages
            for page in range(1, args.statictable_pages + 1):
                if page <= max_pages:
                    url = f"{BASE_URL}/list/model/statictable/domain/{dom}/lang/ind/page/{page}/key/{api_key}/"
                    res = fetch_json(url)
                    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.statictable_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            tid = str(item.get("table_id") or item.get("id") or "").strip()
                            title = clean_html_text(item.get("title"))
                            subj = clean_html_text(item.get("subj") or "Statistik Resmi BPS")
                            upd = clean_html_text(item.get("updt_date") or item.get("cr_date"))
                            if not tid or not title:
                                continue
                            year = extract_year(upd) or extract_year(title)
                            body = (
                                f"Tabel Statis BPS {dom_label} ({subj}): {title}"
                                + (f" (Diperbarui: {upd})." if upd else ".")
                            )
                            doc_id = f"bps_st:{dom}:{tid}"
                            if len(body) >= 35 and doc_id not in seen_ids:
                                seen_ids.add(doc_id)
                                records.append(
                                    make_record(
                                        document_id=doc_id,
                                        family_id=f"st:{dom}:{tid}",
                                        text=body,
                                        topic="tabel_statis_bps",
                                        scheme="bps_statictable",
                                        domain=dom,
                                        source=f"BPS Tabel Statis ({dom_label})",
                                        source_url=None,
                                        indicator=title[:120],
                                        reference_period=year,
                                        code=tid,
                                    )
                                )
                st_step += 1
                if st_step == 1 or st_step % 10 == 0 or st_step == total_st:
                    print_prog("[Statictable]", st_step, total_st, t_st, f"recs={len(records)}")
                time.sleep(args.delay)

    # 5C. Data Dinamis Query Builder (Verbalized Prose + Structured Numeric Facts)
    if args.dyn_vars > 0:
        t_dyn = time.perf_counter()
        seen_dyn: set[str] = set()
        for d_idx, dom in enumerate(domains, 1):
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            var_url = f"{BASE_URL}/list/model/var/domain/{dom}/lang/ind/page/1/key/{api_key}/"
            vres = fetch_json(var_url)
            var_list = (
                vres["data"][1]
                if (vres and isinstance(vres.get("data"), list) and len(vres["data"]) >= 2 and isinstance(vres["data"][1], list))
                else []
            )
            for vitem in var_list[: args.dyn_vars]:
                vid = str(vitem.get("var_id") or "").strip()
                if not vid:
                    continue
                th_url = f"{BASE_URL}/list/model/th/domain/{dom}/var/{vid}/lang/ind/key/{api_key}/"
                thres = fetch_json(th_url)
                th_rows = (
                    thres["data"][1]
                    if (thres and isinstance(thres.get("data"), list) and len(thres["data"]) >= 2 and isinstance(thres["data"][1], list))
                    else []
                )
                def _th_sort_key(x: Dict[str, Any]) -> Tuple[int, str]:
                    raw = str(x.get("th") or x.get("th_id") or "").strip()
                    m = re.search(r"(\d+)", raw)
                    return (int(m.group(1)), raw) if m else (0, raw)
                th_sorted = sorted(th_rows, key=_th_sort_key)[-3:]
                merged_payload: Optional[Dict[str, Any]] = None
                for th_item in th_sorted:
                    th_id = str(th_item.get("th_id") or "").strip()
                    if not th_id:
                        continue
                    durl = f"{BASE_URL}/list/model/data/domain/{dom}/var/{vid}/th/{th_id}/lang/ind/key/{api_key}/"
                    dres = fetch_json(durl)
                    if isinstance(dres, dict) and isinstance(dres.get("datacontent"), dict) and dres["datacontent"]:
                        if merged_payload is None:
                            merged_payload = dict(dres)
                            merged_payload["tahun"] = list(dres.get("tahun") or [])
                            merged_payload["datacontent"] = dict(dres["datacontent"])
                        else:
                            seen_th = {str(t.get("val")) for t in merged_payload["tahun"]}
                            for t in (dres.get("tahun") or []):
                                if str(t.get("val")) not in seen_th:
                                    merged_payload["tahun"].append(t)
                                    seen_th.add(str(t.get("val")))
                            merged_payload["datacontent"].update(dres["datacontent"])
                    time.sleep(args.delay)
                if merged_payload:
                    p_recs, n_facts = verbalize_dynamic_table(dom, dom_label, vitem, merged_payload)
                    for r in p_recs:
                        if r["document_id"] not in seen_dyn:
                            seen_dyn.add(r["document_id"])
                            dyn_records.append(r)
                    dyn_facts.extend(n_facts)
                time.sleep(args.delay)
            if d_idx == 1 or d_idx % 5 == 0 or d_idx == len(domains):
                print_prog("[Dinamis]", d_idx, len(domains), t_dyn, f"dyn_recs={len(dyn_records)}")

    # 6. Parallel PDF full-text extraction (balanced across BRS & Publications)
    if args.extract_pdf and (brs_pdfs or pub_pdfs):
        interleaved: List[Tuple[str, str, str, str, str, Optional[str], str]] = []
        for a, b in zip_longest(brs_pdfs, pub_pdfs):
            if a is not None:
                interleaved.append(a)
            if b is not None:
                interleaved.append(b)
        chosen_pdfs = interleaved[: max(0, args.max_pdfs)]
        t_pdf = time.perf_counter()
        pdf_chunks_added = 0
        workers = max(1, min(8, args.pdf_workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_process_pdf_job, job, args.max_pages_per_pdf) for job in chosen_pdfs
            ]
            for done_idx, fut in enumerate(as_completed(futs), 1):
                try:
                    chunk_recs = fut.result()
                except Exception:
                    chunk_recs = []
                for cr in chunk_recs:
                    if cr["document_id"] not in seen_ids:
                        seen_ids.add(cr["document_id"])
                        records.append(cr)
                        pdf_chunks_added += 1
                if done_idx == 1 or done_idx % 4 == 0 or done_idx == len(chosen_pdfs):
                    print_prog(
                        "[PDF]", done_idx, len(chosen_pdfs), t_pdf, f"chunks={pdf_chunks_added}"
                    )

    if records or not records_path.exists():
        total_chars = 0
        with records_path.open("w", encoding="utf-8", newline="\n") as out_f:
            for rec in records:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_chars += len(rec["text"])

        sha = sha256_file(records_path)
        manifest = {
            "source_id": "bps_webapi",
            "source_name": "BPS Web API v1 (BRS, Publikasi, Indikator Strategis, Berita, Glosarium & PDF Publik)",
            "source_kind": "official_rest_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": "1.1.0",
            "sha256": sha,
            "license_status": "bps_open_data",
            "source_url": "https://webapi.bps.go.id/documentation/",
            "processing_status": "acquired",
            "record_count": len(records),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print(
            f"Acquired bps_webapi: records={len(records):,}, chars={total_chars:,}, sha256={sha[:16]}... -> {records_path}",
            flush=True,
        )

    if dyn_records:
        args.dyn_out.mkdir(parents=True, exist_ok=True)
        dyn_rec_path = args.dyn_out / "records.jsonl"
        dyn_facts_path = args.dyn_out / "structured_facts.jsonl"
        dyn_man_path = args.dyn_out / "source_manifest.json"
        with dyn_rec_path.open("w", encoding="utf-8", newline="\n") as df:
            for r in dyn_records:
                df.write(json.dumps(r, ensure_ascii=False) + "\n")
        with dyn_facts_path.open("w", encoding="utf-8", newline="\n") as ff:
            for fct in dyn_facts:
                ff.write(json.dumps(fct, ensure_ascii=False) + "\n")
        dyn_sha = sha256_file(dyn_rec_path)
        dyn_man = {
            "source_id": "bps_dynamic_verbalized",
            "source_name": "BPS Query Builder Dynamic Data (Verbalized Indonesian Statistical Prose)",
            "source_kind": "official_rest_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": "1.0.0",
            "sha256": dyn_sha,
            "license_status": "bps_open_data",
            "source_url": "https://webapi.bps.go.id/documentation/",
            "processing_status": "acquired",
            "record_count": len(dyn_records),
        }
        dyn_man_path.write_text(json.dumps(dyn_man, indent=2), encoding="utf-8")
        print(
            f"Acquired bps_dynamic_verbalized: records={len(dyn_records):,}, facts={len(dyn_facts):,} -> {dyn_rec_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
