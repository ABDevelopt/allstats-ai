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
import math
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


def _id_str(val: Any, default: str = "") -> str:
    if val is None or isinstance(val, bool):
        return default
    s = str(val).strip()
    return s if s != "" else default


def _sanitize_url(url: str, api_key: str = "") -> str:
    cleaned = str(url or "")
    if api_key:
        cleaned = cleaned.replace(api_key, "***")
    return re.sub(r"/key/[^/]+/", "/key/***/", cleaned)


def _stage_jsonl(
    path: Path, rows: List[Dict[str, Any]], required_keys: Tuple[str, ...]
) -> Tuple[Path, str]:
    if not rows:
        raise ValueError(f"Refusing to write empty JSONL to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ValueError(f"Row {idx} for {path.name} is not a dict")
                for key in required_keys:
                    val = row.get(key)
                    if val is None or (isinstance(val, str) and not val.strip()):
                        raise ValueError(f"Row {idx} for {path.name} missing required key {key!r}")
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if tmp_path.stat().st_size == 0:
            raise ValueError(f"Temp file {tmp_path} is empty")
        with tmp_path.open("r", encoding="utf-8") as vf:
            count = 0
            for line in vf:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    raise ValueError(f"Validated line in {path.name} is not a JSON object")
                count += 1
            if count != len(rows):
                raise ValueError(f"Validated line count mismatch for {path.name}: {count} != {len(rows)}")
        return tmp_path, sha256_file(tmp_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _stage_json(path: Path, payload: Dict[str, Any]) -> Path:
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Refusing to write invalid JSON manifest to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        raw_text = json.dumps(payload, indent=2, ensure_ascii=False)
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(raw_text)
            f.flush()
            os.fsync(f.fileno())
        if tmp_path.stat().st_size == 0:
            raise ValueError(f"Temp manifest {tmp_path} is empty")
        parsed = json.loads(tmp_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Temp manifest {tmp_path} is not a JSON object")
        return tmp_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_jsonl(
    path: Path, rows: List[Dict[str, Any]], required_keys: Tuple[str, ...]
) -> str:
    tmp_path, sha = _stage_jsonl(path, rows, required_keys)
    try:
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return sha


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = _stage_json(path, payload)
    try:
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _has_valid_existing_dataset(
    records_path: Path, manifest_path: Path, extra_files: Tuple[Path, ...] = ()
) -> bool:
    if not records_path.exists() or not manifest_path.exists():
        return False
    if records_path.stat().st_size <= 0:
        return False
    for ef in extra_files:
        if not ef.exists() or ef.stat().st_size <= 0:
            return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(manifest, dict):
        return False
    if manifest.get("processing_status") not in ("acquired", "partial"):
        return False
    rec_count = manifest.get("record_count")
    if not isinstance(rec_count, int) or rec_count <= 0:
        return False
    if manifest.get("sha256") != sha256_file(records_path):
        return False
    checksums = manifest.get("checksums")
    if isinstance(checksums, dict):
        for ef in extra_files:
            expected = checksums.get(ef.name)
            if not expected or expected != sha256_file(ef):
                return False
    return True


def clean_html_text(raw: Any) -> str:
    if raw is None or isinstance(raw, bool):
        return ""
    txt = html.unescape(str(raw))
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</p\s*>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    # Strip public institutional BPS emails so public colophon/news pages stay clean
    txt = re.sub(r"\b[\w.+-]+@(?:[\w-]+\.)?bps\.go\.id\b", "", txt, flags=re.IGNORECASE)
    txt = txt.replace("\r", " ")
    return re.sub(r"\s+", " ", txt).strip()


def extract_year(date_str: Any) -> Optional[str]:
    if date_str is None or isinstance(date_str, bool):
        return None
    m = re.search(r"(20\d{2}|19\d{2})", str(date_str))
    return m.group(1) if m else None


def fetch_json(
    url: str, timeout: int = 20, retries: int = 2, api_key: str = ""
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_err: Optional[str] = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and data.get("status") == "OK":
                    return data, None
                api_status = data.get("status") if isinstance(data, dict) else type(data).__name__
                return None, f"api_status={api_status} url={_sanitize_url(url, api_key)}"
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = f"{type(exc).__name__}: {_sanitize_url(str(exc), api_key)}"
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            return None, last_err
    return None, last_err


def fetch_bytes(
    url: str, timeout: int = 25, max_bytes: int = 12 * 1024 * 1024
) -> Tuple[Optional[bytes], Optional[str]]:
    if not url or not url.startswith("http"):
        return None, "invalid_url"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return None, f"content_too_large:{cl}"
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                return None, f"payload_exceeds_max_bytes:{max_bytes}"
            if not data:
                return None, "empty_response"
            return data, None
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def extract_pdf_narrative_chunks_with_status(
    pdf_bytes: bytes, max_pages: int = 35, chunk_chars: int = 1800
) -> Tuple[List[str], Optional[str]]:
    pages_text: List[str] = []
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            for idx, page in enumerate(doc):
                if idx >= max_pages:
                    break
                pages_text.append(page.get_text("text"))
        finally:
            doc.close()
    except ImportError:
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(pdf_bytes))
            for idx, page in enumerate(reader.pages):
                if idx >= max_pages:
                    break
                pages_text.append(page.extract_text() or "")
        except Exception as exc:
            return [], f"pypdf_error:{type(exc).__name__}:{exc}"
    except Exception as exc:
        return [], f"fitz_error:{type(exc).__name__}:{exc}"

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
    if not chunks:
        return [], "no_narrative_chunks"
    return chunks, None


def extract_pdf_narrative_chunks(
    pdf_bytes: bytes, max_pages: int = 35, chunk_chars: int = 1800
) -> List[str]:
    chunks, _ = extract_pdf_narrative_chunks_with_status(
        pdf_bytes, max_pages=max_pages, chunk_chars=chunk_chars
    )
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
    published_year: Optional[str] = None,
    unit: Optional[str] = None,
    code: Optional[str] = None,
    source_kind: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "document_id": document_id,
        "family_id": family_id,
        "text": text,
        "language": "id",
        "topic": topic,
        "indicator": indicator,
        "region_code": domain,
        "region_name": DOMAIN_NAMES.get(domain, f"Domain BPS {domain}"),
        "reference_period": reference_period,
        "published_year": published_year,
        "unit": unit,
        "population": None,
        "source": source,
        "source_url": source_url,
        "license_status": "bps_open_data",
        "scheme": scheme,
        "code": code,
    }
    if source_kind is not None:
        rec["source_kind"] = source_kind
    if metadata is not None:
        rec["metadata"] = metadata
    return rec


def _download_pdf_job(
    job: Tuple[str, str, str, str, str, Optional[str], Optional[str], str],
) -> Tuple[Tuple[str, str, str, str, str, Optional[str], Optional[str], str], Optional[bytes], Optional[str]]:
    pdf_url = job[0]
    raw_pdf, err = fetch_bytes(pdf_url)
    return job, raw_pdf, err


def _build_pdf_records(
    job: Tuple[str, str, str, str, str, Optional[str], Optional[str], str],
    chunks: List[str],
) -> List[Dict[str, Any]]:
    _pdf_url, fam_id, scheme, dom, title, ref_year, pub_year, item_id = job
    dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
    out: List[Dict[str, Any]] = []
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
                reference_period=ref_year,
                published_year=pub_year,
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
    res, _ = fetch_json(url, timeout=20, retries=2, api_key=api_key)
    found: Dict[str, str] = {}
    if res and isinstance(res.get("data"), list) and len(res["data"]) >= 2 and isinstance(res["data"][1], list):
        for item in res["data"][1]:
            raw_did = _id_str(item.get("domain_id"))
            if not raw_did:
                continue
            did = raw_did.zfill(4)
            dname = clean_html_text(item.get("domain_name"))
            found[did] = dname or f"Domain {did}"
    return found


_MONTH_PATTERNS: Tuple[Tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:januari|jan)\b"), 1),
    (re.compile(r"\b(?:februari|pebruari|feb)\b"), 2),
    (re.compile(r"\b(?:maret|mar)\b"), 3),
    (re.compile(r"\b(?:april|apr)\b"), 4),
    (re.compile(r"\b(?:mei|may)\b"), 5),
    (re.compile(r"\b(?:juni|jun)\b"), 6),
    (re.compile(r"\b(?:juli|jul)\b"), 7),
    (re.compile(r"\b(?:agustus|agu|agt|aug)\b"), 8),
    (re.compile(r"\b(?:september|sept|sep)\b"), 9),
    (re.compile(r"\b(?:oktober|okt|oct)\b"), 10),
    (re.compile(r"\b(?:november|nopember|nov|nop)\b"), 11),
    (re.compile(r"\b(?:desember|des|dec)\b"), 12),
)

_ROMAN_TO_INT = {"i": 1, "ii": 2, "iii": 3, "iv": 4}


def _parse_year_num(th: Dict[str, Any]) -> int:
    lbl = clean_html_text(th.get("label"))
    m = re.search(r"\b(19\d{2}|20\d{2})\b", lbl)
    if m:
        return int(m.group(1))
    if lbl.isdigit():
        return int(lbl)
    th_id = _id_str(th.get("val"))
    if th_id.isdigit():
        return int(th_id)
    return 0


def _parse_subperiod_key(tt: Dict[str, Any]) -> Tuple[int, int]:
    tt_id = _id_str(tt.get("val"), "0")
    lbl = clean_html_text(tt.get("label")).lower()

    # Check month names first (earliest match handles multi-month ranges like "Januari-Februari")
    best_pos: Optional[int] = None
    best_month: Optional[int] = None
    for pat, m_num in _MONTH_PATTERNS:
        m = pat.search(lbl)
        if m and (best_pos is None or m.start() < best_pos):
            best_pos = m.start()
            best_month = m_num
    if best_month is not None:
        return (1, best_month)

    # Quarterly labels (Triwulan I..IV, Kuartal 1..4, TW, Q1..Q4)
    qm = re.search(r"\b(?:triwulan|kuartal|tw|q)\s*[-.:]?\s*(iv|iii|ii|i|[1-4])\b", lbl)
    if qm:
        tok = qm.group(1)
        return (1, _ROMAN_TO_INT.get(tok) or int(tok))

    # Semester / Subround labels
    sm = re.search(r"\b(?:semester|smt)\s*[-.:]?\s*(ii|i|[12])\b", lbl)
    if sm:
        tok = sm.group(1)
        return (1, _ROMAN_TO_INT.get(tok) or int(tok))

    srm = re.search(r"\b(?:subround|sr)\s*[-.:]?\s*(iii|ii|i|[1-3])\b", lbl)
    if srm:
        tok = srm.group(1)
        return (1, _ROMAN_TO_INT.get(tok) or int(tok))

    # Annual / summary labels should come after subperiods within the same year
    if lbl in ("", "-", "tidak ada", "none", "tahun", "tahunan", "annual", "total", "jumlah"):
        if tt_id.isdigit() and int(tt_id) > 0:
            return (2, int(tt_id))
        if lbl in ("tahun", "tahunan", "annual", "total"):
            return (2, 99)
        return (0, 0)

    if tt_id.isdigit() and int(tt_id) > 0:
        return (1, int(tt_id))

    nm = re.search(r"(\d+)", lbl)
    if nm:
        return (1, int(nm.group(1)))
    return (0, 0)


def _merge_dimension_by_id(
    existing: List[Dict[str, Any]], incoming: Any
) -> List[Dict[str, Any]]:
    if not isinstance(incoming, list):
        return existing
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for item in existing:
        if not isinstance(item, dict):
            continue
        dim_id = _id_str(item.get("val"))
        if dim_id == "":
            continue
        if dim_id not in merged:
            order.append(dim_id)
        merged[dim_id] = dict(item)
    for item in incoming:
        if not isinstance(item, dict):
            continue
        dim_id = _id_str(item.get("val"))
        if dim_id == "":
            continue
        if dim_id not in merged:
            order.append(dim_id)
            merged[dim_id] = dict(item)
        else:
            # Prefer non-empty label from later responses while preserving ID
            in_lbl = clean_html_text(item.get("label"))
            cur_lbl = clean_html_text(merged[dim_id].get("label"))
            if in_lbl or not cur_lbl:
                merged[dim_id] = dict(item)
    return [merged[k] for k in order]


def verbalize_dynamic_table(
    dom: str,
    dom_label: str,
    var_meta: Dict[str, Any],
    payload: Dict[str, Any],
    max_vervars: int = 20,
    max_turvars: int = 4,
    max_periods: int = 6,
    coverage_out: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Converts BPS Query Builder composite-key payload into clean Indonesian prose + numeric facts."""
    var_info = payload.get("var") or [var_meta]
    v0 = var_info[0] if isinstance(var_info, list) and var_info else var_meta
    var_id = _id_str(v0.get("val")) or _id_str(var_meta.get("var_id"))
    title = clean_html_text(v0.get("label")) or clean_html_text(var_meta.get("title"))
    unit = clean_html_text(v0.get("unit")) or clean_html_text(var_meta.get("unit"))
    subj = (
        clean_html_text(v0.get("subj"))
        or clean_html_text(var_meta.get("sub_name"))
        or "Statistik Resmi BPS"
    )
    if not var_id or not title:
        return [], []

    vervars = payload.get("vervar") or []
    turvars = payload.get("turvar") or [{"val": 0, "label": ""}]
    tahuns = payload.get("tahun") or []
    turtahuns = payload.get("turtahun") or [{"val": 0, "label": ""}]
    datacontent = payload.get("datacontent") or {}
    if not isinstance(datacontent, dict) or not datacontent:
        return [], []

    selected_vervars = vervars[:max_vervars]
    selected_turvars = turvars[:max_turvars]
    coverage_meta: Dict[str, Any] = {
        "vervar_total": len(vervars),
        "vervar_processed": len(selected_vervars),
        "vervar_limit": max_vervars,
        "vervar_truncated": len(vervars) > max_vervars,
        "turvar_total": len(turvars),
        "turvar_processed": len(selected_turvars),
        "turvar_limit": max_turvars,
        "turvar_truncated": len(turvars) > max_turvars,
        "tahun_total": len(tahuns),
        "turtahun_total": len(turtahuns),
        "periods_limit": max_periods,
    }
    if coverage_out is not None:
        coverage_out.update(coverage_meta)

    pub_year = extract_year(v0.get("last_update") or var_meta.get("last_update"))
    prose_recs: List[Dict[str, Any]] = []
    num_facts: List[Dict[str, Any]] = []

    for vv in selected_vervars:
        vv_id = _id_str(vv.get("val"))
        if vv_id == "":
            continue
        vv_lbl = clean_html_text(vv.get("label")) or dom_label
        for tv in selected_turvars:
            tv_id = _id_str(tv.get("val"), "0")
            tv_lbl = clean_html_text(tv.get("label"))
            if tv_lbl.lower() in ("tidak ada", "none", "-"):
                tv_lbl = ""

            observations: List[Tuple[Tuple[int, int, int, str, str], str, float]] = []
            seen_obs: set[Tuple[str, str]] = set()
            for th in tahuns:
                th_id = _id_str(th.get("val"))
                if th_id == "":
                    continue
                th_lbl = clean_html_text(th.get("label"))
                yr_num = _parse_year_num(th)
                for tt in turtahuns:
                    tt_id = _id_str(tt.get("val"), "0")
                    if (th_id, tt_id) in seen_obs:
                        continue
                    tt_lbl = clean_html_text(tt.get("label"))
                    tt_disp = "" if tt_lbl.lower() in ("tahun", "tidak ada", "-") else tt_lbl
                    ckey = f"{vv_id}{var_id}{tv_id}{th_id}{tt_id}"
                    if ckey not in datacontent or datacontent[ckey] is None:
                        continue
                    try:
                        val_f = float(datacontent[ckey])
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(val_f):
                        continue
                    seen_obs.add((th_id, tt_id))
                    sub_kind, sub_num = _parse_subperiod_key(tt)
                    period_lbl = f"{tt_disp} {th_lbl}".strip() if tt_disp else th_lbl
                    sort_key = (yr_num, sub_kind, sub_num, th_id, tt_id)
                    observations.append((sort_key, period_lbl, val_f))

            observations.sort(key=lambda item: item[0])
            pts = [(p_lbl, val_f) for _, p_lbl, val_f in observations[-max_periods:]]
            if len(pts) < 2:
                continue

            unit_txt = f" {unit}" if unit else ""
            cat_txt = f" kategori {tv_lbl}" if tv_lbl else ""
            series_desc = ", ".join(f"periode {p} sebesar {v:g}{unit_txt}" for p, v in pts)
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
                    reference_period=extract_year(p_last) or (p_last or None),
                    published_year=pub_year,
                    unit=unit or None,
                    code=var_id,
                )
            )
            fact_coverage = dict(coverage_meta)
            fact_coverage["observations_total"] = len(observations)
            fact_coverage["periods_kept"] = len(pts)
            num_facts.append(
                {
                    "document_id": doc_id,
                    "domain_label": dom_label,
                    "subject": subj,
                    "indicator": title,
                    "entity": vv_lbl,
                    "category": tv_lbl,
                    "unit": unit,
                    "points": pts,
                    "coverage": fact_coverage,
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
    parser.add_argument("--preset-v3", action="store_true", help="Massive v0.3 preset (38 provinces, static/dynamic tables, 320+ PDFs)")
    parser.add_argument("--preset-v4", action="store_true", help="Comprehensive v0.4 preset (38 provinces, deeper periods/vervar, 480+ PDFs)")
    parser.add_argument("--dyn-vervars", type=int, default=20, help="Max row entities (vervar) per dynamic variable")
    parser.add_argument("--dyn-turvars", type=int, default=4, help="Max derived subcategories (turvar) per dynamic variable")
    parser.add_argument("--dyn-periods", type=int, default=6, help="Max time periods kept per dynamic series")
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

    if args.preset_v4:
        args.all_provinces = True
        args.brs_pages = max(args.brs_pages, 15)
        args.pub_pages = max(args.pub_pages, 15)
        args.ind_pages = max(args.ind_pages, 6)
        args.news_pages = max(args.news_pages, 6)
        args.statictable_pages = max(args.statictable_pages, 6)
        args.dyn_vars = max(args.dyn_vars, 12)
        args.dyn_vervars = max(args.dyn_vervars, 32)
        args.dyn_turvars = max(args.dyn_turvars, 6)
        args.dyn_periods = max(args.dyn_periods, 10)
        args.glosarium_pages = max(args.glosarium_pages, 20)
        args.extract_pdf = True
        args.max_pdfs = max(args.max_pdfs, 480)
        args.max_pages_per_pdf = max(args.max_pages_per_pdf, 45)
        args.pdf_workers = max(args.pdf_workers, 6)
        args.delay = min(args.delay, 0.05)
    elif args.preset_v3:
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
    brs_pdfs: List[Tuple[str, str, str, str, str, Optional[str], Optional[str], str]] = []
    pub_pdfs: List[Tuple[str, str, str, str, str, Optional[str], Optional[str], str]] = []
    seen_ids: set[str] = set()

    endpoint_status: Dict[str, Dict[str, Any]] = {}
    domain_status: Dict[str, Dict[str, Dict[str, int]]] = {}
    recorded_errors: List[str] = []

    def _rec_status(endpoint: str, dom_code: str, ok: bool, rec_delta: int = 0, err: Optional[str] = None) -> None:
        ep = endpoint_status.setdefault(
            endpoint,
            {"attempted": 0, "succeeded": 0, "failed": 0, "records": 0},
        )
        ep["attempted"] += 1
        if ok:
            ep["succeeded"] += 1
        else:
            ep["failed"] += 1
        ep["records"] += rec_delta
        d_ep = domain_status.setdefault(dom_code, {}).setdefault(
            endpoint,
            {"attempted": 0, "succeeded": 0, "failed": 0, "records": 0},
        )
        d_ep["attempted"] += 1
        if ok:
            d_ep["succeeded"] += 1
        else:
            d_ep["failed"] += 1
        d_ep["records"] += rec_delta
        if not ok and err and len(recorded_errors) < 100:
            recorded_errors.append(f"{endpoint}[{dom_code}]: {err}")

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
                    res, err = fetch_json(url, api_key=api_key)
                    added_here = 0
                    ok = bool(res and isinstance(res.get("data"), list) and len(res["data"]) >= 2)
                    if ok:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.brs_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            brs_id = _id_str(item.get("brs_id"))
                            if not brs_id:
                                continue
                            abstr = clean_html_text(item.get("abstract"))
                            pdf_url = str(item.get("pdf") or "").strip()
                            dobj: Dict[str, Any] = {}
                            if len(abstr) < 40 or (args.extract_pdf and not pdf_url.startswith("http")):
                                vurl = f"{BASE_URL}/view/domain/{dom}/model/pressrelease/lang/ind/id/{brs_id}/key/{api_key}/"
                                detail, _ = fetch_json(vurl, api_key=api_key)
                                if detail and isinstance(detail.get("data"), dict):
                                    dobj = detail["data"]
                                time.sleep(args.delay)
                            title = clean_html_text(dobj.get("title")) or clean_html_text(item.get("title"))
                            subj = (
                                clean_html_text(dobj.get("subj"))
                                or clean_html_text(item.get("subj"))
                                or "Berita Resmi Statistik"
                            )
                            abstr = clean_html_text(dobj.get("abstract")) or abstr
                            rl_date = clean_html_text(dobj.get("rl_date")) or clean_html_text(item.get("rl_date"))
                            pub_year = extract_year(rl_date)
                            ref_period = extract_year(title)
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
                                        reference_period=ref_period,
                                        published_year=pub_year,
                                        code=brs_id,
                                    )
                                )
                                added_here += 1
                            pdf_url = str(dobj.get("pdf") or pdf_url).strip()
                            if args.extract_pdf and pdf_url.startswith("http"):
                                brs_pdfs.append(
                                    (pdf_url, fam_id, "bps_brs_pdf", dom, title, ref_period, pub_year, brs_id)
                                )
                    _rec_status("brs", dom, ok, added_here, err or ("invalid_payload" if not ok else None))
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
                    res, err = fetch_json(url, api_key=api_key)
                    added_here = 0
                    ok = bool(res and isinstance(res.get("data"), list) and len(res["data"]) >= 2)
                    if ok:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.pub_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            pub_id = _id_str(item.get("pub_id"))
                            if not pub_id:
                                continue
                            abstr = clean_html_text(item.get("abstract"))
                            pdf_url = str(item.get("pdf") or "").strip()
                            dobj: Dict[str, Any] = {}
                            if len(abstr) < 40 or (args.extract_pdf and not pdf_url.startswith("http")):
                                vurl = f"{BASE_URL}/view/domain/{dom}/model/publication/lang/ind/id/{pub_id}/key/{api_key}/"
                                detail, _ = fetch_json(vurl, api_key=api_key)
                                if detail and isinstance(detail.get("data"), dict):
                                    dobj = detail["data"]
                                time.sleep(args.delay)
                            title = clean_html_text(dobj.get("title")) or clean_html_text(item.get("title"))
                            abstr = clean_html_text(dobj.get("abstract")) or abstr
                            rl_date = clean_html_text(dobj.get("rl_date")) or clean_html_text(item.get("rl_date"))
                            kat = clean_html_text(dobj.get("kat_no")) or clean_html_text(item.get("kat_no"))
                            issn = clean_html_text(dobj.get("issn")) or clean_html_text(item.get("issn"))
                            pub_year = extract_year(rl_date)
                            ref_period = extract_year(title)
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
                                        reference_period=ref_period,
                                        published_year=pub_year,
                                        code=pub_id,
                                    )
                                )
                                added_here += 1
                            pdf_url = str(dobj.get("pdf") or pdf_url).strip()
                            if args.extract_pdf and pdf_url.startswith("http"):
                                pub_pdfs.append(
                                    (pdf_url, fam_id, "bps_pub_pdf", dom, title, ref_period, pub_year, pub_id)
                                )
                    _rec_status("publication", dom, ok, added_here, err or ("invalid_payload" if not ok else None))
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
                    res, err = fetch_json(url, api_key=api_key)
                    added_here = 0
                    ok = bool(res and isinstance(res.get("data"), list) and len(res["data"]) >= 2)
                    if ok:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.ind_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            iid = _id_str(item.get("indicator_id")) or _id_str(item.get("id"))
                            title = clean_html_text(item.get("title")) or clean_html_text(item.get("name"))
                            name = clean_html_text(item.get("name"))
                            val = clean_html_text(item.get("value"))
                            unit = clean_html_text(item.get("unit"))
                            src_svy = clean_html_text(item.get("data_source"))
                            sub_csa = clean_html_text(item.get("csa_subject"))
                            ref_period = extract_year(name) or extract_year(title)
                            pub_year = extract_year(item.get("updt_date") or item.get("rl_date"))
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
                                        reference_period=ref_period,
                                        published_year=pub_year,
                                        unit=unit or None,
                                        code=iid or None,
                                    )
                                )
                                added_here += 1
                    _rec_status("indicators", dom, ok, added_here, err or ("invalid_payload" if not ok else None))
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
                    res, err = fetch_json(url, api_key=api_key)
                    added_here = 0
                    ok = bool(res and isinstance(res.get("data"), list) and len(res["data"]) >= 2)
                    if ok:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.news_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            nid = _id_str(item.get("news_id"))
                            if not nid:
                                continue
                            news_body = clean_html_text(item.get("news"))
                            dobj: Dict[str, Any] = {}
                            if len(news_body) < 40:
                                vurl = f"{BASE_URL}/view/domain/{dom}/model/news/lang/ind/id/{nid}/key/{api_key}/"
                                detail, _ = fetch_json(vurl, api_key=api_key)
                                if detail and isinstance(detail.get("data"), dict):
                                    dobj = detail["data"]
                                time.sleep(args.delay)
                            title = clean_html_text(dobj.get("title")) or clean_html_text(item.get("title"))
                            news_body = clean_html_text(dobj.get("news")) or news_body
                            rl_date = clean_html_text(dobj.get("rl_date")) or clean_html_text(item.get("rl_date"))
                            cat = clean_html_text(dobj.get("newscat_name")) or clean_html_text(item.get("newscat_name"))
                            pub_year = extract_year(rl_date)
                            ref_period = extract_year(title)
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
                                        reference_period=ref_period,
                                        published_year=pub_year,
                                        code=nid,
                                    )
                                )
                                added_here += 1
                    _rec_status("news", dom, ok, added_here, err or ("invalid_payload" if not ok else None))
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
            res, err = fetch_json(url, api_key=api_key)
            added_here = 0
            ok = bool(res and isinstance(res.get("data"), list) and len(res["data"]) >= 2)
            if ok:
                if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                    max_g_pages = min(args.glosarium_pages, int(res["data"][0]["pages"]))
                for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                    gid = _id_str(item.get("id"))
                    title = clean_html_text(item.get("title")) or clean_html_text(item.get("word"))
                    desc = clean_html_text(item.get("desc")) or clean_html_text(item.get("description"))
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
                        added_here += 1
            _rec_status("glosarium", "0000", ok, added_here, err or ("invalid_payload" if not ok else None))
            print_prog("[Glosarium]", page, max_g_pages, t_glos, f"recs={len(records)}")
            time.sleep(args.delay)

    # 5B. Tabel Statis (`statictable` — metadata only, no numeric cell values)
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
                    res, err = fetch_json(url, api_key=api_key)
                    added_here = 0
                    ok = bool(res and isinstance(res.get("data"), list) and len(res["data"]) >= 2)
                    if ok:
                        if isinstance(res["data"][0], dict) and res["data"][0].get("pages"):
                            max_pages = min(args.statictable_pages, int(res["data"][0]["pages"]))
                        for item in (res["data"][1] if isinstance(res["data"][1], list) else []):
                            tid = _id_str(item.get("table_id")) or _id_str(item.get("id"))
                            title = clean_html_text(item.get("title"))
                            subj = clean_html_text(item.get("subj") or "Statistik Resmi BPS")
                            upd = clean_html_text(item.get("updt_date") or item.get("cr_date"))
                            if not tid or not title:
                                continue
                            pub_year = extract_year(upd)
                            ref_period = extract_year(title)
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
                                        reference_period=ref_period,
                                        published_year=pub_year,
                                        code=tid,
                                        source_kind="metadata_only",
                                        metadata={
                                            "metadata_only": True,
                                            "updated_date": upd or None,
                                        },
                                    )
                                )
                                added_here += 1
                    _rec_status("statictable", dom, ok, added_here, err or ("invalid_payload" if not ok else None))
                st_step += 1
                if st_step == 1 or st_step % 10 == 0 or st_step == total_st:
                    print_prog("[Statictable]", st_step, total_st, t_st, f"recs={len(records)}")
                time.sleep(args.delay)

    # 5C. Data Dinamis Query Builder (Verbalized Prose + Structured Numeric Facts)
    dyn_coverage_summary: Dict[str, Any] = {
        "vervar_limit": int(args.dyn_vervars),
        "turvar_limit": int(args.dyn_turvars),
        "periods_limit": int(args.dyn_periods),
        "variables_processed": 0,
        "vervar_truncated_vars": 0,
        "turvar_truncated_vars": 0,
    }
    if args.dyn_vars > 0:
        t_dyn = time.perf_counter()
        seen_dyn: set[str] = set()
        for d_idx, dom in enumerate(domains, 1):
            dom_label = DOMAIN_NAMES.get(dom, f"Domain {dom}")
            var_url = f"{BASE_URL}/list/model/var/domain/{dom}/lang/ind/page/1/key/{api_key}/"
            vres, verr = fetch_json(var_url, api_key=api_key)
            var_ok = bool(
                vres and isinstance(vres.get("data"), list) and len(vres["data"]) >= 2 and isinstance(vres["data"][1], list)
            )
            _rec_status("dynamic_var", dom, var_ok, 0, verr or ("invalid_payload" if not var_ok else None))
            var_list = vres["data"][1] if var_ok else []
            for vitem in var_list[: args.dyn_vars]:
                vid = _id_str(vitem.get("var_id"))
                if not vid:
                    continue
                th_url = f"{BASE_URL}/list/model/th/domain/{dom}/var/{vid}/lang/ind/key/{api_key}/"
                thres, th_err = fetch_json(th_url, api_key=api_key)
                th_ok = bool(
                    thres and isinstance(thres.get("data"), list) and len(thres["data"]) >= 2 and isinstance(thres["data"][1], list)
                )
                _rec_status("dynamic_th", dom, th_ok, 0, th_err or ("invalid_payload" if not th_ok else None))
                th_rows = thres["data"][1] if th_ok else []

                def _th_sort_key(x: Dict[str, Any]) -> Tuple[int, str]:
                    raw = _id_str(x.get("th")) or _id_str(x.get("th_id"))
                    m = re.search(r"(\d+)", raw)
                    return (int(m.group(1)), raw) if m else (0, raw)

                th_sorted = sorted(th_rows, key=_th_sort_key)[-3:]
                merged_payload: Optional[Dict[str, Any]] = None
                for th_item in th_sorted:
                    th_id = _id_str(th_item.get("th_id"))
                    if not th_id:
                        continue
                    durl = f"{BASE_URL}/list/model/data/domain/{dom}/var/{vid}/th/{th_id}/lang/ind/key/{api_key}/"
                    dres, derr = fetch_json(durl, api_key=api_key)
                    d_ok = bool(isinstance(dres, dict) and isinstance(dres.get("datacontent"), dict) and dres["datacontent"])
                    _rec_status("dynamic_data", dom, d_ok, 0, derr or ("empty_datacontent" if not d_ok else None))
                    if d_ok and dres is not None:
                        if merged_payload is None:
                            merged_payload = dict(dres)
                            merged_payload["var"] = list(dres.get("var") or [])
                            merged_payload["vervar"] = _merge_dimension_by_id([], dres.get("vervar") or [])
                            merged_payload["turvar"] = _merge_dimension_by_id([], dres.get("turvar") or [])
                            merged_payload["tahun"] = _merge_dimension_by_id([], dres.get("tahun") or [])
                            merged_payload["turtahun"] = _merge_dimension_by_id([], dres.get("turtahun") or [])
                            merged_payload["datacontent"] = {
                                k: v for k, v in dres["datacontent"].items() if v is not None
                            }
                        else:
                            if dres.get("var"):
                                merged_payload["var"] = _merge_dimension_by_id(
                                    merged_payload.get("var") or [], dres.get("var")
                                )
                            merged_payload["vervar"] = _merge_dimension_by_id(
                                merged_payload.get("vervar") or [], dres.get("vervar") or []
                            )
                            merged_payload["turvar"] = _merge_dimension_by_id(
                                merged_payload.get("turvar") or [], dres.get("turvar") or []
                            )
                            merged_payload["tahun"] = _merge_dimension_by_id(
                                merged_payload.get("tahun") or [], dres.get("tahun") or []
                            )
                            merged_payload["turtahun"] = _merge_dimension_by_id(
                                merged_payload.get("turtahun") or [], dres.get("turtahun") or []
                            )
                            for k, v in dres["datacontent"].items():
                                if v is not None or k not in merged_payload["datacontent"]:
                                    merged_payload["datacontent"][k] = v
                    time.sleep(args.delay)
                if merged_payload:
                    cov: Dict[str, Any] = {}
                    p_recs, n_facts = verbalize_dynamic_table(
                        dom,
                        dom_label,
                        vitem,
                        merged_payload,
                        max_vervars=int(args.dyn_vervars),
                        max_turvars=int(args.dyn_turvars),
                        max_periods=int(args.dyn_periods),
                        coverage_out=cov,
                    )
                    dyn_coverage_summary["variables_processed"] += 1
                    if cov.get("vervar_truncated"):
                        dyn_coverage_summary["vervar_truncated_vars"] += 1
                    if cov.get("turvar_truncated"):
                        dyn_coverage_summary["turvar_truncated_vars"] += 1
                    added_dyn = 0
                    for r, fct in zip(p_recs, n_facts):
                        if r["document_id"] not in seen_dyn:
                            seen_dyn.add(r["document_id"])
                            dyn_records.append(r)
                            dyn_facts.append(fct)
                            added_dyn += 1
                    if added_dyn:
                        _rec_status("dynamic_verbalized", dom, True, added_dyn)
                time.sleep(args.delay)
            if d_idx == 1 or d_idx % 5 == 0 or d_idx == len(domains):
                print_prog("[Dinamis]", d_idx, len(domains), t_dyn, f"dyn_recs={len(dyn_records)}")

    # 6. Parallel PDF download + thread-safe sequential PyMuPDF extraction
    pdf_failures: List[Dict[str, str]] = []
    pdf_summary: Dict[str, Any] = {
        "attempted": 0,
        "downloaded": 0,
        "extracted_docs": 0,
        "chunks_added": 0,
        "failed_count": 0,
    }
    if args.extract_pdf and (brs_pdfs or pub_pdfs):
        interleaved: List[Tuple[str, str, str, str, str, Optional[str], Optional[str], str]] = []
        for a, b in zip_longest(brs_pdfs, pub_pdfs):
            if a is not None:
                interleaved.append(a)
            if b is not None:
                interleaved.append(b)
        chosen_pdfs = interleaved[: max(0, args.max_pdfs)]
        pdf_summary["attempted"] = len(chosen_pdfs)
        t_pdf = time.perf_counter()
        pdf_chunks_added = 0
        workers = max(1, min(8, args.pdf_workers))

        downloaded_jobs: List[Tuple[Tuple[str, str, str, str, str, Optional[str], Optional[str], str], bytes]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_download_pdf_job, job) for job in chosen_pdfs]
            for fut in as_completed(futs):
                try:
                    job, raw_pdf, dl_err = fut.result()
                except Exception as exc:
                    pdf_summary["failed_count"] += 1
                    if len(pdf_failures) < 100:
                        pdf_failures.append({"document": "unknown", "stage": "download", "error": str(exc)})
                    continue
                if not raw_pdf:
                    pdf_summary["failed_count"] += 1
                    _rec_status("pdf", job[3], False, 0, dl_err or "download_failed")
                    if len(pdf_failures) < 100:
                        pdf_failures.append(
                            {
                                "document": f"{job[2]}:{job[3]}:{job[7]}",
                                "url": _sanitize_url(job[0], api_key),
                                "stage": "download",
                                "error": dl_err or "download_failed",
                            }
                        )
                    continue
                downloaded_jobs.append((job, raw_pdf))

        pdf_summary["downloaded"] = len(downloaded_jobs)
        # Extract sequentially so PyMuPDF (`fitz`) is never invoked concurrently across threads
        for done_idx, (job, raw_pdf) in enumerate(downloaded_jobs, 1):
            chunks, parse_err = extract_pdf_narrative_chunks_with_status(
                raw_pdf, max_pages=args.max_pages_per_pdf
            )
            if parse_err:
                pdf_summary["failed_count"] += 1
                _rec_status("pdf", job[3], False, 0, parse_err)
                if len(pdf_failures) < 100:
                    pdf_failures.append(
                        {
                            "document": f"{job[2]}:{job[3]}:{job[7]}",
                            "url": _sanitize_url(job[0], api_key),
                            "stage": "extract",
                            "error": parse_err,
                        }
                    )
            else:
                chunk_recs = _build_pdf_records(job, chunks)
                added_pdf_recs = 0
                for cr in chunk_recs:
                    if cr["document_id"] not in seen_ids:
                        seen_ids.add(cr["document_id"])
                        records.append(cr)
                        pdf_chunks_added += 1
                        added_pdf_recs += 1
                pdf_summary["extracted_docs"] += 1
                _rec_status("pdf", job[3], True, added_pdf_recs)
            if done_idx == 1 or done_idx % 4 == 0 or done_idx == len(downloaded_jobs):
                print_prog(
                    "[PDF]", done_idx, len(downloaded_jobs), t_pdf, f"chunks={pdf_chunks_added}"
                )
        pdf_summary["chunks_added"] = pdf_chunks_added
        if pdf_failures:
            print(
                f"  [PDF] Document failures={pdf_summary['failed_count']} (logged in source_manifest.json)",
                flush=True,
            )

    webapi_endpoints = ("brs", "publication", "indicators", "news", "glosarium", "statictable", "pdf")
    webapi_failed = sum(endpoint_status.get(ep, {}).get("failed", 0) for ep in webapi_endpoints)
    webapi_attempted = sum(endpoint_status.get(ep, {}).get("attempted", 0) for ep in webapi_endpoints)

    if records:
        sha = _atomic_write_jsonl(
            records_path, records, required_keys=("document_id", "family_id", "text", "source")
        )
        total_chars = sum(len(rec["text"]) for rec in records)
        proc_status = "partial" if webapi_failed > 0 else "acquired"
        manifest = {
            "source_id": "bps_webapi",
            "source_name": "BPS Web API v1 (BRS, Publikasi, Indikator Strategis, Berita, Glosarium & PDF Publik)",
            "source_kind": "official_rest_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": "1.2.0",
            "sha256": sha,
            "checksums": {"records.jsonl": sha},
            "license_status": "bps_open_data",
            "source_url": "https://webapi.bps.go.id/documentation/",
            "processing_status": proc_status,
            "record_count": len(records),
            "endpoint_status": {k: endpoint_status[k] for k in sorted(endpoint_status) if k in webapi_endpoints},
            "domain_status": domain_status,
            "pdf_summary": pdf_summary,
            "pdf_failures": pdf_failures,
            "errors": recorded_errors,
            "source_kinds": {"statictable": "metadata_only"},
        }
        _atomic_write_json(manifest_path, manifest)

        print(
            f"Acquired bps_webapi ({proc_status}): records={len(records):,}, chars={total_chars:,}, sha256={sha[:16]}... -> {records_path}",
            flush=True,
        )
    elif webapi_attempted > 0:
        if _has_valid_existing_dataset(records_path, manifest_path):
            print(
                f"WARN bps_webapi produced 0 records (failed_requests={webapi_failed}); preserving existing valid output at {args.out}",
                flush=True,
            )
        else:
            empty_status = "failed" if webapi_failed > 0 else "empty"
            manifest = {
                "source_id": "bps_webapi",
                "source_name": "BPS Web API v1 (BRS, Publikasi, Indikator Strategis, Berita, Glosarium & PDF Publik)",
                "source_kind": "official_rest_api",
                "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "version": "1.2.0",
                "sha256": "",
                "checksums": {},
                "license_status": "bps_open_data",
                "source_url": "https://webapi.bps.go.id/documentation/",
                "processing_status": empty_status,
                "record_count": 0,
                "endpoint_status": {k: endpoint_status[k] for k in sorted(endpoint_status) if k in webapi_endpoints},
                "domain_status": domain_status,
                "pdf_summary": pdf_summary,
                "pdf_failures": pdf_failures,
                "errors": recorded_errors,
            }
            _atomic_write_json(manifest_path, manifest)
            print(
                f"WARN bps_webapi produced 0 records (status={empty_status}, failed_requests={webapi_failed})",
                flush=True,
            )

    dyn_endpoints = ("dynamic_var", "dynamic_th", "dynamic_data", "dynamic_verbalized")
    dyn_failed = sum(endpoint_status.get(ep, {}).get("failed", 0) for ep in dyn_endpoints)
    dyn_rec_path = args.dyn_out / "records.jsonl"
    dyn_facts_path = args.dyn_out / "structured_facts.jsonl"
    dyn_man_path = args.dyn_out / "source_manifest.json"

    if dyn_records and dyn_facts:
        args.dyn_out.mkdir(parents=True, exist_ok=True)
        dyn_rec_tmp: Optional[Path] = None
        dyn_facts_tmp: Optional[Path] = None
        dyn_man_tmp: Optional[Path] = None
        try:
            dyn_rec_tmp, dyn_sha = _stage_jsonl(
                dyn_rec_path, dyn_records, required_keys=("document_id", "family_id", "text", "source")
            )
            dyn_facts_tmp, facts_sha = _stage_jsonl(
                dyn_facts_path, dyn_facts, required_keys=("document_id", "indicator", "points")
            )
            dyn_status = "partial" if dyn_failed > 0 else "acquired"
            dyn_man = {
                "source_id": "bps_dynamic_verbalized",
                "source_name": "BPS Query Builder Dynamic Data (Verbalized Indonesian Statistical Prose)",
                "source_kind": "official_rest_api",
                "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "version": "1.1.0",
                "sha256": dyn_sha,
                "structured_facts_sha256": facts_sha,
                "checksums": {
                    "records.jsonl": dyn_sha,
                    "structured_facts.jsonl": facts_sha,
                },
                "license_status": "bps_open_data",
                "source_url": "https://webapi.bps.go.id/documentation/",
                "processing_status": dyn_status,
                "record_count": len(dyn_records),
                "structured_facts_count": len(dyn_facts),
                "coverage": dyn_coverage_summary,
                "endpoint_status": {k: endpoint_status[k] for k in sorted(endpoint_status) if k in dyn_endpoints},
                "errors": [e for e in recorded_errors if e.startswith("dynamic_")],
            }
            dyn_man_tmp = _stage_json(dyn_man_path, dyn_man)
            os.replace(dyn_rec_tmp, dyn_rec_path)
            dyn_rec_tmp = None
            os.replace(dyn_facts_tmp, dyn_facts_path)
            dyn_facts_tmp = None
            os.replace(dyn_man_tmp, dyn_man_path)
            dyn_man_tmp = None
        finally:
            for leftover in (dyn_rec_tmp, dyn_facts_tmp, dyn_man_tmp):
                if leftover is not None and leftover.exists():
                    leftover.unlink(missing_ok=True)
        print(
            f"Acquired bps_dynamic_verbalized ({dyn_status}): records={len(dyn_records):,}, facts={len(dyn_facts):,}, "
            f"sha256={dyn_sha[:16]}..., facts_sha256={facts_sha[:16]}... -> {dyn_rec_path}",
            flush=True,
        )
    elif args.dyn_vars > 0:
        if _has_valid_existing_dataset(dyn_rec_path, dyn_man_path, extra_files=(dyn_facts_path,)):
            print(
                f"WARN bps_dynamic_verbalized produced 0 records (failed_requests={dyn_failed}); preserving existing valid output at {args.dyn_out}",
                flush=True,
            )
        else:
            empty_dyn_status = "failed" if dyn_failed > 0 else "empty"
            dyn_man = {
                "source_id": "bps_dynamic_verbalized",
                "source_name": "BPS Query Builder Dynamic Data (Verbalized Indonesian Statistical Prose)",
                "source_kind": "official_rest_api",
                "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "version": "1.1.0",
                "sha256": "",
                "structured_facts_sha256": "",
                "checksums": {},
                "license_status": "bps_open_data",
                "source_url": "https://webapi.bps.go.id/documentation/",
                "processing_status": empty_dyn_status,
                "record_count": 0,
                "structured_facts_count": 0,
                "coverage": dyn_coverage_summary,
                "endpoint_status": {k: endpoint_status[k] for k in sorted(endpoint_status) if k in dyn_endpoints},
                "errors": [e for e in recorded_errors if e.startswith("dynamic_")],
            }
            _atomic_write_json(dyn_man_path, dyn_man)
            print(
                f"WARN bps_dynamic_verbalized produced 0 records (status={empty_dyn_status}, failed_requests={dyn_failed})",
                flush=True,
            )


if __name__ == "__main__":
    main()
