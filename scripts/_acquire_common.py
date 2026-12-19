"""Shared stdlib helpers for raw open-licensed corpus acquisition scripts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

_RE_NIK_16 = re.compile(r"(?<!\d)\d{16}(?!\d)")
_RE_PHONE_ID = re.compile(r"(?<!\d)(?:\+62|62|0)8[1-9]\d{7,10}(?!\d)")
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_RE_CRED_TOKEN = re.compile(r"\b(?:ghp_[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{8,})\b")
_RE_BEARER = re.compile(r"\bBearer\s+", re.IGNORECASE)
_RE_SECRET_KV = re.compile(r"\b(?:api_key|password)\s*=", re.IGNORECASE)

BPS_ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Badan Pusat Statistik (BPS)", re.compile(r"\bbadan pusat statistik\b|\bbps\b", re.IGNORECASE)),
    ("Susenas", re.compile(r"\bsusenas\b", re.IGNORECASE)),
    ("Sakernas", re.compile(r"\bsakernas\b", re.IGNORECASE)),
    ("Podes", re.compile(r"\bpodes\b|potensi desa", re.IGNORECASE)),
    ("PDRB", re.compile(r"\bpdrb\b|produk domestik regional bruto", re.IGNORECASE)),
    ("Indeks Pembangunan Manusia (IPM)", re.compile(r"\bipm\b|indeks pembangunan manusia", re.IGNORECASE)),
    ("Sensus Penduduk / Ekonomi / Pertanian", re.compile(r"\bsensus penduduk\b|\bsensus ekonomi\b|\bsensus pertanian\b", re.IGNORECASE)),
    ("Nilai Tukar Petani (NTP)", re.compile(r"\bntp\b|nilai tukar petani", re.IGNORECASE)),
    ("Kemiskinan / Garis Kemiskinan", re.compile(r"\bkemiskinan\b|\bpoverty\b", re.IGNORECASE)),
    ("Inflasi / IHK", re.compile(r"\binflasi\b|\bihk\b|\bconsumer price index\b", re.IGNORECASE)),
    ("Pengangguran / TPT", re.compile(r"\bpengangguran\b|\btpt\b|tingkat pengangguran terbuka", re.IGNORECASE)),
    ("Small Area Estimation (SAE)", re.compile(r"small area estimation|\bsae\b", re.IGNORECASE)),
]

STAT_METHOD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Small Area Estimation", re.compile(r"small area estimation|\bsae\b|eblup", re.IGNORECASE)),
    ("Regresi Panel / Spasial", re.compile(r"regresi data panel|data panel|spasial|\bgwr\b|\bsar\b|spatial", re.IGNORECASE)),
    ("Regresi Logistik / GLM", re.compile(r"regresi logistik|logistic regression|\bglm\b|probit|logit", re.IGNORECASE)),
    ("Deret Waktu / Forecasting", re.compile(r"time series|deret waktu|\barima\b|\bsarima\b|\bgarch\b|lstm", re.IGNORECASE)),
    ("Machine Learning / Klasifikasi", re.compile(r"random forest|xgboost|svm|support vector|machine learning|k-means|clustering", re.IGNORECASE)),
    ("Survei & Sampling", re.compile(r"sampling|stratified|multistage|probabilitas|inferensi", re.IGNORECASE)),
]


def detect_bps_entities(text: str) -> list[str]:
    """Detects BPS survey sources and statistical indicators mentioned in text."""
    return [name for name, pat in BPS_ENTITY_PATTERNS if pat.search(text)]


def detect_stat_methods(text: str) -> list[str]:
    """Detects statistical or econometric modeling methods mentioned in text."""
    return [name for name, pat in STAT_METHOD_PATTERNS if pat.search(text)]


def looks_indonesian(text: str) -> bool:
    """Heuristic check for Indonesian prose over a sample prefix."""
    low = f" {text[:700].lower()} "
    hits = sum(low.count(w) for w in (" yang ", " dan ", " di ", " dari ", " pada ", " dengan ", " untuk ", " penelitian ", " hasil "))
    return hits >= 3


def sanitize_pii(text: str) -> str:
    """Scrubs PII and credential-like tokens before writing raw corpus records."""
    if not text:
        return ""
    out = _RE_NIK_16.sub("[REDACTED_16DIGIT]", text)
    out = _RE_PHONE_ID.sub("[REDACTED_PHONE]", out)
    if "@" in out:
        out = _RE_EMAIL.sub("[REDACTED_EMAIL]", out)
    out = _RE_CRED_TOKEN.sub("[REDACTED_TOKEN]", out)
    out = _RE_BEARER.sub("TokenBearer ", out)
    out = _RE_SECRET_KV.sub("kunci_contoh=", out)
    return out


def normalize_ws(text: str, *, preserve_newlines: bool = False) -> str:
    """Normalizes whitespace cleanly while preserving optional paragraph/code line breaks."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_newlines:
        lines = [ln.rstrip() for ln in text.splitlines()]
        out = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", out).strip()
    return re.sub(r"\s+", " ", text).strip()


def sha256_file(path: Path) -> str:
    """Computes lowercase hex SHA-256 checksum for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bytes(
    url: str,
    *,
    retries: int = 3,
    timeout: int = 25,
    headers: dict[str, str] | None = None,
) -> bytes:
    """Fetches URL bytes with bounded exponential backoff retries."""
    hdrs = {"User-Agent": "AllstatsAI-Acquisition/1.0 (+https://github.com/ABDevelopt/allstats-ai)"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    last_err: Exception | None = None
    for attempt in range(max(1, retries + 1)):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (400, 403, 404, 410):
                raise
        except Exception as exc:
            last_err = exc
        if attempt < retries:
            time.sleep(min(8.0, 0.8 * (2**attempt)))
    assert last_err is not None
    raise last_err


def fetch_json(
    url: str,
    *,
    retries: int = 3,
    timeout: int = 25,
    headers: dict[str, str] | None = None,
) -> Any:
    """Fetches and parses a JSON payload."""
    raw = fetch_bytes(url, retries=retries, timeout=timeout, headers=headers)
    return json.loads(raw.decode("utf-8", errors="ignore"))


def fetch_text(
    url: str,
    *,
    retries: int = 3,
    timeout: int = 25,
    headers: dict[str, str] | None = None,
) -> str:
    """Fetches UTF-8 decoded text from a URL."""
    raw = fetch_bytes(url, retries=retries, timeout=timeout, headers=headers)
    return raw.decode("utf-8", errors="ignore")


def normalize_license(raw: str | None) -> str | None:
    """Maps upstream license strings onto Rust datasets FilterConfig::ALLOWED_LICENSES."""
    s = (raw or "").strip().lower().replace("_", "-")
    if not s:
        return None
    if "cc-by-sa" in s or "cc by-sa" in s or "cc_by_sa" in s:
        return "cc_by_sa_4_0"
    if "cc-by-nc" in s or "cc by-nc" in s or "noncommercial" in s or "nd" in s:
        return None
    if "cc-by" in s or "cc by" in s or "cc_by" in s:
        return "cc_by_4_0"
    if s in ("cc0", "cc-0", "public-domain", "public domain", "pd") or "cc0" in s:
        return "public_domain"
    if "apache" in s:
        return "apache_2_0"
    if "mit" in s:
        return "mit"
    if "open-government" in s or "open government" in s:
        return "open_government"
    return None


def chunk_by_headings_or_paragraphs(
    title: str,
    body: str,
    *,
    max_chars: int = 1800,
    min_chars: int = 120,
    preserve_newlines: bool = True,
) -> list[str]:
    """Splits a long document along paragraph/heading boundaries while keeping title context."""
    clean = normalize_ws(body, preserve_newlines=preserve_newlines)
    if len(clean) < min_chars:
        return []
    full = f"{title}\n\n{clean}" if title and not clean.lower().startswith(title.lower()[:40]) else clean
    if len(full) <= max_chars:
        return [full]

    blocks = [b.strip() for b in re.split(r"\n\s*\n", clean) if b.strip()]
    chunks: list[str] = []
    cur = f"{title}\n\n" if title else ""
    base_prefix = f"{title} (lanjutan):\n\n" if title else ""

    for blk in blocks:
        if len(blk) > max_chars - len(base_prefix):
            # Split extra-long blocks along sentence boundaries.
            parts = re.split(r"(?<=[.!?])\s+", blk) if "```" not in blk else blk.splitlines()
            sep = " " if "```" not in blk else "\n"
            sub = ""
            for p in parts:
                cand = f"{sub}{sep}{p}".strip() if sub else p
                if len(base_prefix) + len(cand) > max_chars and sub:
                    seg = f"{cur}{sub}".strip()
                    if len(seg) >= min_chars:
                        chunks.append(seg)
                    cur = base_prefix
                    sub = p
                else:
                    sub = cand
            blk = sub
            if not blk:
                continue

        if len(cur) + len(blk) + 2 <= max_chars:
            cur = f"{cur}{blk}\n\n" if cur.endswith("\n\n") or not cur else f"{cur}\n\n{blk}\n\n"
        else:
            seg = cur.strip()
            if len(seg) >= min_chars and seg != title.strip():
                chunks.append(seg)
            cur = f"{base_prefix}{blk}\n\n"

    tail = cur.strip()
    if len(tail) >= min_chars and tail != title.strip():
        chunks.append(tail)
    return chunks


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically writes formatted JSON with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def atomic_write_jsonl(
    path: Path,
    rows: Iterable[dict[str, Any]],
    required_keys: Sequence[str] = (),
) -> str:
    """Atomically writes validated UTF-8 LF JSONL and returns its exact byte SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    h = hashlib.sha256()
    with tmp.open("wb") as f:
        for idx, rec in enumerate(rows):
            for k in required_keys:
                val = rec.get(k)
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Record[{idx}] missing non-empty required key '{k}'")
            raw = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
            f.write(raw)
            h.update(raw)
    os.replace(tmp, path)
    return h.hexdigest()


def has_valid_existing_output(records_path: Path, manifest_path: Path) -> bool:
    """Returns True if an existing records.jsonl + source_manifest.json pair is intact."""
    if not (records_path.is_file() and manifest_path.is_file()):
        return False
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(m.get("record_count", 0)) <= 0:
            return False
        exp = str(m.get("sha256") or "")
        return bool(exp) and sha256_file(records_path) == exp
    except Exception:
        return False
