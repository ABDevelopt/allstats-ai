#!/usr/bin/env python3
"""Stage 1 acquisition: fetch open-licensed Indonesian Wikipedia statistical & economic articles."""

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path("data/raw/wikipedia_id")
USER_AGENT = "AllstatsAI-Research/0.2 (+https://github.com/ABDevelopt/allstats-ai)"

ARTICLE_GROUPS = {
    "statistika_matematika": [
        "Statistika",
        "Probabilitas",
        "Distribusi normal",
        "Regresi linear",
        "Analisis varians",
        "Korelasi",
        "Sampel (statistika)",
        "Populasi (statistika)",
        "Mean",
        "Median",
        "Modus (statistika)",
        "Simpangan baku",
        "Varians",
        "Uji hipotesis",
        "Nilai-p",
        "Inferensi statistika",
        "Ekonometrika",
        "Deret waktu",
        "Indeks harga",
        "Sensus",
        "Survei",
        "Demografi",
        "Piramida penduduk",
        "Angka harapan hidup",
        "Tingkat kesuburan total",
        "Rasio ketergantungan",
        "Indeks Pembangunan Manusia",
        "Koefisien Gini",
        "Kurva Lorenz",
        "Teorema limit pusat",
        "Distribusi t-Student",
        "Distribusi kai-kuadrat",
        "Distribusi F",
        "Distribusi binomial",
        "Distribusi Poisson",
        "Distribusi probabilitas",
        "Regresi logistik",
        "Autokorelasi",
        "Multikolinearitas",
        "Heteroskedastisitas",
        "Maximum likelihood",
        "Statistika Bayes",
        "Analisis komponen utama",
        "Analisis klaster",
        "Penduga tak bias",
        "Kesalahan tipe I dan tipe II",
        "Interval kepercayaan",
        "Ukuran sampel",
        "Teknik sampling",
        "Sampling acak sederhana",
        "Sampling bertingkat",
        "Statistika nonparametrik",
        "Kuartil",
        "Persentil",
        "Kovarians",
        "Persentase",
        "Logaritma",
        "Matriks (matematika)",
        "Aljabar linear",
        "Silogisme",
        "Logika proposisional",
    ],
    "ekonomi_makro": [
        "Ekonomi Indonesia",
        "Produk domestik bruto",
        "Produk domestik regional bruto",
        "Produk nasional bruto",
        "Inflasi",
        "Deflasi",
        "Inflasi inti",
        "Indeks harga konsumen",
        "Indeks harga produsen",
        "Nilai tukar petani",
        "Kemiskinan",
        "Garis kemiskinan",
        "Pengangguran",
        "Angkatan kerja",
        "Badan Pusat Statistik",
        "Bank Indonesia",
        "Neraca perdagangan",
        "Neraca pembayaran",
        "Ekspor",
        "Impor",
        "Nilai tukar",
        "Anggaran Pendapatan dan Belanja Negara",
        "Kebijakan fiskal",
        "Kebijakan moneter",
        "Suku bunga",
        "Pertumbuhan ekonomi",
        "Pendapatan per kapita",
        "Pendapatan nasional",
        "Upah minimum",
        "Usaha mikro kecil dan menengah",
        "Sektor informal",
        "Ketahanan pangan",
        "Pertanian di Indonesia",
        "Pariwisata di Indonesia",
        "Industri manufaktur",
        "Perdagangan internasional",
        "Ekonomi digital",
        "Barang publik",
        "Pendapatan rumah tangga",
    ],
    "bahasa_wilayah": [
        "Indonesia",
        "Daftar provinsi di Indonesia",
        "Kalimantan Timur",
        "Ibu Kota Nusantara",
        "Jawa Barat",
        "Jawa Timur",
        "Jawa Tengah",
        "Daerah Khusus Ibukota Jakarta",
        "Banten",
        "Daerah Istimewa Yogyakarta",
        "Sumatera Utara",
        "Sumatera Selatan",
        "Riau",
        "Sulawesi Selatan",
        "Kalimantan Selatan",
        "Papua",
        "Bali",
        "Bahasa Indonesia",
        "Ejaan Bahasa Indonesia",
        "Metodologi penelitian",
        "Ilmu data",
        "Pembelajaran mesin",
        "Python (bahasa pemrograman)",
        "SQL",
        "Rust (bahasa pemrograman)",
        "Basis data relasional",
        "Kecerdasan buatan",
    ],
}

STOP_SECTIONS = {
    "lihat pula",
    "referensi",
    "pranala luar",
    "bacaan lanjutan",
    "catatan kaki",
    "daftar pustaka",
    "sumber",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_article(
    title: str, timeout: int = 20, retries: int = 3, backoff: float = 1.0
) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts|revisions",
            "rvprop": "ids",
            "rvlimit": "1",
            "explaintext": "1",
            "exsectionformat": "plain",
            "exlimit": "1",
            "redirects": "1",
            "format": "json",
            "titles": title,
        }
    )
    url = f"https://id.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    bounded_retries = max(0, min(10, int(retries)))
    last_err: Exception | None = None
    for attempt in range(bounded_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, dict) or "query" not in payload:
                raise ValueError(f"Unexpected MediaWiki response structure for {title!r}")
            pages = payload.get("query", {}).get("pages", {})
            if not isinstance(pages, dict):
                raise ValueError(f"Unexpected pages type {type(pages).__name__} for {title!r}")
            return list(pages.values())
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt < bounded_retries:
                wait_s = min(25.0, backoff * (2**attempt))
                if isinstance(exc, urllib.error.HTTPError):
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    if ra and ra.isdigit():
                        wait_s = min(25.0, max(wait_s, float(ra)))
                time.sleep(wait_s)
                continue
            raise
    if last_err is not None:
        raise last_err
    return []


def _atomic_write_jsonl(
    path: Path, rows: list[dict[str, Any]], required_keys: tuple[str, ...]
) -> str:
    if not rows:
        raise ValueError(f"Refusing to write empty JSONL to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ValueError(f"Row {idx} is not a dict")
                for key in required_keys:
                    val = row.get(key)
                    if val is None or (isinstance(val, str) and not val.strip()):
                        raise ValueError(f"Row {idx} missing required key {key!r}")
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
                    raise ValueError("Validated JSONL line is not a JSON object")
                count += 1
            if count != len(rows):
                raise ValueError(f"Validated line count mismatch: {count} != {len(rows)}")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _has_valid_existing_output(records_path: Path, manifest_path: Path) -> bool:
    if not records_path.exists() or not manifest_path.exists():
        return False
    if records_path.stat().st_size <= 0:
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
    return manifest.get("sha256") == sha256_file(records_path)


def chunk_article(title: str, extract: str, min_chars: int = 200, target_chars: int = 1200) -> list[str]:
    lines = [ln.strip() for ln in extract.splitlines()]
    paragraphs: list[str] = []
    for ln in lines:
        if not ln:
            continue
        low = ln.lower().strip(": ")
        if low in STOP_SECTIONS:
            break
        paragraphs.append(ln)

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for para in paragraphs:
        if buf_len + len(para) > target_chars and buf_len >= min_chars:
            chunks.append(f"{title}: " + " ".join(buf))
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += len(para) + 1
    if buf:
        joined = f"{title}: " + " ".join(buf)
        if len(joined) >= 80:
            chunks.append(joined)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire Indonesian Wikipedia articles")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--retries", type=int, default=3, help="Bounded retries per article fetch (0..10)")
    parser.add_argument("--delay", type=float, default=0.35, help="Delay in seconds between article requests")
    args = parser.parse_args()

    title_to_topic: dict[str, str] = {}
    all_titles: list[str] = []
    for topic, titles in ARTICLE_GROUPS.items():
        for t in titles:
            title_to_topic[t.lower()] = topic
            all_titles.append(t)

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    manifest_path = args.out / "source_manifest.json"

    articles_ok = 0
    total_chars = 0
    seen_pageids: set[int] = set()
    records: list[dict[str, Any]] = []
    failed_titles: list[dict[str, str]] = []
    missing_titles: list[str] = []
    article_revisions: dict[str, dict[str, Any]] = {}

    consec_429 = 0
    for req_title in all_titles:
        try:
            pages = fetch_article(req_title, retries=args.retries)
            consec_429 = 0
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            failed_titles.append({"title": req_title, "reason": err_str})
            print(f"WARN failed title={req_title!r}: {err_str}", flush=True)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                consec_429 += 1
                if consec_429 >= 5:
                    print(
                        f"WARN Wikipedia HTTP 429 beruntun ({consec_429}x); menghentikan sisa permintaan Wikipedia agar proses tidak stuck.",
                        flush=True,
                    )
                    break
            else:
                consec_429 = 0
            time.sleep(max(0.0, args.delay))
            continue

        for page in pages:
            if not isinstance(page, dict):
                continue
            if "missing" in page or page.get("pageid") is None:
                missing_titles.append(req_title)
                continue
            pageid = int(page["pageid"])
            if pageid in seen_pageids:
                continue
            seen_pageids.add(pageid)

            title = str(page.get("title") or "").strip()
            extract = str(page.get("extract") or "").strip()
            if not title or not extract:
                missing_titles.append(req_title)
                continue

            revs = page.get("revisions")
            revid: int | None = None
            if isinstance(revs, list) and revs and isinstance(revs[0], dict) and revs[0].get("revid") is not None:
                try:
                    revid = int(revs[0]["revid"])
                except (TypeError, ValueError):
                    revid = None

            topic = title_to_topic.get(
                req_title.lower(),
                title_to_topic.get(title.lower(), "umum_id"),
            )
            chunks = chunk_article(title, extract)
            if not chunks:
                missing_titles.append(req_title)
                continue
            articles_ok += 1
            article_revisions[str(pageid)] = {"title": title, "revid": revid}
            url = "https://id.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            for idx, chunk in enumerate(chunks):
                clean_chunk = re.sub(r"\s+", " ", chunk).strip()
                record = {
                    "document_id": f"wiki_id_{pageid}_{idx:03d}",
                    "family_id": f"wiki_id:{pageid}",
                    "text": clean_chunk,
                    "language": "id",
                    "topic": topic,
                    "indicator": None,
                    "region_code": None,
                    "region_name": None,
                    "reference_period": None,
                    "unit": None,
                    "population": None,
                    "source": "Wikipedia Indonesia",
                    "source_url": url,
                    "license_status": "cc_by_sa_4_0",
                    "scheme": "wikipedia_id",
                    "code": str(pageid),
                    "revid": revid,
                }
                records.append(record)
                total_chars += len(clean_chunk)
        time.sleep(max(0.0, args.delay))

    if not records:
        if _has_valid_existing_output(records_path, manifest_path):
            print(
                f"WARN wikipedia_id acquired 0 records (failed_titles={len(failed_titles)}/{len(all_titles)}); "
                f"preserving existing valid output at {args.out}",
                flush=True,
            )
            return
        empty_status = "failed" if failed_titles else "empty"
        manifest = {
            "source_id": "wikipedia_id",
            "source_name": "Wikipedia Bahasa Indonesia (curated statistics/economics/general)",
            "source_kind": "mediawiki_api",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "sha256": "",
            "checksums": {},
            "license_status": "cc_by_sa_4_0",
            "source_url": "https://id.wikipedia.org/w/api.php",
            "processing_status": empty_status,
            "record_count": 0,
            "attempted_titles": len(all_titles),
            "articles_acquired": 0,
            "failed_count": len(failed_titles),
            "failed_titles": failed_titles,
            "missing_titles": missing_titles,
            "article_revisions": article_revisions,
        }
        _atomic_write_json(manifest_path, manifest)
        print(
            f"WARN wikipedia_id produced 0 records (status={empty_status}, failed={len(failed_titles)}/{len(all_titles)})",
            flush=True,
        )
        return

    records_sha = _atomic_write_jsonl(
        records_path, records, required_keys=("document_id", "family_id", "text", "source")
    )
    proc_status = "partial" if failed_titles else "acquired"
    manifest = {
        "source_id": "wikipedia_id",
        "source_name": "Wikipedia Bahasa Indonesia (curated statistics/economics/general)",
        "source_kind": "mediawiki_api",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sha256": records_sha,
        "checksums": {"records.jsonl": records_sha},
        "license_status": "cc_by_sa_4_0",
        "source_url": "https://id.wikipedia.org/w/api.php",
        "processing_status": proc_status,
        "record_count": len(records),
        "attempted_titles": len(all_titles),
        "articles_acquired": articles_ok,
        "failed_count": len(failed_titles),
        "failed_titles": failed_titles,
        "missing_titles": missing_titles,
        "article_revisions": article_revisions,
    }
    _atomic_write_json(manifest_path, manifest)

    print(
        f"Acquired wikipedia_id ({proc_status}): articles={articles_ok}/{len(all_titles)}, "
        f"failed={len(failed_titles)}, chunks={len(records)}, chars={total_chars}, sha256={records_sha[:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
