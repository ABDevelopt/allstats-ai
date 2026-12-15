#!/usr/bin/env python3
"""Stage 1 acquisition: fetch open-licensed Indonesian Wikipedia statistical & economic articles."""

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_OUT = Path("data/raw/wikipedia_id")
USER_AGENT = "AllstatsAI-Research/0.1 (Indonesian Statistical Foundation Model Research)"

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
    ],
    "ekonomi_makro": [
        "Ekonomi Indonesia",
        "Produk domestik bruto",
        "Produk domestik regional bruto",
        "Inflasi",
        "Deflasi",
        "Indeks harga konsumen",
        "Kemiskinan",
        "Garis kemiskinan",
        "Pengangguran",
        "Angkatan kerja",
        "Badan Pusat Statistik",
        "Bank Indonesia",
        "Neraca perdagangan",
        "Ekspor",
        "Impor",
        "Nilai tukar",
        "Anggaran Pendapatan dan Belanja Negara",
        "Kebijakan fiskal",
        "Kebijakan moneter",
        "Suku bunga",
        "Pertumbuhan ekonomi",
        "Pendapatan per kapita",
        "Upah minimum",
        "Usaha mikro kecil dan menengah",
        "Sektor informal",
        "Ketahanan pangan",
        "Pertanian di Indonesia",
        "Pariwisata di Indonesia",
        "Industri manufaktur",
        "Perdagangan internasional",
    ],
    "bahasa_wilayah": [
        "Indonesia",
        "Daftar provinsi di Indonesia",
        "Kalimantan Timur",
        "Ibu Kota Nusantara",
        "Jawa Barat",
        "Jawa Timur",
        "Daerah Khusus Ibukota Jakarta",
        "Sumatera Utara",
        "Sulawesi Selatan",
        "Bali",
        "Bahasa Indonesia",
        "Ejaan Bahasa Indonesia",
        "Metodologi penelitian",
        "Ilmu data",
        "Pembelajaran mesin",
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


def fetch_article(title: str) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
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
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    pages = payload.get("query", {}).get("pages", {})
    return list(pages.values())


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
    total_records = 0
    total_chars = 0
    seen_pageids: set[int] = set()

    with records_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for req_title in all_titles:
            try:
                pages = fetch_article(req_title)
            except Exception:
                continue
            for page in pages:
                if "missing" in page:
                    continue
                pageid = int(page["pageid"])
                if pageid in seen_pageids:
                    continue
                seen_pageids.add(pageid)

                title = page.get("title", "").strip()
                extract = page.get("extract", "").strip()
                if not title or not extract:
                    continue

                topic = title_to_topic.get(
                    req_title.lower(),
                    title_to_topic.get(title.lower(), "umum_id"),
                )
                chunks = chunk_article(title, extract)
                if not chunks:
                    continue
                articles_ok += 1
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
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_records += 1
                    total_chars += len(clean_chunk)
            time.sleep(0.08)

    records_sha = sha256_file(records_path)
    manifest = {
        "source_id": "wikipedia_id",
        "source_name": "Wikipedia Bahasa Indonesia (curated statistics/economics/general)",
        "source_kind": "mediawiki_api",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sha256": records_sha,
        "license_status": "cc_by_sa_4_0",
        "source_url": "https://id.wikipedia.org/w/api.php",
        "processing_status": "acquired",
        "record_count": total_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Acquired wikipedia_id: articles={articles_ok}/{len(all_titles)}, "
        f"chunks={total_records}, chars={total_chars}, sha256={records_sha[:16]}..."
    )


if __name__ == "__main__":
    main()
