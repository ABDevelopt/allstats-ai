#!/usr/bin/env python3
"""Stage 1 acquisition: extract BPS Statistical Ontology (read-only) to immutable JSONL + manifest."""

import argparse
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SRC = Path(r"D:\01_Kedinasan_BPS\website-bps\data\ontology")
DEFAULT_OUT = Path("data/raw/bps_ontology")

SCHEME_TITLES = {
    "kbli2025": "Klasifikasi Baku Lapangan Usaha Indonesia (KBLI 2025)",
    "kbji2026": "Klasifikasi Baku Jabatan Indonesia (KBJI 2026)",
    "sdsn_klasifikasi": "Klasifikasi Sistem Data Statistik Nasional (SDSN)",
    "hs": "Harmonized System (HS)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return cleaned[:80] if cleaned else "unknown"


def clean_str(val) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def parse_alt_labels(raw: str) -> list[str]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
        if isinstance(items, list):
            return [clean_str(x) for x in items if clean_str(x)]
    except Exception:
        pass
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire local BPS ontology into data/raw/bps_ontology")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    manifest_path = args.src / "manifest.json"
    db_path = args.src / "bps-ontology.sqlite"
    if not manifest_path.exists() or not db_path.exists():
        raise FileNotFoundError(f"Missing ontology files in {args.src}")

    upstream_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_db_sha = sha256_file(db_path)
    expected_db_sha = upstream_manifest.get("runtimeSqliteSha256", "")
    if expected_db_sha and actual_db_sha != expected_db_sha:
        raise ValueError(
            f"SHA-256 mismatch for bps-ontology.sqlite: actual={actual_db_sha}, expected={expected_db_sha}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    out_manifest_path = args.out / "source_manifest.json"

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    total_records = 0
    total_chars = 0
    concept_count = 0
    class_count = 0

    with records_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for row in con.execute(
            """
            SELECT id, scheme, entity_kind, code, pref_label, alt_labels_json,
                   definition, disambiguation, unit, measure, formula,
                   subject_csa, source_survey, updated_at
            FROM concepts
            ORDER BY id
            """
        ):
            scheme = clean_str(row["scheme"]).lower()
            code = clean_str(row["code"]) or None
            pref_label = clean_str(row["pref_label"])
            alt_labels = parse_alt_labels(row["alt_labels_json"])
            definition = clean_str(row["definition"])
            disambiguation = clean_str(row["disambiguation"])
            unit = clean_str(row["unit"]) or None
            measure = clean_str(row["measure"]) or None
            formula = clean_str(row["formula"])
            subject_csa = clean_str(row["subject_csa"])
            source_survey = clean_str(row["source_survey"])

            parts = [pref_label]
            if alt_labels:
                parts.append(f"Istilah terkait: {', '.join(alt_labels)}.")
            if definition:
                parts.append(definition)
            if formula:
                parts.append(f"Rumus: {formula}.")
            if unit or measure:
                meta_bits = [x for x in (unit, measure) if x]
                parts.append(f"Satuan/ukuran: {'; '.join(meta_bits)}.")
            if disambiguation:
                parts.append(f"Catatan disambiguasi: {disambiguation}.")
            text = " ".join(parts).strip()

            source_label = f"BPS {scheme.upper()}"
            if source_survey:
                source_label = f"{source_label} ({source_survey})"

            record = {
                "document_id": f"bps_concept_{row['id']}",
                "family_id": f"concept:{normalize_key(pref_label)}",
                "text": text,
                "language": "id",
                "topic": subject_csa if subject_csa else scheme,
                "indicator": pref_label if scheme in ("msind", "sdsn") else code,
                "region_code": None,
                "region_name": None,
                "reference_period": None,
                "unit": unit,
                "population": measure,
                "source": source_label,
                "source_url": None,
                "license_status": "bps_public_metadata",
                "scheme": scheme,
                "code": code,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_records += 1
            concept_count += 1
            total_chars += len(text)

        for row in con.execute(
            """
            SELECT id, scheme, code, level, parent_code, label, description
            FROM classification_items
            ORDER BY id
            """
        ):
            scheme = clean_str(row["scheme"]).lower()
            code = clean_str(row["code"])
            level = clean_str(row["level"])
            parent_code = clean_str(row["parent_code"])
            label = clean_str(row["label"])
            desc = clean_str(row["description"])

            scheme_title = SCHEME_TITLES.get(scheme, f"Klasifikasi {scheme.upper()}")
            root_group = code[:2] if len(code) >= 2 else (parent_code or code)

            parts = [f"{scheme_title} kode {code} ({level}): {label}."]
            if desc:
                parts.append(desc)
            text = " ".join(parts).strip()

            record = {
                "document_id": f"bps_class_{row['id']}",
                "family_id": f"class:{scheme}:{normalize_key(root_group)}",
                "text": text,
                "language": "id",
                "topic": f"klasifikasi_{scheme}",
                "indicator": None,
                "region_code": None,
                "region_name": None,
                "reference_period": None,
                "unit": None,
                "population": None,
                "source": f"BPS {scheme.upper()}",
                "source_url": None,
                "license_status": "bps_public_metadata",
                "scheme": scheme,
                "code": code or None,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_records += 1
            class_count += 1
            total_chars += len(text)

    con.close()

    records_sha = sha256_file(records_path)
    source_manifest = {
        "source_id": "bps_ontology",
        "source_name": "BPS Statistical Ontology (local sqlite)",
        "source_kind": "local_sqlite",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": str(upstream_manifest.get("version", "2.0.0")),
        "sha256": records_sha,
        "upstream_sha256": actual_db_sha,
        "license_status": "bps_public_metadata",
        "source_url": None,
        "processing_status": "acquired",
        "record_count": total_records,
    }
    out_manifest_path.write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")

    print(
        f"Acquired bps_ontology: records={total_records} "
        f"(concepts={concept_count}, classification_items={class_count}), "
        f"chars={total_chars}, sha256={records_sha[:16]}..."
    )


if __name__ == "__main__":
    main()
