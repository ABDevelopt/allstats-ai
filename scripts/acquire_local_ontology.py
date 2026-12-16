#!/usr/bin/env python3
"""Stage 1 acquisition: extract BPS Statistical Ontology (read-only) to immutable JSONL + manifest."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def _get_table_columns(con: sqlite3.Connection, table_name: str) -> set[str]:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise ValueError(f"Invalid table name: {table_name!r}")
    rows = con.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(r[1]) for r in rows}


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
    if not isinstance(upstream_manifest, dict):
        raise ValueError(f"Invalid upstream manifest format in {manifest_path}")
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

    records: list[dict[str, Any]] = []
    total_chars = 0
    concept_count = 0
    class_count = 0

    try:
        concept_cols = _get_table_columns(con, "concepts")
        required_concept_cols = {"id", "scheme", "code", "pref_label", "definition", "unit", "measure"}
        missing_c = sorted(required_concept_cols - concept_cols)
        if missing_c:
            raise ValueError(f"Table 'concepts' missing required columns: {missing_c}")

        class_cols = _get_table_columns(con, "classification_items")
        required_class_cols = {"id", "scheme", "code", "level", "parent_code", "label", "description"}
        missing_k = sorted(required_class_cols - class_cols)
        if missing_k:
            raise ValueError(f"Table 'classification_items' missing required columns: {missing_k}")

        pop_col: str | None = None
        for candidate in ("population", "target_population", "statistical_population"):
            if candidate in concept_cols:
                pop_col = candidate
                break

        select_cols = [
            "id",
            "scheme",
            "entity_kind" if "entity_kind" in concept_cols else "NULL AS entity_kind",
            "code",
            "pref_label",
            "alt_labels_json" if "alt_labels_json" in concept_cols else "NULL AS alt_labels_json",
            "definition",
            "disambiguation" if "disambiguation" in concept_cols else "NULL AS disambiguation",
            "unit",
            "measure",
            "formula" if "formula" in concept_cols else "NULL AS formula",
            "subject_csa" if "subject_csa" in concept_cols else "NULL AS subject_csa",
            "source_survey" if "source_survey" in concept_cols else "NULL AS source_survey",
            "updated_at" if "updated_at" in concept_cols else "NULL AS updated_at",
            f"{pop_col} AS population" if pop_col else "NULL AS population",
        ]

        for row in con.execute(
            f"SELECT {', '.join(select_cols)} FROM concepts ORDER BY id"
        ):
            scheme = clean_str(row["scheme"]).lower()
            code = clean_str(row["code"]) or None
            pref_label = clean_str(row["pref_label"])
            if not scheme or not pref_label:
                raise ValueError(f"Invalid concept row id={row['id']}: missing scheme or pref_label")
            alt_labels = parse_alt_labels(row["alt_labels_json"])
            definition = clean_str(row["definition"])
            disambiguation = clean_str(row["disambiguation"])
            unit = clean_str(row["unit"]) or None
            measure = clean_str(row["measure"]) or None
            # Never populate `population` from `measure`; only use explicit population field when known
            population = clean_str(row["population"]) or None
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
                "measure": measure,
                "population": population,
                "source": source_label,
                "source_url": None,
                "license_status": "bps_public_metadata",
                "scheme": scheme,
                "code": code,
            }
            records.append(record)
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
            if not scheme or not label:
                raise ValueError(f"Invalid classification_items row id={row['id']}: missing scheme or label")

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
                "measure": None,
                "population": None,
                "source": f"BPS {scheme.upper()}",
                "source_url": None,
                "license_status": "bps_public_metadata",
                "scheme": scheme,
                "code": code or None,
            }
            records.append(record)
            class_count += 1
            total_chars += len(text)
    finally:
        con.close()

    if not records:
        raise ValueError(f"Ontology query returned 0 records from {db_path}; existing output untouched")

    records_sha = _atomic_write_jsonl(
        records_path,
        records,
        required_keys=("document_id", "family_id", "text", "source", "scheme"),
    )
    source_manifest = {
        "source_id": "bps_ontology",
        "source_name": "BPS Statistical Ontology (local sqlite)",
        "source_kind": "local_sqlite",
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": str(upstream_manifest.get("version", "2.0.0")),
        "sha256": records_sha,
        "checksums": {"records.jsonl": records_sha},
        "upstream_sha256": actual_db_sha,
        "license_status": "bps_public_metadata",
        "source_url": None,
        "processing_status": "acquired",
        "record_count": len(records),
        "concept_count": concept_count,
        "classification_item_count": class_count,
    }
    _atomic_write_json(out_manifest_path, source_manifest)

    print(
        f"Acquired bps_ontology: records={len(records)} "
        f"(concepts={concept_count}, classification_items={class_count}), "
        f"chars={total_chars}, sha256={records_sha[:16]}..."
    )


if __name__ == "__main__":
    main()
