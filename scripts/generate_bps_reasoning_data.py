#!/usr/bin/env python3
"""
Allstats AI — Deterministic BPS Statistical Reasoning & IFEval Generator.

Generates zero-hallucination, PII-free datasets from acquired official BPS sources:
1. `data/raw/bps_synthetic_reasoning/records.jsonl` (+ `source_manifest.json`)
   for `examples/build_corpus.rs` -> `data/processed/allstats_v0.3/`.
2. `data/processed/allstats_v0.3/bps_reasoning_ifeval_sft.jsonl` (`{"messages":...}`)
   training step-by-step statistical math CoT and strict IFEval-ID formatting.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple


SYS_PROMPT = (
    "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang jujur, "
    "teliti menghitung langkah demi langkah, dan selalu mematuhi format instruksi."
)

_SENT_SPLIT_RE = re.compile(
    r"(?<!\bNo)(?<!\bRp)(?<!\bdkk)(?<!\bdll)(?<!\bdsb)(?<!\byth)(?<!\bSdr)(?<!\bProf)(?<!\bDr)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_finite_decimal(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        d = Decimal(s)
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return None
    return d


def _fmt_decimal(d: Decimal) -> str:
    if not d.is_finite():
        raise ValueError(f"Non-finite decimal cannot be formatted: {d}")
    s = f"{d:f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("", "-0"):
        return "0"
    return s


def _fmt_signed_decimal(d: Decimal) -> str:
    s = _fmt_decimal(d)
    if d > 0:
        return f"+{s}"
    return s


def _json_number(d: Decimal) -> Any:
    if d == d.to_integral_value():
        return int(d)
    # Keep exact non-scientific representation for extreme magnitudes; float is exact JSON for standard ranges.
    if abs(d) < Decimal("0.0001") or abs(d) >= Decimal("1e15"):
        return _fmt_decimal(d)
    return float(d)


def _is_percentage_unit(unit: str) -> bool:
    u = unit.strip().lower()
    return "%" in u or "persen" in u or "percent" in u


def _normalize_split(raw_split: Any, family_id: str, val_ratio: float) -> str:
    if raw_split is not None and str(raw_split).strip():
        s = str(raw_split).strip().lower()
        if s in ("val", "valid", "validation", "dev"):
            return "validation"
        if s in ("train", "tr"):
            return "train"
        if s == "test":
            return "test"
    if val_ratio <= 0.0:
        return "train"
    bucket = int(hashlib.blake2b(family_id.encode("utf-8"), digest_size=4).hexdigest(), 16) % 10000
    return "validation" if bucket < int(round(val_ratio * 10000)) else "train"


def _read_manifest_version(data_path: Path) -> str:
    man_path = data_path.parent / "source_manifest.json"
    if not man_path.exists():
        return ""
    try:
        obj = json.loads(man_path.read_text(encoding="utf-8"))
        return str(obj.get("version") or "").strip()
    except Exception:
        return ""


def _deterministic_digest(payload: Any, digest_size: int = 10) -> str:
    canon = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=digest_size).hexdigest()


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(cleaned) if p.strip()]
    return parts if parts else [cleaned]


def _truncate_at_boundary(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    sents = _split_sentences(cleaned)
    acc: List[str] = []
    cur_len = 0
    for s in sents:
        add_len = len(s) + (1 if acc else 0)
        if cur_len + add_len <= max_chars:
            acc.append(s)
            cur_len += add_len
        else:
            break
    if acc:
        return " ".join(acc)
    # Single very long sentence: cut at word boundary.
    prefix = cleaned[:max_chars]
    last_space = prefix.rfind(" ")
    if last_space > max_chars // 2:
        return prefix[:last_space].rstrip(",;:")
    return prefix.rstrip(",;:")


def _write_text_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    return tmp


def _write_jsonl_atomic(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return tmp


def _load_canonical_split_maps(
    corpus_dir: Optional[Path],
) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, str]]:
    """Loads document_id -> (split, family_id) and family_id -> split from processed corpus shards."""
    doc_map: Dict[str, Tuple[str, str]] = {}
    fam_map: Dict[str, str] = {}
    if corpus_dir is None or not corpus_dir.is_dir():
        return doc_map, fam_map
    for sp in ("train", "validation", "test"):
        p = corpus_dir / f"{sp}.jsonl"
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                did = str(rec.get("document_id") or "").strip()
                fid = str(rec.get("family_id") or "").strip()
                if did:
                    doc_map[did] = (sp, fid)
                if fid and fid not in fam_map:
                    fam_map[fid] = sp
    return doc_map, fam_map


def _resolve_canonical_split(
    raw_split: Any,
    doc_id: str,
    fam_id: str,
    val_ratio: float,
    doc_map: Optional[Dict[str, Tuple[str, str]]] = None,
    fam_map: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    if doc_map and doc_id in doc_map:
        sp, can_fid = doc_map[doc_id]
        return sp, (can_fid or fam_id)
    if fam_map and fam_id in fam_map:
        return fam_map[fam_id], fam_id
    return _normalize_split(raw_split, fam_id, val_ratio), fam_id


def _emit_stat_sft_rows(
    sft_rows: List[Dict[str, Any]],
    *,
    doc_id: str,
    fam_id: str,
    split: str,
    version: str,
    dom: str,
    ind: str,
    ent_desc: str,
    cat_desc: str,
    unit: str,
    ctx_header: str,
    p1: str,
    v1: Decimal,
    p2: str,
    v2: Decimal,
    n_periods: int,
    avg: Decimal,
    total_sum: Optional[Decimal],
    digest: str,
    extra_avg_note: str = "",
) -> None:
    diff = v2 - v1
    is_pct = _is_percentage_unit(unit)
    u_str = f" {unit}" if unit else ""
    v1_str = _fmt_decimal(v1)
    v2_str = _fmt_decimal(v2)
    diff_signed_str = _fmt_signed_decimal(diff)
    avg_str = _fmt_decimal(avg)

    pct_json: Any = None
    if abs(v1) > Decimal("1e-12"):
        rel_pct = ((diff / abs(v1)) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        rel_pct_signed = _fmt_signed_decimal(rel_pct)
        pct_json = _json_number(rel_pct)
        if is_pct:
            pct_step = (
                f"3. Perubahan relatif (%) = ({diff_signed_str} / {_fmt_decimal(abs(v1))}) x 100% = {rel_pct_signed}% "
                f"(sedangkan selisih absolutnya adalah {diff_signed_str} poin persentase)."
            )
        else:
            pct_step = f"3. Persentase perubahan = ({diff_signed_str} / {_fmt_decimal(abs(v1))}) x 100% = {rel_pct_signed}%."
    elif is_pct:
        pct_step = (
            f"3. Nilai dasar nol sehingga perubahan relatif (%) tidak terdefinisi "
            f"(selisih absolutnya {diff_signed_str} poin persentase)."
        )
    else:
        pct_step = "3. Nilai dasar nol sehingga persentase perubahan tidak dihitung."

    if is_pct:
        diff_step_lbl = "2. Selisih (poin persentase)"
        q_ask = (
            f"Hitung selisih (dalam poin persentase), perubahan relatif (%), dan rata-rata "
            f"dari {p1} ke {p2} langkah demi langkah, lalu sertakan ID dokumen."
        )
        diff_res_str = f"{diff_signed_str} poin persentase"
    else:
        diff_step_lbl = "2. Selisih perubahan"
        q_ask = (
            f"Hitung selisih dan persentase perubahan dari {p1} ke {p2} beserta rata-ratanya "
            f"langkah demi langkah, lalu sertakan ID dokumen."
        )
        diff_res_str = f"{diff_signed_str}{u_str}"

    if total_sum is not None:
        avg_step = f"4. Rata-rata {n_periods} periode = {_fmt_decimal(total_sum)} / {n_periods} = {avg_str}{u_str}. [{doc_id}]"
    else:
        avg_step = f"4. Rata-rata selama {n_periods} periode terakhir = {avg_str}{u_str}{extra_avg_note}. [{doc_id}]"

    q_cot = f"{ctx_header}\n\n{q_ask}"
    a_cot = (
        f"Langkah perhitungan:\n"
        f"1. Nilai awal ({p1}) = {v1_str}{u_str}, nilai akhir ({p2}) = {v2_str}{u_str}.\n"
        f"{diff_step_lbl} = {v2_str} - {v1_str} = {diff_res_str}.\n"
        f"{pct_step}\n"
        f"{avg_step}"
    )
    sft_rows.append(
        {
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": q_cot},
                {"role": "assistant", "content": a_cot},
            ],
            "source": "bps_stat_cot",
            "category": "reasoning",
            "lang": "id",
            "source_document_id": doc_id,
            "family_id": fam_id,
            "split": split,
            "version": version,
        }
    )

    if int(digest[:4], 16) % 2 == 0:
        if is_pct:
            q_json = (
                f"{ctx_header}\n\n"
                f"Jawab HANYA dalam format JSON valid dengan key `indikator`, `entitas`, `kategori`, "
                f"`periode_terakhir`, `nilai_terakhir`, `selisih_poin_persentase`, `perubahan_relatif_persen`, dan `sumber_id`."
            )
            payload_json = {
                "indikator": ind,
                "entitas": ent_desc,
                "kategori": cat_desc,
                "periode_terakhir": p2,
                "nilai_terakhir": _json_number(v2),
                "selisih_poin_persentase": _json_number(diff),
                "perubahan_relatif_persen": pct_json,
                "sumber_id": doc_id,
            }
        else:
            q_json = (
                f"{ctx_header}\n\n"
                f"Jawab HANYA dalam format JSON valid dengan key `indikator`, `entitas`, `kategori`, "
                f"`periode_terakhir`, `nilai_terakhir`, `perubahan_persen`, dan `sumber_id`."
            )
            payload_json = {
                "indikator": ind,
                "entitas": ent_desc,
                "kategori": cat_desc,
                "periode_terakhir": p2,
                "nilai_terakhir": _json_number(v2),
                "perubahan_persen": pct_json,
                "sumber_id": doc_id,
            }
        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": q_json},
                    {"role": "assistant", "content": json.dumps(payload_json, ensure_ascii=False)},
                ],
                "source": "bps_json_ifeval",
                "category": "bps",
                "lang": "id",
                "source_document_id": doc_id,
                "family_id": fam_id,
                "split": split,
                "version": version,
            }
        )


def _format_ontology_sft_row(
    r: Dict[str, Any],
    manifest_version: str,
    val_ratio: float = 0.05,
    doc_map: Optional[Dict[str, Tuple[str, str]]] = None,
    fam_map: Optional[Dict[str, str]] = None,
    explicit_split: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    txt = str(r.get("text") or "").strip()
    if len(txt) < 40:
        return None
    doc_id = str(r.get("document_id") or "").strip()
    if not doc_id:
        doc_id = f"bps_ont:{_deterministic_digest(txt, digest_size=8)}"
    raw_fam = str(r.get("family_id") or "").strip() or f"ont:{doc_id}"
    split, fam_id = _resolve_canonical_split(
        explicit_split or r.get("split"), doc_id, raw_fam, val_ratio, doc_map, fam_map
    )
    version = str(r.get("version") or manifest_version or "1.0.0").strip()

    ind = str(r.get("indicator") or r.get("scheme") or "konsep statistik BPS").strip()
    scheme = str(r.get("scheme") or "bps").strip()
    code_val = str(r.get("code") or "-").strip()
    source_lbl = str(r.get("source") or "BPS").strip()

    ctx_block = (
        f"Konteks:\n"
        f"ID Dokumen: {doc_id}\n"
        f"Konsep: {ind}\n"
        f"Skema: {scheme} (kode: {code_val})\n"
        f"Sumber: {source_lbl}\n"
        f"Uraian: {txt}"
    )

    mode = int(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=2).hexdigest(), 16) % 3
    if mode == 0:
        q = (
            f"{ctx_block}\n\n"
            f"Keluarkan HANYA objek JSON valid (tanpa teks tambahan) berisi key `konsep`, `skema`, `ringkasan`, dan `sumber_id`."
        )
        ans_obj = {
            "konsep": ind,
            "skema": scheme,
            "ringkasan": _truncate_at_boundary(txt, 240),
            "sumber_id": doc_id,
        }
        a = json.dumps(ans_obj, ensure_ascii=False)
    elif mode == 1:
        q = (
            f"{ctx_block}\n\n"
            f"Susun ringkasan konsep `{ind}` dalam bentuk daftar bernomor tepat 3 poin (1., 2., 3.)."
        )
        a = (
            f"1. Topik/Konsep: {ind} (skema {scheme}, kode {code_val}).\n"
            f"2. Keterangan resmi: {txt}\n"
            f"3. Rujukan dokumentasi: [{doc_id}]."
        )
    else:
        sents = _split_sentences(txt)
        first_sent = (sents[0] if sents else txt).rstrip(".")
        q = (
            f"{ctx_block}\n\n"
            f"Jelaskan secara ringkas dalam maksimal 2 kalimat dan wajib akhiri dengan ID sumber `{doc_id}`."
        )
        a = f"{first_sent}. Keterangan ini berasal dari dokumentasi resmi {source_lbl}. [{doc_id}]"

    return {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
        "source": "bps_ont_ifeval",
        "category": "bps",
        "lang": "id",
        "source_document_id": doc_id,
        "family_id": fam_id,
        "split": split,
        "version": version,
    }


_PROC_REASON_NUM_RE = re.compile(
    r"Nilai periode (.+?) sebesar (-?\d+(?:\.\d+)?).*? dan periode (.+?) sebesar (-?\d+(?:\.\d+)?).*?"
    r"Rata-rata selama (\d+) periode terakhir adalah (-?\d+(?:\.\d+)?).*?"
    r"nilai tertinggi pada (.+?) \((-?\d+(?:\.\d+)?).*?\).*?"
    r"terendah pada (.+?) \((-?\d+(?:\.\d+)?)"
)
_ONTOLOGY_SCHEMES = frozenset(
    {"msind", "mskeg", "msvar", "sirusa", "sdsn", "sdsn_klasifikasi", "kbji2026", "kbli2025", "bps_indikator"}
)


def build_from_processed_corpus(
    corpus_dir: Path,
    max_facts: int,
    max_ifeval: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Derive BPS reasoning CoT & IFEval SFT directly from split train/validation corpus JSONLs."""
    sft_rows: List[Dict[str, Any]] = []
    ont_candidates: List[Tuple[str, Dict[str, Any]]] = []
    n_reason = 0

    for split_name in ("train", "validation"):
        p = corpus_dir / f"{split_name}.jsonl"
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if not isinstance(rec, dict):
                    continue
                scheme = str(rec.get("scheme") or "").strip()
                if scheme == "bps_reasoning" and (max_facts <= 0 or n_reason < max_facts):
                    txt = str(rec.get("text") or "").strip()
                    m = _PROC_REASON_NUM_RE.search(txt)
                    if not m:
                        continue
                    p1, v1_s, p2, v2_s, n_s, avg_s, pmax, vmax_s, pmin, vmin_s = m.groups()
                    dom = str(rec.get("region_name") or "BPS").strip()
                    ind = str(rec.get("indicator") or "Indikator BPS").strip()
                    ent_desc = str(rec.get("region_name") or "Indonesia").strip()
                    cat_desc = str(rec.get("topic") or "Umum").strip()
                    v1 = _parse_finite_decimal(v1_s)
                    v2 = _parse_finite_decimal(v2_s)
                    avg = _parse_finite_decimal(avg_s)
                    if v1 is None or v2 is None or avg is None:
                        continue
                    doc_id = str(rec.get("document_id") or f"bps_reason:{_deterministic_digest(txt, digest_size=8)}").strip()
                    fam_id = str(rec.get("family_id") or f"corpus:{doc_id}").strip()
                    unit = str(rec.get("unit") or "").strip()
                    source_lbl = str(rec.get("source") or f"BPS Tabel Dinamis ({dom})").strip()
                    ref_period = str(rec.get("reference_period") or f"{p1}..{p2}").strip()
                    u_str = f" {unit}" if unit else ""
                    ctx_header = (
                        f"Konteks Data Resmi BPS:\n"
                        f"- Indikator: {ind}\n"
                        f"- Domain: {dom}\n"
                        f"- Entitas: {ent_desc}\n"
                        f"- Kategori: {cat_desc}\n"
                        f"- Satuan: {unit if unit else 'tanpa satuan'}\n"
                        f"- Periode: {ref_period} ({p1}={v1_s}{u_str}; {p2}={v2_s}{u_str})\n"
                        f"- Rata-rata {n_s} periode: {avg_s}{u_str} (tertinggi {pmax}={vmax_s}{u_str}; terendah {pmin}={vmin_s}{u_str})\n"
                        f"- Sumber: {source_lbl}\n"
                        f"- ID Dokumen: {doc_id}"
                    )
                    digest = _deterministic_digest(doc_id, digest_size=10)
                    _emit_stat_sft_rows(
                        sft_rows,
                        doc_id=doc_id,
                        fam_id=fam_id,
                        split=split_name,
                        version="1.0.0",
                        dom=dom,
                        ind=ind,
                        ent_desc=ent_desc,
                        cat_desc=cat_desc,
                        unit=unit,
                        ctx_header=ctx_header,
                        p1=p1,
                        v1=v1,
                        p2=p2,
                        v2=v2,
                        n_periods=max(2, int(n_s)),
                        avg=avg,
                        total_sum=None,
                        digest=digest,
                        extra_avg_note=f" (tertinggi pada {pmax}: {vmax_s}{u_str}; terendah pada {pmin}: {vmin_s}{u_str})",
                    )
                    n_reason += 1
                elif scheme in _ONTOLOGY_SCHEMES:
                    ont_candidates.append((split_name, rec))

    rng = random.Random(seed)
    rng.shuffle(ont_candidates)
    chosen_ont = ont_candidates[:max_ifeval] if max_ifeval > 0 else ont_candidates
    for split_name, rec in chosen_ont:
        row = _format_ontology_sft_row(rec, manifest_version="1.0.0", explicit_split=split_name)
        if row is not None:
            sft_rows.append(row)
    return sft_rows


def _decimal_median_and_spread(vals: List[Decimal]) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else ((s[n // 2 - 1] + s[n // 2]) / Decimal(2)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    rng = s[-1] - s[0]
    mean = sum(s, Decimal(0)) / Decimal(n)
    var = sum(((v - mean) ** 2 for v in s), Decimal(0)) / Decimal(n)
    std = var.sqrt().quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if var > 0 else Decimal("0")
    return med, rng, std, mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _classify_series_trend(vals: List[Decimal]) -> str:
    if len(vals) < 2:
        return "stabil"
    ups = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
    downs = sum(1 for a, b in zip(vals, vals[1:]) if b < a)
    if ups > 0 and downs == 0:
        return "naik konsisten"
    if downs > 0 and ups == 0:
        return "menurun konsisten"
    if vals[-1] > vals[0]:
        return "fluktuatif dengan kecenderungan naik"
    if vals[-1] < vals[0]:
        return "fluktuatif dengan kecenderungan turun"
    return "stabil atau kembali ke titik awal"


def _emit_series_analytics_rows(
    sft_rows: List[Dict[str, Any]],
    *,
    doc_id: str,
    fam_id: str,
    split: str,
    version: str,
    dom: str,
    ind: str,
    ent_desc: str,
    cat_desc: str,
    unit: str,
    ctx_header: str,
    dec_pts: List[Tuple[str, Decimal]],
    digest: str,
) -> None:
    if len(dec_pts) < 3:
        return
    vals = [v for _, v in dec_pts]
    u_str = f" {unit}" if unit else ""
    med, rng_v, std_v, mean_v = _decimal_median_and_spread(vals)
    trend_lbl = _classify_series_trend(vals)
    max_pt = max(dec_pts, key=lambda x: x[1])
    min_pt = min(dec_pts, key=lambda x: x[1])
    p_first, v_first = dec_pts[0]
    p_last, v_last = dec_pts[-1]

    cagr_line = ""
    if v_first > Decimal("0") and v_last > Decimal("0") and len(dec_pts) >= 3:
        n_steps = len(dec_pts) - 1
        ratio_f = float(v_last / v_first)
        cagr_pct = Decimal(str(((ratio_f ** (1.0 / n_steps)) - 1.0) * 100.0)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        cagr_line = f"\n4. Laju pertumbuhan rata-rata per periode (CAGR {n_steps} langkah) = {_fmt_signed_decimal(cagr_pct)}%."

    if int(digest[:4], 16) % 2 == 0:
        q_spread = (
            f"{ctx_header}\n\n"
            f"Hitung median, rentang (maks - min), simpangan baku populasi, serta tentukan pola tren keseluruhan "
            f"selama {len(dec_pts)} periode tersebut."
        )
        a_spread = (
            f"Analisis sebaran dan tren:\n"
            f"1. Median dari {len(dec_pts)} periode = {_fmt_decimal(med)}{u_str} (mean = {_fmt_decimal(mean_v)}{u_str}).\n"
            f"2. Rentang = {_fmt_decimal(max_pt[1])} ({max_pt[0]}) - {_fmt_decimal(min_pt[1])} ({min_pt[0]}) = {_fmt_decimal(rng_v)}{u_str}.\n"
            f"3. Simpangan baku populasi = {_fmt_decimal(std_v)}{u_str}; pola pergerakan: {trend_lbl}.{cagr_line} [{doc_id}]"
        )
        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": q_spread},
                    {"role": "assistant", "content": a_spread},
                ],
                "source": "bps_stat_spread_cot",
                "category": "reasoning",
                "lang": "id",
                "source_document_id": doc_id,
                "family_id": fam_id,
                "split": split,
                "version": version,
            }
        )
    else:
        rows_md = "\n".join(f"| {p} | {_fmt_decimal(v)}{u_str} |" for p, v in dec_pts)
        q_md = (
            f"Sajikan deret indikator '{ind}' ({ent_desc}, {cat_desc}, sumber: {dom}) berikut "
            f"ke dalam tabel Markdown 2 kolom (`Periode | Nilai`), lalu beri 1 kalimat kesimpulan tren.\n\n"
            f"Data mentah ({doc_id}): " + "; ".join(f"{p}={_fmt_decimal(v)}{u_str}" for p, v in dec_pts)
        )
        a_md = (
            f"| Periode | Nilai |\n|---|---:|\n{rows_md}\n\n"
            f"Kesimpulan: Dari {p_first} ({_fmt_decimal(v_first)}{u_str}) ke {p_last} ({_fmt_decimal(v_last)}{u_str}), "
            f"pergerakan indikator tercatat {trend_lbl} dengan rentang {_fmt_decimal(rng_v)}{u_str}. [{doc_id}]"
        )
        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": q_md},
                    {"role": "assistant", "content": a_md},
                ],
                "source": "bps_table_markdown",
                "category": "bps",
                "lang": "id",
                "source_document_id": doc_id,
                "family_id": fam_id,
                "split": split,
                "version": version,
            }
        )


def build_from_dynamic_facts(
    facts_path: Path,
    max_facts: int,
    val_ratio: float = 0.05,
    doc_map: Optional[Dict[str, Tuple[str, str]]] = None,
    fam_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_recs: List[Dict[str, Any]] = []
    sft_rows: List[Dict[str, Any]] = []
    if not facts_path.exists():
        return raw_recs, sft_rows

    manifest_version = _read_manifest_version(facts_path)
    split_groups: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = {}
    accepted = 0
    with facts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fct = json.loads(line)
            if not isinstance(fct, dict):
                continue
            pts = fct.get("points") or []
            if not isinstance(pts, list) or len(pts) < 2:
                continue

            dec_pts: List[Tuple[str, Decimal]] = []
            valid_series = True
            for pt in pts:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    valid_series = False
                    break
                p_lbl = str(pt[0]).strip()
                d_val = _parse_finite_decimal(pt[1])
                if not p_lbl or d_val is None:
                    valid_series = False
                    break
                dec_pts.append((p_lbl, d_val))
            if not valid_series or len(dec_pts) < 2:
                continue

            accepted += 1
            if max_facts > 0 and accepted > max_facts:
                break

            doc_id = str(fct.get("document_id") or "").strip()
            if not doc_id:
                doc_id = f"bps_fact:{_deterministic_digest(fct, digest_size=8)}"
            raw_fam = str(fct.get("family_id") or "").strip() or f"reason:{doc_id}"
            split, fam_id = _resolve_canonical_split(
                fct.get("split"), doc_id, raw_fam, val_ratio, doc_map, fam_map
            )
            version = str(fct.get("version") or manifest_version or "1.0.0").strip()

            dom = str(fct.get("domain_label") or "Indonesia").strip()
            ind = str(fct.get("indicator") or "Indikator BPS").strip()
            ent = str(fct.get("entity") or "").strip()
            ent_id = str(fct.get("entity_id") or fct.get("vervar_id") or "").strip()
            cat = str(fct.get("category") or "").strip()
            cat_id = str(fct.get("category_id") or fct.get("turvar_id") or "").strip()
            unit = str(fct.get("unit") or "").strip()
            source_lbl = str(fct.get("source") or f"BPS Tabel Dinamis ({dom})").strip()

            ent_desc = (
                f"{ent}" + (f" [entity_id={ent_id}]" if ent_id else "")
                if ent
                else f"level domain {dom}" + (f" [entity_id={ent_id}]" if ent_id else "")
            )
            cat_desc = (
                f"{cat}" + (f" [category_id={cat_id}]" if cat_id else "")
                if cat
                else (f"Umum [category_id={cat_id}]" if cat_id else "Umum")
            )
            unit_desc = unit if unit else "tanpa satuan"
            u_str = f" {unit}" if unit else ""

            p1, v1 = dec_pts[-2]
            p2, v2 = dec_pts[-1]
            vals = [v for _, v in dec_pts]
            max_pt = max(dec_pts, key=lambda x: x[1])
            min_pt = min(dec_pts, key=lambda x: x[1])

            diff = v2 - v1
            total_sum = sum(vals, Decimal(0))
            avg = (total_sum / Decimal(len(vals))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            is_pct = _is_percentage_unit(unit)

            v1_str = _fmt_decimal(v1)
            v2_str = _fmt_decimal(v2)
            diff_signed_str = _fmt_signed_decimal(diff)
            total_sum_str = _fmt_decimal(total_sum)
            avg_str = _fmt_decimal(avg)

            pct_step = ""
            if abs(v1) > Decimal("1e-12"):
                rel_pct = ((diff / abs(v1)) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                rel_pct_signed = _fmt_signed_decimal(rel_pct)
                if is_pct:
                    diff_phrase = f"{diff_signed_str} poin persentase (perubahan relatif {rel_pct_signed}%)"
                else:
                    diff_phrase = f"{diff_signed_str}{u_str} (perubahan relatif {rel_pct_signed}%)"
            else:
                if is_pct:
                    diff_phrase = f"{diff_signed_str} poin persentase"
                else:
                    diff_phrase = f"{diff_signed_str}{u_str}"

            digest = _deterministic_digest(
                {
                    "source_document_id": doc_id,
                    "family_id": fam_id,
                    "domain": dom,
                    "indicator": ind,
                    "entity": ent,
                    "entity_id": ent_id,
                    "category": cat,
                    "category_id": cat_id,
                    "unit": unit,
                    "source": source_lbl,
                    "points": [[p, _fmt_decimal(v)] for p, v in dec_pts],
                },
                digest_size=10,
            )
            reason_doc_id = f"bps_reason:{digest}"

            prose = (
                f"Analisis Kuantitatif BPS {dom}: Indikator {ind}, kategori {cat_desc}, untuk {ent_desc}. "
                f"Nilai periode {p1} sebesar {v1_str}{u_str} dan periode {p2} sebesar {v2_str}{u_str}, "
                f"sehingga terjadi perubahan {diff_phrase}. Rata-rata selama {len(dec_pts)} periode terakhir "
                f"adalah {avg_str}{u_str}, dengan nilai tertinggi pada {max_pt[0]} ({_fmt_decimal(max_pt[1])}{u_str}) "
                f"dan terendah pada {min_pt[0]} ({_fmt_decimal(min_pt[1])}{u_str})."
            )
            raw_recs.append(
                {
                    "document_id": reason_doc_id,
                    "source_document_id": doc_id,
                    "family_id": fam_id,
                    "split": split,
                    "version": version,
                    "text": prose,
                    "language": "id",
                    "topic": "penalaran_statistik_bps",
                    "indicator": ind[:120],
                    "region_code": None,
                    "region_name": dom,
                    "reference_period": f"{dec_pts[0][0]}..{p2}",
                    "unit": unit or None,
                    "population": None,
                    "source": source_lbl,
                    "source_url": None,
                    "license_status": "bps_open_data",
                    "scheme": "bps_reasoning",
                    "code": None,
                }
            )

            series_txt = "; ".join(f"{p}={_fmt_decimal(v)}{u_str}" for p, v in dec_pts)
            ctx_header = (
                f"Konteks Data Resmi BPS:\n"
                f"- Indikator: {ind}\n"
                f"- Domain: {dom}\n"
                f"- Entitas: {ent_desc}\n"
                f"- Kategori: {cat_desc}\n"
                f"- Satuan: {unit_desc}\n"
                f"- Periode: {dec_pts[0][0]} s.d. {p2} (deret: {series_txt})\n"
                f"- Sumber: {source_lbl}\n"
                f"- ID Dokumen: {doc_id}"
            )
            _emit_stat_sft_rows(
                sft_rows,
                doc_id=doc_id,
                fam_id=fam_id,
                split=split,
                version=version,
                dom=dom,
                ind=ind,
                ent_desc=ent_desc,
                cat_desc=cat_desc,
                unit=unit,
                ctx_header=ctx_header,
                p1=p1,
                v1=v1,
                p2=p2,
                v2=v2,
                n_periods=len(dec_pts),
                avg=avg,
                total_sum=total_sum,
                digest=digest,
            )
            _emit_series_analytics_rows(
                sft_rows,
                doc_id=doc_id,
                fam_id=fam_id,
                split=split,
                version=version,
                dom=dom,
                ind=ind,
                ent_desc=ent_desc,
                cat_desc=cat_desc,
                unit=unit,
                ctx_header=ctx_header,
                dec_pts=dec_pts,
                digest=digest,
            )
            grp_key = (split, dom, ind, p2, unit)
            split_groups.setdefault(grp_key, []).append(
                {"doc_id": doc_id, "fam_id": fam_id, "label": f"{ent_desc} ({cat_desc})", "val": v2}
            )

    # Emit split-isolated cross-entity comparison SFT (never crosses train/validation/test)
    for (g_split, g_dom, g_ind, g_p, g_unit), items in sorted(split_groups.items()):
        uniq_items: Dict[str, Dict[str, Any]] = {}
        for it in items:
            uniq_items.setdefault(it["label"], it)
        if len(uniq_items) < 2:
            continue
        ranked = sorted(uniq_items.values(), key=lambda x: x["val"], reverse=True)[:5]
        if ranked[0]["val"] == ranked[1]["val"]:
            continue
        u_str = f" {g_unit}" if g_unit else ""
        lines_ctx = [f"- {it['label']}: {_fmt_decimal(it['val'])}{u_str} [{it['doc_id']}]" for it in ranked]
        top_it, sec_it, low_it = ranked[0], ranked[1], ranked[-1]
        gap = top_it["val"] - sec_it["val"]
        q_cmp = (
            f"Perbandingan Data BPS {g_dom} (Indikator: {g_ind}, Periode: {g_p}):\n"
            + "\n".join(lines_ctx)
            + "\n\nTentukan peringkat tertinggi dan terendah, hitung selisih antara peringkat 1 dan peringkat 2, lalu sebutkan ID sumber."
        )
        a_cmp = (
            f"Hasil perbandingan ({g_p}):\n"
            f"1. Peringkat tertinggi: {top_it['label']} sebesar {_fmt_decimal(top_it['val'])}{u_str} [{top_it['doc_id']}].\n"
            f"2. Peringkat terendah pada daftar: {low_it['label']} sebesar {_fmt_decimal(low_it['val'])}{u_str} [{low_it['doc_id']}].\n"
            f"3. Selisih peringkat 1 dan 2 = {_fmt_decimal(top_it['val'])} - {_fmt_decimal(sec_it['val'])} = {_fmt_decimal(gap)}{u_str}."
        )
        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": q_cmp},
                    {"role": "assistant", "content": a_cmp},
                ],
                "source": "bps_cross_compare_cot",
                "category": "reasoning",
                "lang": "id",
                "source_document_id": top_it["doc_id"],
                "source_document_ids": [it["doc_id"] for it in ranked],
                "family_id": f"cmp:{g_split}:{_deterministic_digest(g_dom + g_ind + g_p, digest_size=6)}",
                "split": g_split,
                "version": manifest_version,
            }
        )

    return raw_recs, sft_rows


def build_ifeval_from_ontology(
    ont_path: Path,
    max_items: int,
    seed: int,
    val_ratio: float = 0.05,
    doc_map: Optional[Dict[str, Tuple[str, str]]] = None,
    fam_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    if not ont_path.exists():
        return []
    manifest_version = _read_manifest_version(ont_path)
    recs: List[Dict[str, Any]] = []
    with ont_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                recs.append(obj)
    rng = random.Random(seed)
    rng.shuffle(recs)
    chosen = recs[:max_items] if max_items > 0 else recs
    sft_rows: List[Dict[str, Any]] = []
    for r in chosen:
        row = _format_ontology_sft_row(
            r, manifest_version=manifest_version, val_ratio=val_ratio, doc_map=doc_map, fam_map=fam_map
        )
        if row is not None:
            sft_rows.append(row)
    return sft_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic BPS statistical reasoning & IFEval datasets")
    parser.add_argument("--facts", type=Path, default=Path("data/raw/bps_dynamic_verbalized/structured_facts.jsonl"))
    parser.add_argument("--ontology", type=Path, default=None, help="Optional ontology JSONL path (defaults to data/raw/bps_ontology/records.jsonl if present)")
    parser.add_argument("--optional-facts", action="store_true", help="Allow missing --facts when generating from --ontology only")
    parser.add_argument("--require-ontology", action="store_true", help="Fail if ontology input is missing")
    parser.add_argument("--raw-out", type=Path, default=Path("data/raw/bps_synthetic_reasoning"))
    parser.add_argument("--sft-out", type=Path, default=Path("data/processed/allstats_v0.3/bps_reasoning_ifeval_sft.jsonl"))
    parser.add_argument("--sft-val-out", type=Path, default=None, help="Optional separate validation SFT JSONL output")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Optional processed corpus dir with train/validation/test.jsonl for canonical split alignment")
    parser.add_argument("--from-processed-corpus", action="store_true", help="Generate SFT rows directly from train/validation.jsonl in --corpus-dir when raw facts/ontology are absent (e.g., Colab)")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Deterministic family-level validation split ratio when input lacks 'split'")
    parser.add_argument("--include-test", action="store_true", help="Keep test-split rows in --sft-out (disabled by default to prevent leakage)")
    parser.add_argument("--max-facts", type=int, default=6000)
    parser.add_argument("--max-ifeval", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ont_explicit = args.ontology is not None
    ont_path = args.ontology if args.ontology is not None else Path("data/raw/bps_ontology/records.jsonl")
    corpus_dir = args.corpus_dir if args.corpus_dir is not None else (
        args.sft_out.parent if (args.sft_out.parent / "train.jsonl").is_file() else Path("data/processed/allstats_v0.3")
    )
    doc_map, fam_map = _load_canonical_split_maps(corpus_dir)

    use_processed = bool(
        args.from_processed_corpus
        or (not args.facts.is_file() and not ont_path.is_file() and (corpus_dir / "train.jsonl").is_file())
    )
    facts_required = (not args.optional_facts) and (not use_processed)
    if facts_required and not args.facts.is_file():
        print(f"[Error] Required --facts input missing: {args.facts}", file=sys.stderr, flush=True)
        sys.exit(1)
    if (ont_explicit or args.require_ontology) and (not args.from_processed_corpus) and not ont_path.is_file():
        print(f"[Error] Required --ontology input missing: {ont_path}", file=sys.stderr, flush=True)
        sys.exit(1)

    raw_recs: List[Dict[str, Any]] = []
    dyn_sft: List[Dict[str, Any]] = []
    ont_sft: List[Dict[str, Any]] = []

    if use_processed:
        all_sft = build_from_processed_corpus(corpus_dir, args.max_facts, args.max_ifeval, args.seed)
        dyn_sft = [r for r in all_sft if r.get("source") != "bps_ont_ifeval"]
        ont_sft = [r for r in all_sft if r.get("source") == "bps_ont_ifeval"]
    else:
        if args.facts.is_file():
            raw_recs, dyn_sft = build_from_dynamic_facts(
                args.facts, args.max_facts, val_ratio=args.val_ratio, doc_map=doc_map, fam_map=fam_map
            )
        else:
            print(f"[Info] Optional --facts not found, skipping: {args.facts}", flush=True)

        if ont_path.is_file():
            ont_sft = build_ifeval_from_ontology(
                ont_path, args.max_ifeval, args.seed, val_ratio=args.val_ratio, doc_map=doc_map, fam_map=fam_map
            )
        else:
            print(f"[Info] Optional --ontology not found, skipping: {ont_path}", flush=True)

        all_sft = dyn_sft + ont_sft
    test_excluded = 0
    if not args.include_test:
        filtered_sft = [r for r in all_sft if r.get("split") != "test"]
        test_excluded = len(all_sft) - len(filtered_sft)
        all_sft = filtered_sft
    if not all_sft:
        print("[Error] Zero SFT rows generated from inputs; aborting without modifying outputs.", file=sys.stderr, flush=True)
        sys.exit(1)
    if facts_required and not raw_recs:
        print("[Error] Zero raw reasoning records generated from required --facts; aborting without modifying outputs.", file=sys.stderr, flush=True)
        sys.exit(1)

    random.Random(args.seed).shuffle(all_sft)

    staged: List[Tuple[Path, Path]] = []
    try:
        if raw_recs:
            args.raw_out.mkdir(parents=True, exist_ok=True)
            rec_path = args.raw_out / "records.jsonl"
            man_path = args.raw_out / "source_manifest.json"
            rec_tmp = _write_jsonl_atomic(rec_path, raw_recs)
            staged.append((rec_tmp, rec_path))
            man = {
                "source_id": "bps_synthetic_reasoning",
                "source_name": "Deterministic Quantitative Reasoning Derived from BPS Dynamic Indicators",
                "source_kind": "synthetic_verified",
                "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "version": "1.0.0",
                "sha256": sha256_file(rec_tmp),
                "license_status": "bps_open_data",
                "source_url": None,
                "processing_status": "acquired",
                "record_count": len(raw_recs),
            }
            man_tmp = _write_text_atomic(man_path, json.dumps(man, indent=2))
            staged.append((man_tmp, man_path))

        if args.sft_val_out is not None:
            train_sft = [r for r in all_sft if r.get("split") == "train"]
            val_sft = [r for r in all_sft if r.get("split") == "validation"]
            if not train_sft:
                raise RuntimeError("No train SFT rows available after split separation.")
            if not val_sft:
                raise RuntimeError("No validation SFT rows available when --sft-val-out was requested.")
            sft_tmp = _write_jsonl_atomic(args.sft_out, train_sft)
            staged.append((sft_tmp, args.sft_out))
            val_tmp = _write_jsonl_atomic(args.sft_val_out, val_sft)
            staged.append((val_tmp, args.sft_val_out))
        else:
            sft_tmp = _write_jsonl_atomic(args.sft_out, all_sft)
            staged.append((sft_tmp, args.sft_out))

        for tmp_path, dst_path in staged:
            os.replace(tmp_path, dst_path)
    except Exception:
        for tmp_path, _ in staged:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    split_counts: Dict[str, int] = {}
    for row in all_sft:
        sp = str(row.get("split") or "unknown")
        split_counts[sp] = split_counts.get(sp, 0) + 1

    print(
        f"Generated BPS reasoning & IFEval: raw_records={len(raw_recs):,}, "
        f"sft_cot={len(dyn_sft):,}, sft_ifeval={len(ont_sft):,}, test_excluded={test_excluded:,}, total_sft={len(all_sft):,}, "
        f"splits={split_counts} -> {args.sft_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
