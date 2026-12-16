#!/usr/bin/env python3
"""
Allstats AI — Deterministic BPS Statistical Reasoning & IFEval Generator.

Generates two zero-hallucination, PII-free datasets from acquired official BPS sources:
1. `data/raw/bps_synthetic_reasoning/records.jsonl` (+ `source_manifest.json`)
   for `examples/build_corpus.rs` -> `data/processed/allstats_v0.3/`.
2. `data/processed/allstats_v0.3/bps_reasoning_ifeval_sft.jsonl` (`{"messages":...}`)
   training step-by-step statistical math CoT and strict IFEval-ID formatting.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List


SYS_PROMPT = (
    "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang jujur, "
    "teliti menghitung langkah demi langkah, dan selalu mematuhi format instruksi."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_from_dynamic_facts(
    facts_path: Path, max_facts: int
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_recs: List[Dict[str, Any]] = []
    sft_rows: List[Dict[str, Any]] = []
    if not facts_path.exists():
        return raw_recs, sft_rows

    count = 0
    with facts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fct = json.loads(line)
            pts = fct.get("points") or []
            if len(pts) < 2:
                continue
            try:
                p1, v1 = str(pts[-2][0]), float(pts[-2][1])
                p2, v2 = str(pts[-1][0]), float(pts[-1][1])
                vals = [float(v) for _, v in pts]
                max_pt = max(pts, key=lambda x: float(x[1]))
                min_pt = min(pts, key=lambda x: float(x[1]))
            except (TypeError, ValueError, IndexError):
                continue
            count += 1
            if max_facts > 0 and count > max_facts:
                break

            doc_id = str(fct["document_id"])
            dom = str(fct.get("domain_label") or "Indonesia")
            ind = str(fct.get("indicator") or "Indikator BPS")
            ent = str(fct.get("entity") or dom)
            cat = str(fct.get("category") or "")
            unit = str(fct.get("unit") or "").strip()
            u_str = f" {unit}" if unit else ""
            cat_str = f" ({cat})" if cat else ""

            diff = v2 - v1
            avg = sum(vals) / len(vals)

            pct_step = ""
            pct_json = None
            if abs(v1) > 1e-9:
                pct = (diff / abs(v1)) * 100.0
                pct_json = round(pct, 2)
                pct_step = (
                    f"3. Persentase perubahan = ({diff:+g} / {abs(v1):g}) x 100% = {pct:+.2f}%."
                )
            else:
                pct_step = "3. Nilai dasar nol sehingga persentase perubahan tidak dihitung."

            prose = (
                f"Analisis Kuantitatif BPS {dom}: Indikator {ind}{cat_str} untuk {ent}. "
                f"Nilai periode {p1} sebesar {v1:g}{u_str} dan periode {p2} sebesar {v2:g}{u_str}, "
                f"sehingga selisih perubahannya {diff:+g}{u_str}. Rata-rata selama {len(pts)} periode terakhir "
                f"adalah {avg:.2f}{u_str}, dengan nilai tertinggi pada {max_pt[0]} ({float(max_pt[1]):g}{u_str}) "
                f"dan terendah pada {min_pt[0]} ({float(min_pt[1]):g}{u_str})."
            )
            raw_recs.append(
                {
                    "document_id": f"bps_reason:{count:06d}",
                    "family_id": f"reason:{doc_id}",
                    "text": prose,
                    "language": "id",
                    "topic": "penalaran_statistik_bps",
                    "indicator": ind[:120],
                    "region_code": None,
                    "region_name": dom,
                    "reference_period": None,
                    "unit": unit or None,
                    "population": None,
                    "source": f"BPS Penalaran Kuantitatif ({dom})",
                    "source_url": None,
                    "license_status": "bps_open_data",
                    "scheme": "bps_reasoning",
                    "code": None,
                }
            )

            # SFT 1: Step-by-step reasoning CoT
            series_txt = "; ".join(f"{p}={float(v):g}{u_str}" for p, v in pts)
            q_cot = (
                f"Data resmi BPS {dom} untuk {ind}{cat_str} ({ent}): {series_txt}.\n"
                f"Hitung selisih dan persentase perubahan dari {p1} ke {p2} beserta rata-ratanya langkah demi langkah."
            )
            a_cot = (
                f"Langkah perhitungan:\n"
                f"1. Nilai awal ({p1}) = {v1:g}{u_str}, nilai akhir ({p2}) = {v2:g}{u_str}.\n"
                f"2. Selisih perubahan = {v2:g} - {v1:g} = {diff:+g}{u_str}.\n"
                f"{pct_step}\n"
                f"4. Rata-rata {len(pts)} periode = {sum(vals):g} / {len(pts)} = {avg:.2f}{u_str}. [{doc_id}]"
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
                }
            )

            # SFT 2: Strict IFEval JSON formatting
            if count % 2 == 0:
                q_json = (
                    f"Berdasarkan data {ind} ({ent}, {dom}): {series_txt}. "
                    f"Jawab HANYA dalam format JSON valid dengan key `indikator`, `periode_terakhir`, "
                    f"`nilai_terakhir`, `perubahan_persen`, dan `sumber_id`."
                )
                payload_json = {
                    "indikator": ind,
                    "periode_terakhir": p2,
                    "nilai_terakhir": round(v2, 4),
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
                    }
                )

    return raw_recs, sft_rows


def build_ifeval_from_ontology(
    ont_path: Path, max_items: int, seed: int
) -> List[Dict[str, Any]]:
    if not ont_path.exists():
        return []
    recs: List[Dict[str, Any]] = []
    with ont_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                recs.append(json.loads(s))
    rng = random.Random(seed)
    rng.shuffle(recs)
    chosen = recs[:max_items]
    sft_rows: List[Dict[str, Any]] = []

    for i, r in enumerate(chosen):
        doc_id = str(r.get("document_id") or "")
        txt = str(r.get("text") or "").strip()
        ind = str(r.get("indicator") or r.get("scheme") or "konsep statistik BPS")
        if len(txt) < 40:
            continue

        mode = i % 3
        if mode == 0:
            # JSON constraint
            q = (
                f"Konteks:\n{txt}\n\n"
                f"Keluarkan HANYA objek JSON valid (tanpa teks tambahan) berisi key `konsep`, `skema`, `ringkasan`, dan `sumber_id`."
            )
            ans_obj = {
                "konsep": ind,
                "skema": str(r.get("scheme") or "bps"),
                "ringkasan": txt[:240],
                "sumber_id": doc_id,
            }
            a = json.dumps(ans_obj, ensure_ascii=False)
        elif mode == 1:
            # Numbered 3-point list constraint
            q = (
                f"Konteks:\n{txt}\n\n"
                f"Susun ringkasan konsep `{ind}` dalam bentuk daftar bernomor tepat 3 poin (1., 2., 3.)."
            )
            code_val = r.get("code") or "-"
            a = (
                f"1. Topik/Konsep: {ind} (skema {r.get('scheme', 'bps')}, kode {code_val}).\n"
                f"2. Keterangan resmi: {txt}\n"
                f"3. Rujukan dokumentasi: [{doc_id}]."
            )
        else:
            # Strict max-2-sentence + citation constraint
            first_sent = txt.split(". ")[0].strip().rstrip(".")
            q = (
                f"Konteks:\n{txt}\n\n"
                f"Jelaskan secara ringkas dalam maksimal 2 kalimat dan wajib akhiri dengan ID sumber `{doc_id}`."
            )
            a = f"{first_sent}. Keterangan ini berasal dari dokumentasi resmi {r.get('source', 'BPS')}. [{doc_id}]"

        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
                "source": "bps_ont_ifeval",
                "category": "bps",
                "lang": "id",
            }
        )
    return sft_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic BPS statistical reasoning & IFEval datasets")
    parser.add_argument("--facts", type=Path, default=Path("data/raw/bps_dynamic_verbalized/structured_facts.jsonl"))
    parser.add_argument("--ontology", type=Path, default=Path("data/raw/bps_ontology/records.jsonl"))
    parser.add_argument("--raw-out", type=Path, default=Path("data/raw/bps_synthetic_reasoning"))
    parser.add_argument("--sft-out", type=Path, default=Path("data/processed/allstats_v0.3/bps_reasoning_ifeval_sft.jsonl"))
    parser.add_argument("--max-facts", type=int, default=6000)
    parser.add_argument("--max-ifeval", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_recs, dyn_sft = build_from_dynamic_facts(args.facts, args.max_facts)
    ont_sft = build_ifeval_from_ontology(args.ontology, args.max_ifeval, args.seed)
    all_sft = dyn_sft + ont_sft
    random.Random(args.seed).shuffle(all_sft)

    if raw_recs:
        args.raw_out.mkdir(parents=True, exist_ok=True)
        rec_path = args.raw_out / "records.jsonl"
        man_path = args.raw_out / "source_manifest.json"
        with rec_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in raw_recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        man = {
            "source_id": "bps_synthetic_reasoning",
            "source_name": "Deterministic Quantitative Reasoning Derived from BPS Dynamic Indicators",
            "source_kind": "synthetic_verified",
            "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": "1.0.0",
            "sha256": sha256_file(rec_path),
            "license_status": "bps_open_data",
            "source_url": None,
            "processing_status": "acquired",
            "record_count": len(raw_recs),
        }
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")

    args.sft_out.parent.mkdir(parents=True, exist_ok=True)
    with args.sft_out.open("w", encoding="utf-8", newline="\n") as sf:
        for row in all_sft:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Generated BPS reasoning & IFEval: raw_records={len(raw_recs):,}, "
        f"sft_cot={len(dyn_sft):,}, sft_ifeval={len(ont_sft):,}, total_sft={len(all_sft):,} -> {args.sft_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
