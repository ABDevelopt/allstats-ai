#!/usr/bin/env python3
"""
Build Stage 2 Multi-Skill SFT (~150K) and Stage 3 DPO (~15K) datasets for Allstats AI.

Target SFT composition (with <= 30% English cap across the final mix):
  - 35% BPS Statistics (Direct/RAG/CoT/IFEval/Abstain)
  - 25% Reasoning & Math (Indonesian BPS CoT + MetaMathQA / GSM8K)
  - 20% General Instruction (alpaca-gpt4-indonesian / alpaca-id-cleaned / tulu-3)
  - 20% Coding (Indonesian stat Python/SQL/Rust + flytech/iamtarun)

Target DPO composition:
  - 50% BPS Preference Pairs (factual precision, abstain/anti-hallucination, anti-repetition, IFEval)
  - 50% General Alignment DPO Pairs (ultrafeedback_binarized / capybara-dpo)
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


SYSTEM_BPS = (
    "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang membantu analisis data BPS, "
    "penalaran kuantitatif, pemrograman, dan instruksi umum secara akurat serta jujur."
)
SYSTEM_CODE = (
    "Anda adalah Allstats AI, asisten pemrograman dan analisis data statistik yang menulis kode "
    "bersih, akurat, dan siap dijalankan."
)

EN_RATIO_CAP = 0.30

_SENT_SPLIT_RE = re.compile(
    r"(?<!\bNo)(?<!\bRp)(?<!\bdkk)(?<!\bdll)(?<!\bdsb)(?<!\byth)(?<!\bSdr)(?<!\bProf)(?<!\bDr)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)
_RE_NIK_16 = re.compile(r"(?<!\d)\d{16}(?!\d)")
_RE_PHONE_ID = re.compile(r"(?<!\d)(?:\+62|62|0)8[1-9]\d{7,10}(?!\d)")
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def _redact_non_bps_email(match: re.Match[str]) -> str:
    addr = match.group(0)
    return addr if addr.lower().endswith("bps.go.id") else "[REDACTED_EMAIL]"


def _sanitize_text_pii(text: str) -> str:
    if not text:
        return text
    text = _RE_NIK_16.sub("[REDACTED_16DIGIT]", text)
    text = _RE_PHONE_ID.sub("[REDACTED_PHONE]", text)
    if "@" in text:
        text = _RE_EMAIL.sub(_redact_non_bps_email, text)
    return text


def _sanitize_row_pii(row: Dict[str, Any]) -> Dict[str, Any]:
    """Scrubs 16-digit IDs, Indonesian mobile numbers, and non-BPS emails across SFT/DPO turns."""
    out = dict(row)
    for msg_key in ("messages", "prompt_messages"):
        msgs = out.get(msg_key)
        if isinstance(msgs, list):
            out[msg_key] = [
                {**m, "content": _sanitize_text_pii(str(m.get("content") or ""))}
                if isinstance(m, dict) and "content" in m
                else m
                for m in msgs
            ]
    for branch_key in ("chosen", "rejected"):
        val = out.get(branch_key)
        if isinstance(val, str):
            out[branch_key] = _sanitize_text_pii(val)
    return out


def _read_jsonl(path: Optional[Path], limit: int = 0) -> List[Dict[str, Any]]:
    if not path or not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
                if limit > 0 and len(rows) >= limit:
                    break
    return rows


def _write_jsonl_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(_sanitize_row_pii(row), ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _norm_split_label(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip().lower()
    if s in ("val", "valid", "validation", "dev"):
        return "validation"
    if s in ("train", "tr"):
        return "train"
    if s == "test":
        return "test"
    return ""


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
    return d if d.is_finite() else None


def _fmt_decimal(d: Decimal) -> str:
    s = f"{d:f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("", "-0"):
        return "0"
    return s


def _fmt_signed_decimal(d: Decimal) -> str:
    s = _fmt_decimal(d)
    return f"+{s}" if d > 0 else s


def _json_number(d: Decimal) -> Any:
    if d == d.to_integral_value():
        return int(d)
    if abs(d) < Decimal("0.0001") or abs(d) >= Decimal("1e15"):
        return _fmt_decimal(d)
    return float(d)


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(cleaned) if len(p.strip()) > 0]
    return parts if parts else [cleaned]


def _cut_at_sentence_boundary(text: str, max_chars: int) -> Tuple[str, List[str]]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return "", []
    sents = _split_sentences(cleaned)
    chosen: List[str] = []
    cur_len = 0
    for s in sents:
        add = len(s) + (1 if chosen else 0)
        if cur_len + add <= max_chars:
            chosen.append(s)
            cur_len += add
        else:
            break
    if chosen:
        snippet = " ".join(chosen)
        usable = [s for s in chosen if len(s) > 20]
        return snippet, usable
    # Fallback for a single long sentence > max_chars: cut at word boundary.
    prefix = cleaned[:max_chars]
    last_sp = prefix.rfind(" ")
    if last_sp > max_chars // 2:
        prefix = prefix[:last_sp]
    snippet = prefix.rstrip(",;:")
    usable = [snippet] if len(snippet) > 20 else []
    return snippet, usable


def _extract_fact_context(f: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    pts = f.get("points") or []
    var_label = str(f.get("indicator") or f.get("var_label") or "").strip()
    if not var_label:
        return None

    domain = str(f.get("domain_label") or f.get("domain_name") or "Indonesia").strip()
    entity = str(f.get("entity") or "").strip()
    entity_id = str(f.get("entity_id") or f.get("vervar_id") or "").strip()
    category = str(f.get("category") or "").strip()
    category_id = str(f.get("category_id") or f.get("turvar_id") or "").strip()
    unit = str(f.get("unit") or "").strip()

    if pts:
        dec_pts: List[Tuple[str, Decimal]] = []
        for pt in pts:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                return None
            p_lbl = str(pt[0]).strip()
            d_val = _parse_finite_decimal(pt[1])
            if not p_lbl or d_val is None:
                return None
            dec_pts.append((p_lbl, d_val))
        period = dec_pts[-1][0]
        val_dec = dec_pts[-1][1]
    else:
        dec_pts = []
        period = str(f.get("period_label") or f.get("th_id") or "").strip()
        val_dec = _parse_finite_decimal(f.get("value"))
        if not period or val_dec is None:
            return None

    if entity:
        scope_str = (
            f"entitas '{entity}'"
            + (f" [entity_id={entity_id}]" if entity_id else "")
            + f" pada domain {domain}"
        )
        entity_label = entity + (f" [entity_id={entity_id}]" if entity_id else "")
    else:
        scope_str = (
            f"domain {domain} (agregat domain, tanpa sub-entitas)"
            + (f" [entity_id={entity_id}]" if entity_id else "")
        )
        entity_label = f"agregat domain {domain}" + (f" [entity_id={entity_id}]" if entity_id else "")

    cat_label = (
        f"{category}" + (f" [category_id={category_id}]" if category_id else "")
        if category
        else (f"Umum [category_id={category_id}]" if category_id else "Umum")
    )
    unit_suffix = f" {unit}" if unit else ""
    unit_desc = unit if unit else "tanpa satuan"
    doc_id = str(f.get("document_id") or f.get("source_document_id") or "").strip()
    fam_id = str(f.get("family_id") or "").strip() or (f"fact:{doc_id}" if doc_id else "")

    return {
        "indicator": var_label,
        "domain": domain,
        "entity": entity,
        "entity_id": entity_id,
        "entity_label": entity_label,
        "scope_str": scope_str,
        "category": category,
        "category_id": category_id,
        "cat_label": cat_label,
        "period": period,
        "unit": unit,
        "unit_suffix": unit_suffix,
        "unit_desc": unit_desc,
        "val_dec": val_dec,
        "val_str": _fmt_decimal(val_dec),
        "dec_pts": dec_pts,
        "source_document_id": doc_id,
        "family_id": fam_id,
    }


def _norm_messages(raw: Any, default_system: str = SYSTEM_BPS) -> Optional[List[Dict[str, str]]]:
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    out: List[Dict[str, str]] = []
    has_sys = False
    for m in raw:
        if not isinstance(m, dict):
            return None
        role = str(m.get("role") or m.get("from") or "").strip().lower()
        content = str(m.get("content") or m.get("value") or "").strip()
        if not content:
            continue
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "bot"):
            role = "assistant"
        elif role == "system":
            has_sys = True
        else:
            continue
        out.append({"role": role, "content": content})
    if not any(m["role"] == "user" for m in out) or not any(m["role"] == "assistant" for m in out):
        return None
    if not has_sys:
        out.insert(0, {"role": "system", "content": default_system})
    return out


def _make_sft(
    user_text: str,
    assistant_text: str,
    source: str,
    category: str,
    lang: str = "id",
    system_text: str = SYSTEM_BPS,
    source_document_id: str = "",
    family_id: str = "",
    split: str = "",
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": assistant_text.strip()},
        ],
        "source": source,
        "category": category,
        "lang": lang,
    }
    if source_document_id:
        row["source_document_id"] = source_document_id
    if family_id:
        row["family_id"] = family_id
    if split:
        row["split"] = split
    return row


_BAD_SFT_MARKERS = (
    "<!doctype",
    "<html",
    "<body",
    "</body>",
    "<script",
    "saya adalah model bahasa ai",
    "sebagai model bahasa ai",
    "as an ai language model",
    "as a large language model",
)


def _is_clean_sft_messages(msgs: List[Dict[str, str]]) -> bool:
    if len(msgs) < 2:
        return False
    total_chars = 0
    asst_found = False
    for m in msgs:
        txt = str(m.get("content") or "").strip()
        total_chars += len(txt)
        low = txt.lower()
        if any(bad in low for bad in _BAD_SFT_MARKERS):
            return False
        if m.get("role") == "assistant":
            asst_found = True
            if len(txt) < 4:
                return False
            if txt.count("```") % 2 != 0:
                return False
            words = low[:1400].split()
            if len(words) >= 24:
                trigrams = [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]
                if (len(set(trigrams)) / len(trigrams)) < 0.45:
                    return False
    return asst_found and 12 <= total_chars <= 4096


def _sft_prompt_and_answer_sigs(msgs: List[Dict[str, str]]) -> Tuple[str, str]:
    last_asst_idx = -1
    for idx in range(len(msgs) - 1, -1, -1):
        if str(msgs[idx].get("role") or "").lower() == "assistant":
            last_asst_idx = idx
            break
    prompt_parts = [
        f"{str(m.get('role') or '').lower()}:{re.sub(r'\\s+', ' ', str(m.get('content') or '').strip())}"
        for m in msgs[:last_asst_idx]
        if str(m.get("role") or "").lower() != "system"
    ]
    ans = re.sub(r"\s+", " ", str(msgs[last_asst_idx].get("content") or "").strip()) if last_asst_idx >= 0 else ""
    p_sig = hashlib.blake2b("\n".join(prompt_parts).encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
    a_sig = hashlib.blake2b(ans.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
    return p_sig, a_sig


def _dedup_and_resolve_sft(
    rows: Iterable[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Deduplicate across all categories and reject conflicting answers on identical prompts."""
    prompt_to_answer: Dict[str, str] = {}
    seen_full: set[str] = set()
    out: List[Dict[str, Any]] = []
    dups_removed = 0
    conflicts_resolved = 0

    for row in rows:
        row = _sanitize_row_pii(row)
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not _is_clean_sft_messages(msgs):
            continue
        p_sig, a_sig = _sft_prompt_and_answer_sigs(msgs)
        full_sig = f"{p_sig}:{a_sig}"
        if full_sig in seen_full:
            dups_removed += 1
            continue
        prev_ans = prompt_to_answer.get(p_sig)
        if prev_ans is not None and prev_ans != a_sig:
            conflicts_resolved += 1
            continue
        seen_full.add(full_sig)
        prompt_to_answer[p_sig] = a_sig
        out.append(row)
    return out, dups_removed, conflicts_resolved


def _build_bps_sft_pool(
    bps_rows: List[Dict[str, Any]],
    reasoning_rows: List[Dict[str, Any]],
    facts_rows: List[Dict[str, Any]],
    rng: random.Random,
    include_anchors: bool = True,
    split_tag: str = "",
) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []

    for r in reasoning_rows:
        msgs = _norm_messages(r.get("messages"), SYSTEM_BPS)
        if not msgs:
            continue
        cat = str(r.get("category") or "bps").strip()
        if cat not in ("bps", "reasoning"):
            cat = "bps"
        row_out: Dict[str, Any] = {
            "messages": msgs,
            "source": str(r.get("source") or "bps_reasoning_ifeval"),
            "category": cat,
            "lang": str(r.get("lang") or "id"),
        }
        for k in ("source_document_id", "family_id", "split", "version"):
            if r.get(k):
                row_out[k] = r[k]
        if split_tag and not row_out.get("split"):
            row_out["split"] = split_tag
        pool.append(row_out)

    abstain_targets = [
        ("tingkat kemiskinan Kabupaten Atlantis tahun 2045", "tahun 2045"),
        ("indeks ekspor antariksa Indonesia tahun 2099", "tahun 2099"),
        ("jumlah penduduk Pulau Fiktif X pada sensus 1901", "sensus 1901"),
        ("angka pengangguran Provinsi Nusantara Timur tahun 2050", "tahun 2050"),
        ("produksi komoditas hipotetis Y tahun 2038", "tahun 2038"),
    ]

    for idx, doc in enumerate(bps_rows):
        text = str(doc.get("text") or "").strip()
        if len(text) < 60:
            continue
        doc_id = str(doc.get("document_id") or doc.get("source_document_id") or "").strip()
        fam_id = str(doc.get("family_id") or "").strip() or (f"doc:{doc_id}" if doc_id else "")
        doc_split = _norm_split_label(doc.get("split")) or split_tag
        title = str(doc.get("title") or doc.get("topic") or "Statistik Resmi Indonesia").strip()
        topic = str(doc.get("topic") or "statistik").strip()

        # Cut cleanly at sentence boundaries BEFORE building targets so zero outside info leaks.
        snippet, sentences = _cut_at_sentence_boundary(text, max_chars=950)
        if len(snippet) < 40:
            continue
        summary = " ".join(sentences[:3]) if sentences else snippet

        mode = idx % 5
        if mode == 0:
            pool.append(
                _make_sft(
                    f"Ringkas poin utama dari materi BPS bertopik '{title}' berikut ini secara jelas:\n\n{snippet}",
                    summary,
                    "bps_corpus_summary",
                    "bps",
                    source_document_id=doc_id,
                    family_id=fam_id,
                    split=doc_split,
                )
            )
        elif mode == 1 and len(sentences) >= 2:
            pool.append(
                _make_sft(
                    f"Berdasarkan cuplikan dokumen BPS di bawah ini, jelaskan informasi utamanya dalam 2 kalimat.\n\n{snippet}",
                    " ".join(sentences[:2]),
                    "bps_corpus_2sent",
                    "bps",
                    source_document_id=doc_id,
                    family_id=fam_id,
                    split=doc_split,
                )
            )
        elif mode == 2 and len(sentences) >= 3:
            bullets = "\n".join(f"- {sentences[i]}" for i in range(3))
            pool.append(
                _make_sft(
                    f"Ekstrak tepat 3 poin ringkas mengenai {topic} dari kutipan BPS berikut:\n\n{snippet}",
                    bullets,
                    "bps_corpus_3bullets",
                    "bps",
                    source_document_id=doc_id,
                    family_id=fam_id,
                    split=doc_split,
                )
            )
        elif mode == 3:
            pool.append(
                _make_sft(
                    f"Apa penjelasan inti mengenai '{title}' berdasarkan rujukan resmi BPS berikut?\n\n{snippet}",
                    summary,
                    "bps_corpus_explain",
                    "bps",
                    source_document_id=doc_id,
                    family_id=fam_id,
                    split=doc_split,
                )
            )
        else:
            abstain_snip, _ = _cut_at_sentence_boundary(snippet, max_chars=600)
            fake_q, fake_tag = abstain_targets[idx % len(abstain_targets)]
            pool.append(
                _make_sft(
                    f"Berdasarkan cuplikan BPS berikut saja, sebutkan nilai pasti untuk {fake_q}:\n\n{abstain_snip}\n\nJika tidak tercantum, nyatakan secara jujur bahwa data tersebut tidak tersedia pada cuplikan.",
                    f"Berdasarkan cuplikan yang diberikan, informasi atau angka untuk {fake_tag} tersebut tidak tercantum sehingga tidak dapat dipastikan.",
                    "bps_abstain_grounded",
                    "bps",
                    source_document_id=doc_id,
                    family_id=fam_id,
                    split=doc_split,
                )
            )

    for idx, f in enumerate(facts_rows):
        fc = _extract_fact_context(f)
        if not fc:
            continue
        f_split = _norm_split_label(f.get("split")) or split_tag
        if idx % 2 == 0:
            pool.append(
                _make_sft(
                    f"Berapa nilai {fc['indicator']} (kategori: {fc['cat_label']}, satuan: {fc['unit_desc']}) "
                    f"untuk {fc['scope_str']} pada periode {fc['period']} berdasarkan data dinamis BPS?",
                    f"Berdasarkan data tabel dinamis BPS, nilai {fc['indicator']} (kategori: {fc['cat_label']}) "
                    f"untuk {fc['scope_str']} pada periode {fc['period']} adalah {fc['val_str']}{fc['unit_suffix']}.",
                    "bps_fact_qa",
                    "bps",
                    source_document_id=fc["source_document_id"],
                    family_id=fc["family_id"],
                    split=f_split,
                )
            )
        else:
            payload = json.dumps(
                {
                    "indikator": fc["indicator"],
                    "domain": fc["domain"],
                    "entitas": fc["entity_label"],
                    "kategori": fc["cat_label"],
                    "periode": fc["period"],
                    "nilai": _json_number(fc["val_dec"]),
                    "satuan": fc["unit"],
                },
                ensure_ascii=False,
            )
            pool.append(
                _make_sft(
                    f"Susun ringkasan fakta BPS berikut ke dalam tepat satu objek JSON valid tanpa teks tambahan "
                    f"(key: `indikator`, `domain`, `entitas`, `kategori`, `periode`, `nilai`, `satuan`): "
                    f"indikator {fc['indicator']}, domain {fc['domain']}, entitas {fc['entity_label']}, "
                    f"kategori {fc['cat_label']}, periode {fc['period']}, nilai {fc['val_str']}{fc['unit_suffix']} "
                    f"(satuan: {fc['unit_desc']}).",
                    payload,
                    "bps_fact_json_ifeval",
                    "bps",
                    source_document_id=fc["source_document_id"],
                    family_id=fc["family_id"],
                    split=f_split,
                )
            )

    if include_anchors:
        pool.extend(_build_conversation_anchors(facts_rows, rng))

    rng.shuffle(pool)
    return pool


def _build_conversation_anchors(
    facts_rows: List[Dict[str, Any]], rng: random.Random
) -> List[Dict[str, Any]]:
    single_pairs = [
        ("hai", "Hai! Saya Allstats AI, asisten statistik resmi Indonesia. Ada indikator BPS, klasifikasi KBLI/KBJI, hitung angka, atau kode yang ingin ditanyakan?"),
        ("halo", "Halo! Saya Allstats AI. Silakan tanyakan seputar data BPS, konsep statistik, penalaran hitungan, atau pemrograman."),
        ("selamat pagi", "Selamat pagi! Saya Allstats AI, siap membantu analisis statistik BPS dan pertanyaan Anda hari ini."),
        ("selamat siang", "Selamat siang! Ada topik statistik Indonesia, hitungan angka, atau kode analisis data yang bisa saya bantu?"),
        ("apa kabar?", "Kabar baik, terima kasih! Siap membantu Anda memahami data BPS maupun menyelesaikan perhitungan dan kode."),
        ("siapa kamu?", "Saya adalah Allstats AI, asisten statistik resmi Indonesia yang dikembangkan untuk membantu pemahaman data BPS, penalaran kuantitatif, dan pemrograman analisis data."),
        ("siapa nama kamu?", "Nama saya Allstats AI, asisten statistik Indonesia berbasis arsitektur Pure Rust."),
        ("kamu siapa dan apa tugasmu?", "Saya Allstats AI, asisten statistik Indonesia yang membantu pencarian konsep BPS, analisis data wilayah, perhitungan kuantitatif, serta penulisan kode analisis data."),
        ("terima kasih", "Sama-sama! Silakan hubungi saya kembali jika masih ada data atau konsep yang ingin dibahas."),
        ("apa itu inflasi?", "Inflasi adalah kecenderungan naiknya harga barang dan jasa secara umum dan terus-menerus dalam periode waktu tertentu, yang diukur BPS melalui perubahan Indeks Harga Konsumen (IHK)."),
        ("apa itu kemiskinan?", "Dalam metodologi BPS, kemiskinan diukur sebagai ketidakmampuan dari sisi ekonomi untuk memenuhi kebutuhan dasar makanan (setara 2.100 kilokalori per kapita per hari) dan bukan makanan yang diukur melalui Garis Kemiskinan."),
        ("apa itu TPT?", "Tingkat Pengangguran Terbuka (TPT) adalah persentase jumlah pengangguran terhadap total angkatan kerja (penduduk usia 15 tahun ke atas yang bekerja maupun sedang mencari pekerjaan)."),
        ("apa itu PDRB?", "Produk Domestik Regional Bruto (PDRB) adalah jumlah nilai tambah bruto yang dihasilkan oleh seluruh unit usaha di suatu daerah dalam periode tertentu."),
        ("apa itu IPM?", "Indeks Pembangunan Manusia (IPM) adalah indikator komposit BPS untuk mengukur capaian pembangunan kualitas hidup manusia dari dimensi umur panjang dan hidup sehat, pengetahuan, serta standar hidup layak."),
        ("apa perbedaan Tingkat Pengangguran Terbuka (TPT) dan Tingkat Partisipasi Angkatan Kerja (TPAK)?",
         "TPT mengukur persentase jumlah pengangguran terhadap jumlah angkatan kerja, sedangkan TPAK mengukur persentase penduduk usia kerja (15 tahun ke atas) yang aktif secara ekonomi baik bekerja maupun menganggur."),
        ("bagaimana cara menghitung pertumbuhan ekonomi Year-on-Year (YoY)?",
         "Pertumbuhan ekonomi YoY dihitung dengan membandingkan PDRB/PDB atas dasar harga konstan pada triwulan berjalan terhadap triwulan yang sama pada tahun sebelumnya: ((PDB_t - PDB_{t-4}) / PDB_{t-4}) * 100%."),
    ]
    anchors = [_make_sft(q, a, "bps_anchor_conv", "bps", split="train") for q, a in single_pairs]

    multi_turns = [
        [
            {"role": "system", "content": SYSTEM_BPS},
            {"role": "user", "content": "hai"},
            {"role": "assistant", "content": "Hai! Saya Allstats AI. Ada data BPS, konsep statistik, atau hitungan yang ingin dibahas?"},
            {"role": "user", "content": "apa itu inflasi?"},
            {"role": "assistant", "content": "Inflasi adalah kenaikan harga barang dan jasa secara umum dan terus-menerus, diukur BPS memakai Indeks Harga Konsumen (IHK)."},
            {"role": "user", "content": "apa itu kemiskinan?"},
            {"role": "assistant", "content": "Kemiskinan versi BPS adalah kondisi penduduk dengan rata-rata pengeluaran per kapita per bulan di bawah Garis Kemiskinan (kebutuhan dasar makanan 2.100 kkal dan nonmakanan)."},
        ],
        [
            {"role": "system", "content": SYSTEM_BPS},
            {"role": "user", "content": "halo"},
            {"role": "assistant", "content": "Halo! Ada topik statistik Indonesia atau pemrograman yang bisa saya bantu hari ini?"},
            {"role": "user", "content": "berapa 1+1?"},
            {"role": "assistant", "content": "1 + 1 = 2."},
            {"role": "user", "content": "apa itu TPT?"},
            {"role": "assistant", "content": "Tingkat Pengangguran Terbuka (TPT) adalah persentase jumlah pengangguran terhadap jumlah angkatan kerja."},
        ],
        [
            {"role": "system", "content": SYSTEM_BPS},
            {"role": "user", "content": "siapa kamu?"},
            {"role": "assistant", "content": "Saya adalah Allstats AI, asisten statistik resmi Indonesia."},
            {"role": "user", "content": "apa itu PDRB?"},
            {"role": "assistant", "content": "PDRB adalah total nilai tambah bruto barang dan jasa yang dihasilkan seluruh sektor ekonomi di suatu provinsi atau kabupaten/kota pada periode tertentu."},
            {"role": "user", "content": "tulis fungsi python menghitung rata-rata"},
            {"role": "assistant", "content": "```python\ndef rata_rata(data: list[float]) -> float:\n    if not data:\n        raise ValueError('List kosong')\n    return sum(data) / len(data)\n```"},
        ],
    ]
    for conv in multi_turns:
        anchors.append({"messages": conv, "source": "bps_anchor_multiturn", "category": "bps", "lang": "id", "split": "train"})

    if len(facts_rows) >= 4:
        sampled = rng.sample(facts_rows, min(40, len(facts_rows)))
        for idx in range(0, len(sampled) - 1, 2):
            fc1 = _extract_fact_context(sampled[idx])
            fc2 = _extract_fact_context(sampled[idx + 1])
            if not fc1 or not fc2 or fc1["indicator"] == fc2["indicator"]:
                continue
            anchors.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {"role": "user", "content": "hai"},
                        {"role": "assistant", "content": "Hai! Saya Allstats AI. Indikator BPS apa yang sedang Anda cari?"},
                        {
                            "role": "user",
                            "content": (
                                f"Berapa {fc1['indicator']} (kategori: {fc1['cat_label']}, satuan: {fc1['unit_desc']}) "
                                f"untuk {fc1['scope_str']} pada periode {fc1['period']}?"
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": (
                                f"Nilai {fc1['indicator']} (kategori: {fc1['cat_label']}) untuk {fc1['scope_str']} "
                                f"pada {fc1['period']} adalah {fc1['val_str']}{fc1['unit_suffix']}."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Sekarang ganti topik: berapa {fc2['indicator']} (kategori: {fc2['cat_label']}, "
                                f"satuan: {fc2['unit_desc']}) untuk {fc2['scope_str']} pada periode {fc2['period']}?"
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": (
                                f"Untuk {fc2['indicator']} (kategori: {fc2['cat_label']}) pada {fc2['scope_str']} "
                                f"periode {fc2['period']}, nilainya tercatat {fc2['val_str']}{fc2['unit_suffix']}."
                            ),
                        },
                    ],
                    "source": "bps_dynamic_multiturn_switch",
                    "category": "bps",
                    "lang": "id",
                    "split": "train",
                }
            )
    return anchors


def _build_local_reasoning_pool(
    facts_rows: List[Dict[str, Any]],
    reasoning_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    for r in reasoning_rows:
        src = str(r.get("source") or "")
        cat = str(r.get("category") or "")
        msgs = _norm_messages(r.get("messages"), SYSTEM_BPS)
        if not msgs:
            continue
        asst_txt = msgs[-1].get("content", "")
        if cat == "reasoning" or "cot" in src or "math" in src or "reason" in src or "Langkah perhitungan:" in asst_txt:
            row_out: Dict[str, Any] = {
                "messages": msgs,
                "source": src or "bps_stat_cot",
                "category": "reasoning",
                "lang": str(r.get("lang") or "id"),
            }
            for k in ("source_document_id", "family_id", "split", "version"):
                if r.get(k):
                    row_out[k] = r[k]
            pool.append(row_out)

    for k in range(1, 21):
        sp = "validation" if k % 10 == 0 else "train"
        ak = 800 + k * 75
        unemp = 32 + k * 5
        tpt = (Decimal(unemp) / Decimal(ak) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        pool.append(
            _make_sft(
                f"Wilayah contoh {k} mencatat {ak:,} ribu angkatan kerja dan {unemp:,} ribu pengangguran terbuka. Hitung TPT langkah demi langkah.",
                f"Langkah 1: TPT = (Pengangguran / Angkatan Kerja) x 100%.\nLangkah 2: ({unemp} / {ak}) x 100% = {tpt}%.\nKesimpulan: TPT sebesar {tpt}%.",
                "local_stat_cot_tpt",
                "reasoning",
                split=sp,
            )
        )
        ihk0 = Decimal("110.0") + Decimal(k) * Decimal("1.5")
        ihk1 = ihk0 + Decimal("2.5") + Decimal(k % 4) * Decimal("0.6")
        diff_ihk = ihk1 - ihk0
        inf = ((diff_ihk / ihk0) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        pool.append(
            _make_sft(
                f"IHK bulan ini naik dari {_fmt_decimal(ihk0)} tahun lalu menjadi {_fmt_decimal(ihk1)}. Hitung inflasi tahunan (YoY) secara rinci.",
                f"Langkah 1: Selisih IHK = {_fmt_decimal(ihk1)} - {_fmt_decimal(ihk0)} = {_fmt_decimal(diff_ihk)}.\nLangkah 2: Inflasi YoY = ({_fmt_decimal(diff_ihk)} / {_fmt_decimal(ihk0)}) x 100% = {inf}%.\nKesimpulan: Inflasi tahunan sebesar {inf}%.",
                "local_stat_cot_yoy",
                "reasoning",
                split=sp,
            )
        )
        tot_p = 1_500_000 + k * 120_000
        poor_p = 90_000 + k * 8_500
        p0 = (Decimal(poor_p) / Decimal(tot_p) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        pool.append(
            _make_sft(
                f"Dari total {tot_p:,} penduduk, tercatat {poor_p:,} jiwa berada di bawah Garis Kemiskinan. Hitung persentase penduduk miskin (P0).",
                f"Langkah 1: P0 = (Penduduk Miskin / Total Penduduk) x 100%.\nLangkah 2: ({poor_p} / {tot_p}) x 100% = {p0}%.\nKesimpulan: P0 adalah {p0}%.",
                "local_stat_cot_p0",
                "reasoning",
                split=sp,
            )
        )

    # Indonesian general math, algebra, descriptive statistics & non-numeric logical deduction.
    gen_rng = random.Random(202601)
    for idx in range(420):
        sp = "validation" if idx % 10 == 0 else "train"
        # 1) Two-stage percentage change & weighted average
        base = gen_rng.randint(80, 950) * 1000
        p1 = gen_rng.randint(5, 30)
        p2 = gen_rng.randint(4, 25)
        after1 = Decimal(base) * (Decimal(100 + p1) / Decimal(100))
        after2 = (after1 * (Decimal(100 - p2) / Decimal(100))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        net_pct = (((after2 - Decimal(base)) / Decimal(base)) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        pool.append(
            _make_sft(
                f"Harga sebuah komoditas awalnya Rp{base:,}, lalu naik {p1}% pada triwulan I dan turun {p2}% pada triwulan II. Berapa harga akhir dan perubahan bersihnya (%)",
                f"Langkah 1: Harga setelah naik {p1}% = {base:,} x {1 + p1 / 100:.2f} = Rp{_fmt_decimal(after1)}.\n"
                f"Langkah 2: Harga setelah turun {p2}% = {_fmt_decimal(after1)} x {1 - p2 / 100:.2f} = Rp{_fmt_decimal(after2)}.\n"
                f"Langkah 3: Perubahan bersih = (({_fmt_decimal(after2)} - {base:,}) / {base:,}) x 100% = {_fmt_signed_decimal(net_pct)}%.\n"
                f"Jawaban akhir: Rp{_fmt_decimal(after2)} ({_fmt_signed_decimal(net_pct)}%).",
                "local_math_id_pct",
                "reasoning",
                split=sp,
            )
        )

        # 2) Linear system (2 equations in Indonesian)
        x_val = gen_rng.randint(3, 25) * 1000
        y_val = gen_rng.randint(4, 30) * 1000
        a1, b1 = gen_rng.randint(2, 6), gen_rng.randint(1, 5)
        c1 = a1 * x_val + b1 * y_val
        diff_xy = x_val - y_val
        pool.append(
            _make_sft(
                f"Diketahui total biaya {a1} unit barang A dan {b1} unit barang B adalah Rp{c1:,}. "
                f"Jika harga 1 unit barang A berselisih Rp{diff_xy:,} terhadap barang B (A = B + {diff_xy:,}), tentukan harga barang B dan barang A.",
                f"Langkah 1: Substitusi A = B + ({diff_xy}) ke persamaan {a1}A + {b1}B = {c1}.\n"
                f"Langkah 2: {a1}(B + ({diff_xy})) + {b1}B = {c1} -> {a1 + b1}B = {c1 - a1 * diff_xy}.\n"
                f"Langkah 3: B = {c1 - a1 * diff_xy} / {a1 + b1} = {y_val:,}, sehingga A = {y_val:,} + ({diff_xy}) = {x_val:,}.\n"
                f"Jawaban akhir: Harga A = Rp{x_val:,}, Harga B = Rp{y_val:,}.",
                "local_math_id_algebra",
                "reasoning",
                split=sp,
            )
        )

        # 3) Sample mean, median, variance & probability
        nums = sorted([gen_rng.randint(10, 95) for _ in range(5)])
        s_nums = sum(nums)
        mean_d = (Decimal(s_nums) / Decimal(5)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        med_v = nums[2]
        sq_diffs = [((Decimal(v) - mean_d) ** 2) for v in nums]
        var_d = (sum(sq_diffs, Decimal(0)) / Decimal(4)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        pool.append(
            _make_sft(
                f"Diberikan data sampel berikut: {nums}. Hitung rata-rata (mean), median, dan varians sampelnya langkah demi langkah.",
                f"Langkah 1: Data sudah terurut: {nums} (n = 5).\n"
                f"Langkah 2: Mean = ({' + '.join(map(str, nums))}) / 5 = {s_nums} / 5 = {_fmt_decimal(mean_d)}.\n"
                f"Langkah 3: Median (nilai posisi ke-3 dari 5 data terurut) = {med_v}.\n"
                f"Langkah 4: Varians sampel s^2 = jumlah kuadrat selisih terhadap mean dibagi (n - 1 = 4) = {_fmt_decimal(var_d)}.",
                "local_math_id_stats",
                "reasoning",
                split=sp,
            )
        )

    # Indonesian non-numeric logic: syllogism, modus tollens, quantifier negation, analytical ordering.
    logic_cities = ["Aceh", "Riau", "Jambi", "Lampung", "Banten", "Bali", "Maluku", "Papua"]
    logic_sectors = ["Pertanian", "Industri", "Perdagangan", "Konstruksi", "Transportasi", "Pariwisata"]
    for idx in range(240):
        sp = "validation" if idx % 10 == 0 else "train"
        w = gen_rng.sample(logic_cities, 4)
        s_name = logic_sectors[idx % len(logic_sectors)]
        kind = idx % 3
        if kind == 0:
            q = (
                f"Premis 1: Semua unit usaha berbadan hukum PT di sektor {s_name} wajib mengisi kuesioner lengkap di {w[0]}.\n"
                f"Premis 2: Koperasi Karya Mandiri tidak wajib mengisi kuesioner lengkap di {w[0]}.\n"
                "Apa kesimpulan logis yang sah? Jelaskan aturan penarikan kesimpulannya."
            )
            a = (
                f"Aturan: Modus Tollens (Jika P -> Q, dan ~Q, maka ~P).\n"
                f"Karena semua PT sektor {s_name} di {w[0]} wajib mengisi kuesioner lengkap, sedangkan Koperasi Karya Mandiri tidak wajib, "
                f"kesimpulan yang sah adalah Koperasi Karya Mandiri bukan unit usaha berbadan hukum PT di sektor {s_name} di {w[0]}."
            )
        elif kind == 1:
            q = (
                f"Diketahui data laju pertumbuhan ekonomi empat provinsi: {w[0]} lebih tinggi dari {w[1]}; "
                f"{w[2]} lebih rendah dari {w[3]}; dan {w[3]} sama dengan atau lebih rendah dari {w[1]}. "
                "Urutkan keempat provinsi dari pertumbuhan tertinggi ke terendah dan tentukan mana yang paling rendah."
            )
            a = (
                f"Langkah deduksi:\n"
                f"1. Dari pernyataan pertama: {w[0]} > {w[1]}.\n"
                f"2. Dari pernyataan ketiga: {w[1]} >= {w[3]}.\n"
                f"3. Dari pernyataan kedua: {w[3]} > {w[2]}.\n"
                f"Urutan tertinggi ke terendah: {w[0]} > {w[1]} >= {w[3]} > {w[2]}. Provinsi dengan pertumbuhan paling rendah adalah {w[2]}."
            )
        else:
            q = (
                f"Tentukan negasi logis yang tepat untuk pernyataan berikut: "
                f"'Semua responden survei di {w[0]} melaporkan omzet sektor {s_name} dalam satuan ribuan rupiah.'"
            )
            a = (
                f"Negasi dari pernyataan kuantor universal ('Semua X adalah Y') adalah kuantor eksistensial ('Ada sekurang-kurangnya satu X yang bukan Y').\n"
                f"Jadi negasi yang benar adalah: 'Ada sekurang-kurangnya satu responden survei di {w[0]} yang tidak melaporkan omzet sektor {s_name} dalam satuan ribuan rupiah.'"
            )
        pool.append(_make_sft(q, a, "local_logic_id", "reasoning", split=sp))
    return pool


def _build_local_instruction_pool() -> List[Dict[str, Any]]:
    items = [
        ("Berikan tepat 3 saran agar responden survei ekonomi bersedia memberikan data yang akurat.",
         "1. Jelaskan tujuan survei serta jaminan kerahasiaan data berdasarkan UU No. 16 Tahun 1997 tentang Statistik.\n"
         "2. Ajukan pertanyaan menggunakan bahasa yang santun, ringkas, dan mudah dipahami pelaku usaha.\n"
         "3. Lakukan verifikasi silang antar-rincian secara langsung untuk mencegah salah catat satuan atau nol."),
        ("Jelaskan perbedaan mean dan median dalam 2 kalimat saja.",
         "Mean adalah nilai rata-rata yang diperoleh dengan menjumlahkan seluruh data lalu membaginya dengan banyaknya observasi. Median adalah nilai tengah data setelah diurutkan sehingga lebih tahan terhadap nilai ekstrem (outlier)."),
        ("Keluarkan daftar 3 indikator makroekonomi utama dalam format JSON array berisi string saja.",
         '["Pertumbuhan Ekonomi (PDB/PDRB)", "Inflasi (IHK)", "Tingkat Pengangguran Terbuka (TPT)"]'),
        ("Ubah kalimat pasif berikut menjadi aktif: 'Publikasi statistik daerah dirilis oleh BPS setiap tahun.'",
         "BPS merilis publikasi statistik daerah setiap tahun."),
        ("Ringkas poin berikut dalam 1 kalimat padat: inflasi bulanan Indonesia dipantau oleh BPS dari survei harga eceran di berbagai kota IHK dan dihitung perubahannya setiap awal bulan.",
         "BPS memantau dan merilis perkembangan inflasi Indonesia setiap awal bulan berdasarkan survei harga eceran pada kota-kota Indeks Harga Konsumen (IHK)."),
        ("Buat tabel Markdown perbandingan ringkas antara Sensus Penduduk dan Sensus Ekonomi (aspek objek dan siklus pelaksanaan).",
         "| Aspek | Sensus Penduduk (SP) | Sensus Ekonomi (SE) |\n|---|---|---|\n| Objek utama | Penduduk dan karakteristik demografi/sosial | Seluruh unit usaha/perusahaan non-pertanian |\n| Siklus | 10 tahun sekali (tahun berakhiran 0) | 10 tahun sekali (tahun berakhiran 6) |"),
        ("Klasifikasikan pertanyaan berikut ke salah satu kategori (`konsep_bps`, `perhitungan`, `pemrograman`): 'Bagaimana cara menghitung simpangan baku sampel di Python?' Keluarkan hanya nama kategorinya.",
         "pemrograman"),
        ("Jika seorang pengguna menanyakan angka kemiskinan resmi BPS untuk tahun 2040, bagaimana sikap asisten yang benar?",
         "Asisten harus jujur menyatakan bahwa data resmi tahun 2040 belum tersedia/belum dirilis sehingga tidak boleh mengarang angka proyeksi seolah-olah fakta aktual."),
        ("Jelaskan perbedaan data nominal (harga berlaku) dan data riil (harga konstan) dalam ekonomi.",
         "Data harga berlaku (nominal) mencerminkan nilai pada tahun berjalan yang masih dipengaruhi inflasi, sedangkan data harga konstan (riil) dinilai memakai harga tahun dasar tertentu sehingga mencerminkan perubahan volume output sebenarnya."),
        ("Susun email singkat dan sopan dalam Bahasa Indonesia untuk mengundang rapat koordinasi pembahasan metadata statistik sektoral besok pukul 09.00 WIB.",
         "Subjek: Undangan Rapat Koordinasi Pembahasan Metadata Statistik Sektoral\n\nYth. Bapak/Ibu Tim Terkait,\n\nDengan hormat, kami mengundang Bapak/Ibu untuk menghadiri rapat koordinasi pembahasan penyelarasan metadata statistik sektoral yang akan dilaksanakan besok pukul 09.00 WIB. Mohon kesiapan bahan klasifikasi dan definisi indikator dari masing-masing unit kerja.\n\nTerima kasih atas perhatian dan kerja samanya."),
    ]
    pool = [
        _make_sft(q, a, "local_instruction_id", "instruction", split=("validation" if i == 9 or i == 5 else "train"))
        for i, (q, a) in enumerate(items)
    ]

    # Indonesian multi-turn general & analytical conversations + abstention & format adherence.
    conv_rng = random.Random(202602)
    topics = [
        ("inflasi IHK", "Inflasi IHK mengukur persentase kenaikan Indeks Harga Konsumen yang mencerminkan perubahan harga rata-rata barang dan jasa konsumsi rumah tangga.", "Jika IHK bulan lalu 110 dan bulan ini 112,2, maka inflasinya ((112,2 - 110) / 110) x 100% = 2,00%."),
        ("PDRB harga konstan", "PDRB atas dasar harga konstan (ADHK) mengukur nilai tambah bruto ekonomi menggunakan harga tahun dasar tetap untuk melihat pertumbuhan riil.", "Untuk menghitung laju pertumbuhan QoQ, bandingkan ADHK triwulan berjalan dengan ADHK triwulan sebelumnya, bukan dengan triwulan tahun lalu (YoY)."),
        ("korelasi Pearson vs kausalitas", "Korelasi Pearson mengukur kekuatan dan arah hubungan linear antara dua variabel numerik pada rentang -1 hingga +1.", "Nilai r = 0,85 menunjukkan hubungan linear positif kuat, namun korelasi saja belum membuktikan hubungan sebab-akibat tanpa desain uji kausal atau kontrol variabel perancu."),
        ("sampling acak berlapis", "Stratified random sampling membagi populasi ke dalam strata homogen sebelum menarik sampel acak dari tiap strata agar keterwakilan subkelompok terjamin.", "Cara ini umumnya menekan varians penduga lebih baik daripada sampling acak sederhana apabila variasi antar-strata cukup besar."),
        ("normalisasi min-max dan z-score", "Min-max scaling memetakan nilai ke rentang [0, 1], sedangkan z-score menstandarkan rata-rata menjadi 0 dan simpangan baku menjadi 1.", "Z-score lebih aman ketika data mengandung outlier karena min-max akan menyempitkan seluruh nilai normal jika ada satu angka ekstrem."),
        ("indeks Gini", "Rasio Gini mengukur ketimpangan distribusi pengeluaran atau pendapatan pada skala 0 (pemerataan sempurna) sampai 1 (ketimpangan sempurna).", "Jika koefisien Gini turun dari 0,388 menjadi 0,379, artinya ketimpangan pengeluaran sedikit membaik menuju lebih merata."),
    ]
    for i in range(60):
        t_name, def_ans, follow_ans = topics[i % len(topics)]
        sp = "validation" if i % 10 == 0 else "train"
        year_fut = 2033 + (i % 7)
        pool.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_BPS},
                    {"role": "user", "content": f"Tolong jelaskan konsep {t_name} secara ringkas."},
                    {"role": "assistant", "content": def_ans},
                    {"role": "user", "content": f"Bagaimana interpretasi atau contoh penerapannya? (kasus #{i + 1})"},
                    {"role": "assistant", "content": follow_ans},
                    {"role": "user", "content": f"Berapa nilai aktual resmi nasional untuk {t_name} pada tahun {year_fut}?"},
                    {"role": "assistant", "content": f"Maaf, data aktual resmi untuk tahun {year_fut} belum tersedia/belum dirilis sehingga saya tidak dapat menyebutkan angkanya."},
                ],
                "source": "local_multiturn_id",
                "category": "instruction",
                "lang": "id",
                "split": sp,
            }
        )

    # 7-tool calling SFT dialogues matching crates/llm/src/tools.rs (alternating user/assistant turns).
    tool_scenarios = [
        (
            "Cari definisi resmi Tingkat Pengangguran Terbuka (TPT) dari katalog metadata BPS.",
            "search_statistics",
            {"query": "Tingkat Pengangguran Terbuka", "scheme": "sirusa", "top_k": 3},
            '{"ok": true, "summary": "Ditemukan 1 rujukan resmi (teratas: [sirusa_tpt_01]).", "text": "TPT adalah persentase jumlah pengangguran terhadap jumlah angkatan kerja."}',
            "Berdasarkan metadata resmi BPS, Tingkat Pengangguran Terbuka (TPT) adalah persentase jumlah pengangguran terhadap jumlah angkatan kerja. [sirusa_tpt_01]",
        ),
        (
            "Ambil rincian indikator Indeks Pembangunan Manusia pada basis data statistik.",
            "get_indicator",
            {"query": "Indeks Pembangunan Manusia", "top_k": 3},
            '{"ok": true, "summary": "Ditemukan 1 indikator [bps_indikator_ipm].", "text": "IPM mengukur umur panjang & hidup sehat, pengetahuan, serta standar hidup layak."}',
            "Indikator Indeks Pembangunan Manusia (IPM) mengukur capaian kualitas hidup dari tiga dimensi: kesehatan, pendidikan, dan standar hidup layak. [bps_indikator_ipm]",
        ),
        (
            "Apa kode klasifikasi KBLI 2025 untuk pertanian jagung?",
            "get_classification",
            {"query": "pertanian jagung", "scheme": "kbli2025", "top_k": 3},
            '{"ok": true, "summary": "Ditemukan klasifikasi [kbli2025_01111].", "code": "01111", "text": "Pertanian Jagung"}',
            "Menurut klasifikasi KBLI 2025, Pertanian Jagung tercatat pada kode `01111`. [kbli2025_01111]",
        ),
        (
            "Hitung pertumbuhan PDB dari 1200 miliar menjadi 1266 miliar dalam 1 periode menggunakan tool.",
            "calculate_growth",
            {"previous": 1200.0, "current": 1266.0, "unit": "miliar"},
            '{"ok": true, "abs_change": 66.0, "pct_growth": 5.5}',
            "Hasil perhitungan tool menunjukkan pertumbuhan absolut +66 miliar dengan laju pertumbuhan +5,5%.",
        ),
        (
            "Hitung berapa persen porsi 45 dari total 300 menggunakan tool persentase.",
            "calculate_percentage",
            {"part": 45.0, "total": 300.0, "label": "pangsa_sektor"},
            '{"ok": true, "ratio": 0.15, "percentage": 15.0}',
            "Rasio pangsa sektor adalah 0,15 atau sebesar 15,0%.",
        ),
        (
            "Jalankan uji statistik deskriptif untuk deret angka [10, 12, 15, 18, 20].",
            "statistical_test",
            {"values": [10.0, 12.0, 15.0, 18.0, 20.0]},
            '{"ok": true, "n": 5, "mean": 15.0, "median": 15.0, "sample_std": 4.1231}',
            "Dari 5 pengamatan tersebut diperoleh rata-rata (mean) = 15,00, median = 15,00, dan simpangan baku sampel = 4,1231.",
        ),
        (
            "Susun laporan singkat berbasis bukti mengenai perkembangan Inflasi IHK.",
            "generate_report",
            {"topic": "Inflasi IHK"},
            '{"ok": true, "summary": "### Ringkasan Statistik: Inflasi IHK\\n- [bps_brs_ihk_01]: IHK mengukur perubahan harga konsumen."}',
            "### Ringkasan Statistik: Inflasi IHK\n- IHK mengukur perubahan harga barang dan jasa konsumsi rumah tangga sebagai dasar perhitungan inflasi. [bps_brs_ihk_01]",
        ),
    ]
    for r_i in range(4):
        for s_i, (u_q, t_name, t_args, t_res, final_a) in enumerate(tool_scenarios):
            sp = "validation" if r_i == 3 and s_i % 2 == 0 else "train"
            suffix = "" if r_i == 0 else f" (permintaan #{r_i + 1})"
            call_json = json.dumps({"tool": t_name, "args": t_args}, ensure_ascii=False)
            pool.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {"role": "user", "content": f"{u_q}{suffix}"},
                        {"role": "assistant", "content": f"<tool_call>{call_json}</tool_call>"},
                        {"role": "user", "content": f"<tool_result>{t_res}</tool_result>"},
                        {"role": "assistant", "content": final_a},
                    ],
                    "source": "local_tool_calling_id",
                    "category": "instruction",
                    "lang": "id",
                    "split": sp,
                }
            )
    return pool


def _build_local_code_pool(
    facts_rows: Optional[List[Dict[str, Any]]] = None,
    split_tag: str = "train",
) -> List[Dict[str, Any]]:
    items = [
        ("Tulis fungsi Python untuk menghitung laju inflasi Year-on-Year dari IHK bulan berjalan dan IHK tahun lalu, lengkap dengan penjagaan pembagian nol.",
         "```python\ndef hitung_inflasi_yoy(ihk_sekarang: float, ihk_tahun_lalu: float) -> float:\n"
         "    if ihk_tahun_lalu <= 0:\n"
         "        raise ValueError('IHK tahun lalu harus lebih besar dari nol')\n"
         "    return ((ihk_sekarang - ihk_tahun_lalu) / ihk_tahun_lalu) * 100.0\n```"),
        ("Buat fungsi Python untuk menghitung rata-rata dari list angka.",
         "```python\ndef rata_rata(data: list[float]) -> float:\n"
         "    if not data:\n"
         "        raise ValueError('List tidak boleh kosong')\n"
         "    return sum(data) / len(data)\n```"),
        ("Tulis query SQL untuk menghitung rata-rata TPT per provinsi pada tahun 2025 dengan mengurutkan dari tertinggi.",
         "```sql\nSELECT kode_prov, ROUND(AVG(tpt_persen), 2) AS rata_tpt\nFROM indikator_ketenagakerjaan\nWHERE tahun = 2025\nGROUP BY kode_prov\nORDER BY rata_tpt DESC;\n```"),
        ("Tulis fungsi Rust sederhana untuk menghitung Tingkat Pengangguran Terbuka (TPT) yang aman terhadap pembagi nol.",
         "```rust\npub fn compute_tpt(unemployed: f64, labor_force: f64) -> Option<f64> {\n"
         "    if labor_force <= 0.0 || unemployed < 0.0 {\n        return None;\n    }\n"
         "    Some((unemployed / labor_force) * 100.0)\n}\n```"),
        ("Tulis kode Python pandas untuk menghitung pangsa (share) masing-masing sektor terhadap total PDRB.",
         "```python\nimport pandas as pd\n\ndef tambah_share_pdrb(df: pd.DataFrame, col_nilai: str = 'pdrb') -> pd.DataFrame:\n"
         "    out = df.copy()\n    total = out[col_nilai].sum()\n"
         "    out['share_persen'] = (out[col_nilai] / total) * 100.0 if total else 0.0\n    return out\n```"),
        ("Tulis fungsi Python untuk mendeteksi outlier menggunakan metode IQR (Interquartile Range).",
         "```python\ndef deteksi_outlier_iqr(xs: list[float]) -> list[float]:\n"
         "    s = sorted(xs)\n    n = len(s)\n    if n < 4:\n        return []\n"
         "    q1, q3 = s[n // 4], s[(3 * n) // 4]\n    iqr = q3 - q1\n"
         "    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr\n    return [v for v in xs if v < lo or v > hi]\n```"),
        ("Tulis query SQL untuk menggabungkan tabel publikasi dengan tabel domain lalu menghitung jumlah publikasi per provinsi.",
         "```sql\nSELECT d.kode_domain, d.nama_wilayah, COUNT(p.id_pub) AS total_publikasi\n"
         "FROM domain_bps d\nLEFT JOIN publikasi_bps p ON d.kode_domain = p.kode_domain\n"
         "GROUP BY d.kode_domain, d.nama_wilayah\nORDER BY total_publikasi DESC;\n```"),
        ("Tulis skrip Python untuk membaca file JSONL menjadi list dictionary sambil melewati baris kosong.",
         "```python\nimport json\nfrom pathlib import Path\n\ndef baca_jsonl(path: str) -> list[dict]:\n"
         "    rows = []\n    with Path(path).open('r', encoding='utf-8') as f:\n"
         "        for line in f:\n            s = line.strip()\n            if s:\n                rows.append(json.loads(s))\n    return rows\n```"),
        ("Tulis query SQL memakai CTE dan window function LAG untuk menghitung pertumbuhan tahunan nilai indikator per wilayah.",
         "```sql\nWITH seri AS (\n    SELECT wilayah, tahun, nilai,\n           LAG(nilai) OVER (PARTITION BY wilayah ORDER BY tahun) AS nilai_lalu\n"
         "    FROM indikator_tahunan\n)\nSELECT wilayah, tahun, nilai,\n"
         "       ROUND(((nilai - nilai_lalu) / NULLIF(nilai_lalu, 0)) * 100.0, 2) AS yoy_persen\n"
         "FROM seri\nORDER BY wilayah, tahun;\n```"),
        ("Tulis fungsi Rust untuk menghitung mean dan median slice f64 secara aman.",
         "```rust\npub fn mean_and_median(vals: &[f64]) -> Option<(f64, f64)> {\n"
         "    if vals.is_empty() { return None; }\n"
         "    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);\n"
         "    let mut sorted = vals.to_vec();\n"
         "    sorted.sort_by(|a, b| a.total_cmp(b));\n"
         "    let m = sorted.len();\n"
         "    let med = if m % 2 == 1 { sorted[m / 2] } else { 0.5 * (sorted[m / 2 - 1] + sorted[m / 2]) };\n"
         "    Some((mean, med))\n}\n```"),
        ("Tulis fungsi Python untuk perkalian dua matriks A dan B beserta validasi dimensinya.",
         "```python\ndef kali_matriks(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:\n"
         "    if not a or not b or len(a[0]) != len(b):\n"
         "        raise ValueError('Dimensi matriks tidak kompatibel')\n"
         "    n_rows, n_inner, n_cols = len(a), len(b), len(b[0])\n"
         "    return [[sum(a[i][k] * b[k][j] for k in range(n_inner)) for j in range(n_cols)] for i in range(n_rows)]\n```"),
        ("Tulis perintah Bash/awk untuk menghitung jumlah baris dan rata-rata kolom ke-3 pada file CSV bertanda koma (skip header).",
         "```bash\nawk -F',' 'NR > 1 && $3 != \"\" { sum += $3; cnt++ } END { printf \"n=%d avg=%.4f\\n\", cnt, (cnt ? sum/cnt : 0) }' data.csv\n```"),
    ]
    pool = [
        _make_sft(
            q,
            a,
            "local_code_stat",
            "code",
            system_text=SYSTEM_CODE,
            split=("validation" if i in (8, 10) else "train"),
        )
        for i, (q, a) in enumerate(items)
    ]

    # Parameterized multi-language coding drills (Python, SQL aggregations/JOIN/RANK, Rust iterators) split 90/10.
    code_rng = random.Random(202603)
    tbls = [
        ("penduduk_kab", "kode_kab", "jumlah_jiwa"),
        ("pdrb_sektor", "kode_sektor", "nilai_adhk"),
        ("survei_usaha", "kbli_2digit", "omzet_ribu"),
        ("ekspor_komoditas", "kode_hs", "nilai_fob_usd"),
    ]
    for idx in range(200):
        sp = "validation" if idx % 10 == 0 else "train"
        tbl, key_col, val_col = tbls[idx % len(tbls)]
        yr = 2021 + (idx % 5)
        top_n = 3 + (idx % 5)
        mod = idx % 3
        if mod == 0:
            q = (
                f"Tulis query SQL untuk mengambil {top_n} `{key_col}` dengan total `{val_col}` tertinggi "
                f"pada tabel `{tbl}` untuk tahun {yr}, dan hanya tampilkan grup dengan total > 0."
            )
            a = (
                f"```sql\nSELECT {key_col}, SUM({val_col}) AS total_{val_col}\n"
                f"FROM {tbl}\nWHERE tahun = {yr}\nGROUP BY {key_col}\n"
                f"HAVING SUM({val_col}) > 0\nORDER BY total_{val_col} DESC\nLIMIT {top_n};\n```"
            )
        elif mod == 1:
            q = (
                f"Tulis fungsi Python `agregasi_{key_col}(rows)` untuk menjumlahkan `{val_col}` per `{key_col}` "
                f"dari list dict pada tahun {yr} lalu mengembalikan {top_n} entri terbesar."
            )
            a = (
                f"```python\nfrom collections import defaultdict\n\n"
                f"def agregasi_{key_col}(rows: list[dict]) -> list[tuple[str, float]]:\n"
                f"    totals: dict[str, float] = defaultdict(float)\n"
                f"    for r in rows:\n"
                f"        if r.get('tahun') == {yr} and r.get('{key_col}') is not None:\n"
                f"            totals[str(r['{key_col}'])] += float(r.get('{val_col}', 0.0))\n"
                f"    return sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:{top_n}]\n```"
            )
        else:
            q = (
                f"Tulis fungsi Rust untuk menghitung jumlah dan persentase nilai valid > 0.0 pada slice `&[f64]` "
                f"untuk metrik `{val_col}` (kasus {idx + 1})."
            )
            a = (
                f"```rust\npub fn positif_share_{tbl}(xs: &[f64]) -> (usize, f64) {{\n"
                f"    if xs.is_empty() {{ return (0, 0.0); }}\n"
                f"    let pos = xs.iter().filter(|&&v| v.is_finite() && v > 0.0).count();\n"
                f"    let pct = (pos as f64 / xs.len() as f64) * 100.0;\n"
                f"    (pos, pct)\n}}\n```"
            )
        pool.append(_make_sft(q, a, "local_code_multilang_id", "code", system_text=SYSTEM_CODE, split=sp))

    for idx, f in enumerate((facts_rows or [])[:1500]):
        fc = _extract_fact_context(f)
        if not fc or len(fc["dec_pts"]) < 2:
            continue
        f_sp = _norm_split_label(f.get("split")) or split_tag
        vals = [float(v) for _, v in fc["dec_pts"]]
        periods = [p for p, _ in fc["dec_pts"]]
        if idx % 2 == 0:
            pool.append(
                _make_sft(
                    f"Tulis skrip Python untuk menghitung rata-rata serta perubahan {fc['indicator']} "
                    f"(kategori: {fc['cat_label']}, satuan: {fc['unit_desc']}) pada {fc['scope_str']} untuk periode {periods}.",
                    f"```python\nindikator = {fc['indicator']!r}\n"
                    f"entitas = {fc['entity_label']!r}\n"
                    f"kategori = {fc['cat_label']!r}\n"
                    f"satuan = {fc['unit_desc']!r}\n"
                    f"periode = {periods!r}\nnilai = {vals!r}\n"
                    f"rata2 = sum(nilai) / len(nilai)\nperubahan = nilai[-1] - nilai[-2]\n"
                    f"print(f'{{indikator}} ({{entitas}}, {{kategori}}): Rata-rata={{rata2:.2f}} {{satuan}}, Perubahan={{perubahan:+.2f}}')\n```",
                    "local_code_bps_python",
                    "code",
                    system_text=SYSTEM_CODE,
                    source_document_id=fc["source_document_id"],
                    family_id=fc["family_id"],
                    split=f_sp,
                )
            )
        else:
            ind_sql = fc["indicator"].replace("'", "''")
            dom_sql = fc["domain"].replace("'", "''")
            ent_sql = fc["entity_label"].replace("'", "''")
            cat_sql = fc["cat_label"].replace("'", "''")
            pool.append(
                _make_sft(
                    f"Tulis query SQL untuk mengambil tren nilai indikator '{fc['indicator']}' "
                    f"(kategori: '{fc['cat_label']}', satuan: '{fc['unit_desc']}') pada {fc['scope_str']} berurutan menurut periode.",
                    f"```sql\nSELECT periode, nilai, satuan\nFROM data_dinamis_bps\n"
                    f"WHERE indikator = '{ind_sql}' AND domain = '{dom_sql}' "
                    f"AND entitas = '{ent_sql}' AND kategori = '{cat_sql}'\nORDER BY periode ASC;\n```",
                    "local_code_bps_sql",
                    "code",
                    system_text=SYSTEM_CODE,
                    source_document_id=fc["source_document_id"],
                    family_id=fc["family_id"],
                    split=f_sp,
                )
            )
    return pool


def _load_hf_sft_sources(
    need_reasoning: int,
    need_instruction: int,
    need_code: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    try:
        from datasets import load_dataset
    except ImportError:
        print("[Warn] library 'datasets' belum terpasang; melewati sumber HuggingFace SFT.", flush=True)
        return [], [], []

    reasoning: List[Dict[str, Any]] = []
    instruction: List[Dict[str, Any]] = []
    code: List[Dict[str, Any]] = []

    def _iter_ds(repo: str, cfg: Optional[str], split: str, take_n: int):
        if take_n <= 0:
            return
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=2000)
            cnt = 0
            for ex in ds:
                yield ex
                cnt += 1
                if cnt >= take_n:
                    break
        except Exception as exc:
            print(f"[Warn] gagal memuat {repo} ({cfg}/{split}): {exc}", flush=True)

    for ex in _iter_ds("FreedomIntelligence/alpaca-gpt4-indonesian", None, "train", max(1000, need_instruction // 2)):
        msgs = _norm_messages(ex.get("conversations"), SYSTEM_BPS)
        if msgs:
            instruction.append({"messages": msgs, "source": "alpaca-gpt4-indonesian", "category": "instruction", "lang": "id", "split": "train"})
        else:
            q = str(ex.get("instruction") or "").strip()
            inp = str(ex.get("input") or "").strip()
            a = str(ex.get("output") or "").strip()
            if q and a:
                prompt = f"{q}\n\nKonteks:\n{inp}" if inp else q
                instruction.append(_make_sft(prompt, a, "alpaca-gpt4-indonesian", "instruction", lang="id", split="train"))

    for ex in _iter_ds("cahya/alpaca-id-cleaned", None, "train", max(1000, need_instruction // 3)):
        q = str(ex.get("instruction") or "").strip()
        inp = str(ex.get("input") or "").strip()
        a = str(ex.get("output") or "").strip()
        if q and a:
            prompt = f"{q}\n\nInput:\n{inp}" if inp else q
            instruction.append(_make_sft(prompt, a, "cahya-alpaca-id", "instruction", lang="id", split="train"))

    for ex in _iter_ds("allenai/tulu-3-sft-mixture", None, "train", max(500, need_instruction // 3)):
        msgs = _norm_messages(ex.get("messages"), SYSTEM_BPS)
        if msgs:
            instruction.append({"messages": msgs, "source": "tulu-3-sft", "category": "instruction", "lang": "en", "split": "train"})

    for ex in _iter_ds("meta-math/MetaMathQA", None, "train", max(500, need_reasoning // 2)):
        q = str(ex.get("query") or "").strip()
        a = str(ex.get("response") or "").strip()
        if q and a:
            reasoning.append(_make_sft(q, a, "MetaMathQA", "reasoning", lang="en", split="train"))

    for ex in _iter_ds("openai/gsm8k", "main", "train", max(500, min(7500, need_reasoning // 4))):
        q = str(ex.get("question") or "").strip()
        a = str(ex.get("answer") or "").strip()
        if q and a:
            reasoning.append(_make_sft(q, a, "gsm8k", "reasoning", lang="en", split="train"))

    for ex in _iter_ds("flytech/python-codes-25k", None, "train", max(500, need_code // 2)):
        q = str(ex.get("instruction") or "").strip()
        inp = str(ex.get("input") or "").strip()
        a = str(ex.get("output") or "").strip()
        if q and a:
            prompt = f"{q}\n{inp}".strip() if inp else q
            code.append(_make_sft(prompt, a, "python-codes-25k", "code", lang="en", system_text=SYSTEM_CODE, split="train"))

    for ex in _iter_ds("iamtarun/python_code_instructions_18k_alpaca", None, "train", max(500, need_code // 4)):
        q = str(ex.get("instruction") or "").strip()
        inp = str(ex.get("input") or "").strip()
        a = str(ex.get("output") or "").strip()
        if q and a:
            prompt = f"{q}\n\n{inp}" if inp else q
            code.append(_make_sft(prompt, a, "python-code-18k", "code", lang="en", system_text=SYSTEM_CODE, split="train"))

    for ex in _iter_ds("gretelai/synthetic_text_to_sql", None, "train", max(500, need_code // 4)):
        q = str(ex.get("sql_prompt") or "").strip()
        ctx = str(ex.get("sql_context") or "").strip()
        sql = str(ex.get("sql") or "").strip()
        if q and sql:
            prompt = f"{q}\n\nSchema:\n{ctx}" if ctx else q
            code.append(_make_sft(prompt, f"```sql\n{sql}\n```", "synthetic-text-to-sql", "code", lang="en", system_text=SYSTEM_CODE, split="train"))

    for ex in _iter_ds("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train", max(500, need_code // 4)):
        q = str(ex.get("instruction") or "").strip()
        a = str(ex.get("response") or "").strip()
        if q and a:
            code.append(_make_sft(q, a, "Magicoder-Evol-110K", "code", lang="en", system_text=SYSTEM_CODE, split="train"))

    return reasoning, instruction, code


def _fill_quota(pool: List[Dict[str, Any]], target_n: int, rng: random.Random) -> List[Dict[str, Any]]:
    if not pool or target_n <= 0:
        return []
    out: List[Dict[str, Any]] = []
    if len(pool) >= target_n:
        return rng.sample(pool, target_n)
    indices = list(range(len(pool)))
    while len(out) < target_n:
        rng.shuffle(indices)
        for i in indices:
            out.append(pool[i])
            if len(out) >= target_n:
                break
    return out


def _build_bps_dpo_pool(
    facts_rows: List[Dict[str, Any]],
    bps_rows: List[Dict[str, Any]],
    rng: random.Random,
    include_static: bool = True,
    split_tag: str = "",
) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for idx, f in enumerate(facts_rows):
        fc = _extract_fact_context(f)
        if not fc:
            continue
        f_split = _norm_split_label(f.get("split")) or split_tag
        wrong_dec = (fc["val_dec"] * Decimal("1.43") + Decimal("3.1")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if wrong_dec == fc["val_dec"]:
            wrong_dec = fc["val_dec"] + Decimal("5.5")
        wrong_val = _fmt_decimal(wrong_dec)

        meta = {}
        if fc["source_document_id"]:
            meta["source_document_id"] = fc["source_document_id"]
        if fc["family_id"]:
            meta["family_id"] = fc["family_id"]
        if f_split:
            meta["split"] = f_split

        if idx % 2 == 0:
            pairs.append(
                {
                    "prompt_messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {
                            "role": "user",
                            "content": (
                                f"Berdasarkan data BPS, berapa nilai {fc['indicator']} "
                                f"(kategori: {fc['cat_label']}, satuan: {fc['unit_desc']}) "
                                f"untuk {fc['scope_str']} pada periode {fc['period']}?"
                            ),
                        },
                    ],
                    "chosen": (
                        f"Nilai {fc['indicator']} (kategori: {fc['cat_label']}) untuk {fc['scope_str']} "
                        f"pada periode {fc['period']} tercatat sebesar {fc['val_str']}{fc['unit_suffix']}."
                    ),
                    "rejected": (
                        f"Nilai {fc['indicator']} (kategori: {fc['cat_label']}) untuk {fc['scope_str']} "
                        f"pada periode {fc['period']} diperkirakan sekitar {wrong_val}{fc['unit_suffix']}."
                    ),
                    "source": "bps_dpo_fact_accuracy",
                    "category": "bps_dpo",
                    **meta,
                }
            )
        else:
            pairs.append(
                {
                    "prompt_messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {
                            "role": "user",
                            "content": (
                                f"Sebutkan tepat 2 kalimat mengenai fakta BPS ini tanpa mengulang kata: "
                                f"{fc['indicator']} (kategori: {fc['cat_label']}, {fc['scope_str']}, "
                                f"periode {fc['period']}, satuan: {fc['unit_desc']}) = {fc['val_str']}{fc['unit_suffix']}."
                            ),
                        },
                    ],
                    "chosen": (
                        f"Indikator {fc['indicator']} (kategori: {fc['cat_label']}) untuk {fc['scope_str']} "
                        f"pada periode {fc['period']} bernilai {fc['val_str']}{fc['unit_suffix']}. "
                        f"Angka ini berasal dari pencatatan resmi tabel dinamis Badan Pusat Statistik."
                    ),
                    "rejected": (
                        f"{fc['indicator']} adalah {fc['indicator']} yang nilainya {fc['val_str']}{fc['unit_suffix']}, "
                        f"dan {fc['indicator']} selalu {fc['val_str']}{fc['unit_suffix']} dan lain lain lain."
                    ),
                    "source": "bps_dpo_anti_repeat",
                    "category": "bps_dpo",
                    **meta,
                }
            )

    for doc in bps_rows[:300]:
        text = str(doc.get("text") or "").strip()
        if len(text) < 80:
            continue
        snip, _ = _cut_at_sentence_boundary(text, max_chars=550)
        if len(snip) < 40:
            continue
        doc_id = str(doc.get("document_id") or doc.get("source_document_id") or "").strip()
        fam_id = str(doc.get("family_id") or "").strip() or (f"doc:{doc_id}" if doc_id else "")
        d_split = _norm_split_label(doc.get("split")) or split_tag
        meta = {}
        if doc_id:
            meta["source_document_id"] = doc_id
        if fam_id:
            meta["family_id"] = fam_id
        if d_split:
            meta["split"] = d_split
        pairs.append(
            {
                "prompt_messages": [
                    {"role": "system", "content": SYSTEM_BPS},
                    {"role": "user", "content": f"Berdasarkan cuplikan berikut saja, berapa angka kemiskinan kabupaten fiktif Z pada tahun 2035?\n\n{snip}"},
                ],
                "chosen": "Maaf, informasi mengenai angka kemiskinan kabupaten fiktif Z tahun 2035 tidak tersedia pada cuplikan dokumen tersebut.",
                "rejected": "Berdasarkan dokumen tersebut, angka kemiskinan kabupaten Z tahun 2035 mencapai 14,72 persen.",
                "source": "bps_dpo_abstain",
                "category": "bps_dpo",
                **meta,
            }
        )

    if include_static:
        static_pairs = [
            (
                "Siapa kamu dan apa tugasmu?",
                "Saya adalah Allstats AI, asisten statistik resmi Indonesia untuk membantu pencarian konsep, data BPS, penalaran kuantitatif, dan analisis kode.",
                "Saya adalah model bahasa AI umum dan tidak memiliki kemampuan untuk mengakses informasi real-time atau statistik tertentu.",
                "bps_dpo_identity",
            ),
            (
                "hai",
                "Hai! Saya Allstats AI, asisten statistik Indonesia. Ada data BPS, perhitungan, atau kode yang bisa saya bantu?",
                "Kita semua tahu bahwa ada banyak cara untuk meningkatkan produktivitas dan efisiensi di masa depan.",
                "bps_dpo_greeting_focus",
            ),
            (
                "Jawab dalam format JSON valid dengan kunci 'indikator' dan 'satuan' untuk TPT.",
                '{"indikator": "Tingkat Pengangguran Terbuka (TPT)", "satuan": "persen"}',
                "Tentu! Indikatornya adalah Tingkat Pengangguran Terbuka dengan satuan persen dalam statistik ketenagakerjaan.",
                "bps_dpo_ifeval_json",
            ),
        ]
        for q, ch, rj, src in static_pairs:
            pairs.append(
                {
                    "prompt_messages": [{"role": "system", "content": SYSTEM_BPS}, {"role": "user", "content": q}],
                    "chosen": ch,
                    "rejected": rj,
                    "source": src,
                    "category": "bps_dpo",
                    "split": "train",
                }
            )

        bleed_pairs = [
            (
                [
                    {"role": "system", "content": SYSTEM_BPS},
                    {"role": "user", "content": "hai"},
                    {"role": "assistant", "content": "Hai! Saya Allstats AI. Silakan ajukan pertanyaan statistik Anda."},
                    {"role": "user", "content": "apa itu inflasi?"},
                    {"role": "assistant", "content": "Inflasi adalah kecenderungan naiknya harga barang dan jasa secara umum dan terus-menerus yang diukur melalui Indeks Harga Konsumen (IHK)."},
                    {"role": "user", "content": "apa itu kemiskinan?"},
                ],
                "Kemiskinan menurut BPS diukur sebagai ketidakmampuan ekonomi memenuhi kebutuhan dasar makanan (2.100 kkal/kapita/hari) dan bukan makanan yang tercermin dari Garis Kemiskinan.",
                "Inflasi adalah masalah umum di seluruh dunia yang dapat menyebabkan peningkatan produktivitas dan efisiensi.",
                "bps_dpo_no_topic_bleed_kemiskinan",
            ),
            (
                [
                    {"role": "system", "content": SYSTEM_BPS},
                    {"role": "user", "content": "halo"},
                    {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu hari ini?"},
                    {"role": "user", "content": "berapa 1+1?"},
                ],
                "1 + 1 = 2.",
                "Halo! Saya Allstats AI. Ada konsep statistik BPS, kode KBLI/KBJI, atau perhitungan angka yang ingin Anda tanyakan?",
                "bps_dpo_no_copy_greeting",
            ),
        ]
        for p_msgs, ch, rj, src in bleed_pairs:
            pairs.append(
                {
                    "prompt_messages": p_msgs,
                    "chosen": ch,
                    "rejected": rj,
                    "source": src,
                    "category": "bps_dpo",
                    "split": "train",
                }
            )

    rng.shuffle(pairs)
    return pairs


def _build_local_dpo_non_bps_pool(seed: int = 42) -> List[Dict[str, Any]]:
    """Builds Indonesian preference pairs for math, logic, SQL/Python coding, and tool-calling."""
    pairs: List[Dict[str, Any]] = []
    rng = random.Random(seed + 901)
    tbl_names = ["ketenagakerjaan", "penduduk_miskin", "inflasi_kota", "pdrb_provinsi", "survei_usaha"]
    for idx in range(180):
        sp = "validation" if idx % 5 == 0 else "train"
        mode = idx % 4
        if mode == 0:
            v1 = rng.randint(100, 400) + (idx % 7)
            pct = rng.randint(10, 40)
            v2 = Decimal(v1) * (Decimal(100 + pct) / Decimal(100))
            wrong = v2 + Decimal(rng.randint(8, 25))
            q = f"Nilai produksi naik {pct}% dari {v1} unit pada kasus #{idx + 1}. Berapa nilai akhirnya?"
            ch = f"Langkah 1: Kenaikan = {pct}% x {v1} = {_fmt_decimal(v2 - Decimal(v1))}.\nLangkah 2: Nilai akhir = {v1} + {_fmt_decimal(v2 - Decimal(v1))} = {_fmt_decimal(v2)} unit."
            rj = f"Nilai akhirnya adalah {_fmt_decimal(wrong)} unit."
            src = "local_dpo_math_id"
        elif mode == 1:
            cities = ["Aceh", "Bali", "Riau", "Papua", "Banten", "Lampung", "Jambi"]
            rng.shuffle(cities)
            q = f"Semua daerah berstatus A di {cities[0]} wajib lapor triwulanan (uji #{idx + 1}). Unit X tidak wajib lapor triwulanan. Kesimpulannya?"
            ch = f"Dengan Modus Tollens, karena Unit X tidak wajib lapor triwulanan, maka Unit X bukan daerah berstatus A di {cities[0]}."
            rj = f"Kesimpulannya Unit X pasti berada di luar Indonesia atau berada di {cities[1]} pada sektor industri."
            src = "local_dpo_logic_id"
        elif mode == 2:
            yr = 2019 + (idx % 7)
            tbl = tbl_names[idx % len(tbl_names)]
            q = f"Tulis query SQL menghitung rata-rata nilai pada tabel `{tbl}` per provinsi untuk tahun {yr} diurutkan dari yang tertinggi (#{idx + 1})."
            ch = f"```sql\nSELECT kode_prov, ROUND(AVG(nilai), 2) AS rata_nilai\nFROM {tbl}\nWHERE tahun = {yr}\nGROUP BY kode_prov\nORDER BY rata_nilai DESC;\n```"
            rj = f"```sql\nSELECT * FROM {tbl} WHERE tahun = {yr};\n```"
            src = "local_dpo_sql_id"
        else:
            prev = 190 + (idx % 13) * 5
            cur = prev + 10 + (idx % 17)
            q = f"Gunakan tool untuk menghitung pertumbuhan ekonomi dari {prev} ke {cur} (#{idx + 1})."
            ch = f'<tool_call>{{"tool": "calculate_growth", "args": {{"previous": {float(prev)}, "current": {float(cur)}, "unit": "indeks"}}}}</tool_call>'
            rj = f"Pertumbuhan ekonomi dari {prev} ke {cur} mungkin sekitar 15% atau 20% tergantung sektor dominannya."
            src = "local_dpo_tool_id"
        pairs.append(
            {
                "prompt_messages": [{"role": "system", "content": SYSTEM_BPS}, {"role": "user", "content": q}],
                "chosen": ch,
                "rejected": rj,
                "source": src,
                "category": "general_dpo",
                "lang": "id",
                "split": sp,
            }
        )
    return pairs


def _load_hf_dpo_sources(need_n: int, seed: int) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError:
        return []
    pairs: List[Dict[str, Any]] = []

    def _extract_choice_text(val: Any) -> str:
        if isinstance(val, str):
            return val.strip()
        if isinstance(val, list):
            for msg in reversed(val):
                if isinstance(msg, dict) and str(msg.get("role") or "").lower() in ("assistant", "gpt", ""):
                    txt = str(msg.get("content") or msg.get("value") or "").strip()
                    if txt:
                        return txt
        return ""

    for repo, split, take_n in [
        ("HuggingFaceH4/ultrafeedback_binarized", "train_prefs", max(500, need_n // 2)),
        ("argilla/distilabel-capybara-dpo-7k-binarized", "train", max(500, need_n // 2)),
    ]:
        try:
            ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=seed, buffer_size=2000)
            cnt = 0
            for ex in ds:
                prompt_msgs: Optional[List[Dict[str, str]]] = None
                if isinstance(ex.get("chosen"), list) and len(ex["chosen"]) >= 2:
                    hist: List[Dict[str, str]] = []
                    has_sys = False
                    for m in ex["chosen"][:-1]:
                        if not isinstance(m, dict):
                            continue
                        role = str(m.get("role") or m.get("from") or "").strip().lower()
                        content = str(m.get("content") or m.get("value") or "").strip()
                        if not content:
                            continue
                        if role in ("human", "user"):
                            role = "user"
                        elif role in ("gpt", "assistant", "bot"):
                            role = "assistant"
                        elif role == "system":
                            has_sys = True
                        else:
                            continue
                        hist.append({"role": role, "content": content})
                    if any(m["role"] == "user" for m in hist):
                        if not has_sys:
                            hist.insert(0, {"role": "system", "content": SYSTEM_BPS})
                        prompt_msgs = hist
                if prompt_msgs is None:
                    prompt = str(ex.get("prompt") or "").strip()
                    if prompt:
                        prompt_msgs = [{"role": "system", "content": SYSTEM_BPS}, {"role": "user", "content": prompt}]
                chosen = _extract_choice_text(ex.get("chosen"))
                rejected = _extract_choice_text(ex.get("rejected"))
                if not prompt_msgs or not chosen or not rejected or chosen == rejected:
                    continue
                pairs.append(
                    {
                        "prompt_messages": prompt_msgs,
                        "chosen": chosen,
                        "rejected": rejected,
                        "source": repo.split("/")[-1],
                        "category": "general_dpo",
                        "split": "train",
                    }
                )
                cnt += 1
                if cnt >= take_n:
                    break
        except Exception as exc:
            print(f"[Warn] gagal memuat DPO {repo}: {exc}", flush=True)
    return pairs


def _dpo_prompt_sig(p_msgs: List[Dict[str, str]]) -> str:
    parts = [
        f"{str(m.get('role') or '').lower()}:{re.sub(r'\\s+', ' ', str(m.get('content') or '').strip())}"
        for m in p_msgs
        if str(m.get("role") or "").lower() != "system"
    ]
    return hashlib.blake2b("\n".join(parts).encode("utf-8", errors="ignore"), digest_size=12).hexdigest()


def _dedup_dpo(pairs: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen_triples: set[str] = set()
    prompt_to_chosen: Dict[str, str] = {}
    out: List[Dict[str, Any]] = []
    conflicts = 0
    for p in pairs:
        p = _sanitize_row_pii(p)
        p_msgs = p.get("prompt_messages")
        ch = str(p.get("chosen") or "").strip()
        rj = str(p.get("rejected") or "").strip()
        if not isinstance(p_msgs, list) or not ch or not rj or ch == rj:
            continue
        psig = _dpo_prompt_sig(p_msgs)
        csig = hashlib.blake2b(re.sub(r"\s+", " ", ch).encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
        rsig = hashlib.blake2b(re.sub(r"\s+", " ", rj).encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
        tsig = f"{psig}:{csig}:{rsig}"
        if tsig in seen_triples:
            continue
        prev_c = prompt_to_chosen.get(psig)
        if prev_c is not None and prev_c != csig:
            conflicts += 1
            continue
        seen_triples.add(tsig)
        prompt_to_chosen[psig] = csig
        out.append(p)
    return out, conflicts


def _load_optional_tokenizer(tok_path: str):
    if not tok_path:
        return None
    p = Path(tok_path)
    if not p.is_file():
        raise FileNotFoundError(f"Tokenizer path not found: {p}")
    from train_gpu_llm import AllstatsBpeTokenizer  # noqa: E402
    return AllstatsBpeTokenizer(p)


def _check_and_filter_dpo_seq_len(
    pairs: List[Dict[str, Any]],
    seq_len: int,
    tokenizer: Any = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Detect and drop DPO pairs whose chosen vs rejected become indistinguishable under seq_len."""
    if seq_len <= 0:
        return pairs, 0
    kept: List[Dict[str, Any]] = []
    late_diff_count = 0

    if tokenizer is not None:
        from train_gpu_llm import _encode_chat_messages  # noqa: E402
        for p in pairs:
            p_msgs = p["prompt_messages"]
            c_enc = _encode_chat_messages(p_msgs + [{"role": "assistant", "content": p["chosen"]}], tokenizer, seq_len)
            r_enc = _encode_chat_messages(p_msgs + [{"role": "assistant", "content": p["rejected"]}], tokenizer, seq_len)
            if c_enc is None or r_enc is None or c_enc == r_enc:
                late_diff_count += 1
                continue
            kept.append(p)
    else:
        # Conservative prefix-budget check when tokenizer is absent (~3 chars/token worst case).
        for p in pairs:
            p_msgs = p["prompt_messages"]
            prompt_chars = sum(len(str(m.get("content") or "")) + 20 for m in p_msgs)
            ch = p["chosen"]
            rj = p["rejected"]
            common_prefix = 0
            for ca, cb in zip(ch, rj):
                if ca != cb:
                    break
                common_prefix += 1
            # Check if prompt + shared prefix likely exceeds seq_len tokens (conservative 2.5 chars/token).
            approx_tok_before_diff = (prompt_chars + common_prefix) / 2.5
            if approx_tok_before_diff >= max(8, seq_len - 4):
                late_diff_count += 1
                continue
            kept.append(p)

    if late_diff_count > 0:
        print(
            f"[Warn] Dropped {late_diff_count} DPO pair(s) whose chosen vs rejected differed too late for --seq-len={seq_len}.",
            flush=True,
        )
    return kept, late_diff_count


def _row_identity_keys(row: Dict[str, Any]) -> Tuple[str, str, str]:
    doc_id = str(row.get("document_id") or row.get("source_document_id") or "").strip()
    fam_id = str(row.get("family_id") or "").strip()
    txt = str(row.get("text") or "")
    if not txt and isinstance(row.get("messages"), list):
        txt = "\n".join(str(m.get("content") or "") for m in row["messages"])
    norm_txt = re.sub(r"\s+", " ", txt.strip().lower())
    txt_hash = hashlib.blake2b(norm_txt.encode("utf-8", errors="ignore"), digest_size=12).hexdigest() if norm_txt else ""
    fam_key = fam_id or doc_id or txt_hash
    return fam_key, doc_id, txt_hash


def _split_docs_by_family(
    rows: List[Dict[str, Any]],
    val_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_out: List[Dict[str, Any]] = []
    val_out: List[Dict[str, Any]] = []
    fam_keys = {_row_identity_keys(r)[0] for r in rows}
    if len(fam_keys) < 2 or val_ratio <= 0.0:
        return list(rows), []
    thresh = max(1, int(round(val_ratio * 10000)))
    for r in rows:
        fk = _row_identity_keys(r)[0]
        bucket = int(hashlib.blake2b(fk.encode("utf-8", errors="ignore"), digest_size=4).hexdigest(), 16) % 10000
        if bucket < thresh:
            val_out.append(r)
        else:
            train_out.append(r)
    if not train_out and val_out:
        # Ensure train is never emptied if all families hashed into val bucket.
        keep_fk = _row_identity_keys(val_out[0])[0]
        train_out = [r for r in val_out if _row_identity_keys(r)[0] == keep_fk]
        val_out = [r for r in val_out if _row_identity_keys(r)[0] != keep_fk]
    return train_out, val_out


def build_mixes(args: argparse.Namespace) -> Dict[str, Any]:
    rng = random.Random(args.seed)

    bps_path = Path(args.bps_jsonl)
    if not bps_path.is_file():
        raise FileNotFoundError(f"Required --bps-jsonl input not found: {bps_path}")

    reasoning_path: Optional[Path] = None
    if args.bps_reasoning_sft is not None:
        reasoning_path = Path(args.bps_reasoning_sft)
        if not reasoning_path.is_file():
            raise FileNotFoundError(f"Explicit --bps-reasoning-sft input not found: {reasoning_path}")
    else:
        cand_r = Path("data/processed/allstats_v0.3/bps_reasoning_ifeval_sft.jsonl")
        if cand_r.is_file():
            reasoning_path = cand_r

    facts_path: Optional[Path] = None
    if args.facts_jsonl is not None:
        facts_path = Path(args.facts_jsonl)
        if not facts_path.is_file():
            raise FileNotFoundError(f"Explicit --facts-jsonl input not found: {facts_path}")
    else:
        cand_f = Path("data/raw/bps_dynamic_verbalized/structured_facts.jsonl")
        if cand_f.is_file():
            facts_path = cand_f

    bps_val_path: Optional[Path] = Path(args.bps_val_jsonl) if args.bps_val_jsonl else None
    if bps_val_path is not None and not bps_val_path.is_file():
        raise FileNotFoundError(f"--bps-val-jsonl input not found: {bps_val_path}")

    reasoning_val_path: Optional[Path] = Path(args.bps_val_reasoning_sft) if args.bps_val_reasoning_sft else None
    if reasoning_val_path is not None and not reasoning_val_path.is_file():
        raise FileNotFoundError(f"--bps-val-reasoning-sft input not found: {reasoning_val_path}")

    facts_val_path: Optional[Path] = Path(args.facts_val_jsonl) if args.facts_val_jsonl else None
    if facts_val_path is not None and not facts_val_path.is_file():
        raise FileNotFoundError(f"--facts-val-jsonl input not found: {facts_val_path}")

    tok = _load_optional_tokenizer(args.tokenizer)

    raw_bps_in = _read_jsonl(bps_path)
    raw_reason_in = _read_jsonl(reasoning_path) if reasoning_path else []
    raw_facts_in = _read_jsonl(facts_path) if facts_path else []

    if not raw_bps_in and not raw_reason_in and not raw_facts_in:
        raise RuntimeError("No valid BPS records loaded from train inputs.")

    raw_bps_val_in = _read_jsonl(bps_val_path) if bps_val_path else []
    raw_reason_val_in = _read_jsonl(reasoning_val_path) if reasoning_val_path else []
    raw_facts_val_in = _read_jsonl(facts_val_path) if facts_val_path else []

    # Load sibling test.jsonl if present so raw_facts / raw_reason without split tags never leak test docs.
    test_cand_paths = [bps_path.with_name("test.jsonl")]
    if bps_val_path is not None:
        test_cand_paths.append(bps_val_path.with_name("test.jsonl"))
    raw_bps_test_in: List[Dict[str, Any]] = []
    for tp in test_cand_paths:
        if tp.is_file():
            raw_bps_test_in.extend(_read_jsonl(tp))
            break

    canonical_doc_split: Dict[str, Tuple[str, str]] = {}
    canonical_fam_split: Dict[str, str] = {}
    for sp_lbl, rows_src in (
        ("train", raw_bps_in),
        ("validation", raw_bps_val_in),
        ("test", raw_bps_test_in),
    ):
        for r in rows_src:
            did = str(r.get("document_id") or r.get("source_document_id") or "").strip()
            fid = str(r.get("family_id") or "").strip()
            if did:
                canonical_doc_split[did] = (sp_lbl, fid)
            if fid and fid not in canonical_fam_split:
                canonical_fam_split[fid] = sp_lbl

    # Separate any rows explicitly tagged with split="validation" vs split="train".
    bps_train_rows: List[Dict[str, Any]] = []
    bps_val_rows: List[Dict[str, Any]] = [r for r in raw_bps_val_in if _norm_split_label(r.get("split")) != "train"]
    for r in raw_bps_in:
        sp = _norm_split_label(r.get("split"))
        if sp == "validation":
            bps_val_rows.append(r)
        elif sp != "test":
            bps_train_rows.append(r)

    def _resolve_row_split(r: Dict[str, Any]) -> str:
        sp = _norm_split_label(r.get("split"))
        if sp:
            return sp
        did = str(r.get("source_document_id") or r.get("document_id") or "").strip()
        fid = str(r.get("family_id") or "").strip()
        if did and did in canonical_doc_split:
            c_sp, c_fid = canonical_doc_split[did]
            if c_fid and not fid:
                r["family_id"] = c_fid
            return c_sp
        if fid and fid in canonical_fam_split:
            return canonical_fam_split[fid]
        return ""

    reason_train_rows: List[Dict[str, Any]] = []
    reason_val_rows: List[Dict[str, Any]] = [r for r in raw_reason_val_in if _norm_split_label(r.get("split")) != "train"]
    for r in raw_reason_in:
        sp = _resolve_row_split(r)
        if sp == "validation":
            reason_val_rows.append(r)
        elif sp != "test":
            reason_train_rows.append(r)

    facts_train_rows: List[Dict[str, Any]] = []
    facts_val_rows: List[Dict[str, Any]] = [r for r in raw_facts_val_in if _norm_split_label(r.get("split")) != "train"]
    test_leaks_skipped = 0
    for r in raw_facts_in:
        sp = _resolve_row_split(r)
        if sp == "validation":
            r["split"] = "validation"
            facts_val_rows.append(r)
        elif sp == "test":
            test_leaks_skipped += 1
        else:
            r["split"] = "train"
            facts_train_rows.append(r)

    has_explicit_val_inputs = bool(bps_val_path or reasoning_val_path or facts_val_path)
    val_requested = bool(args.out_sft_val or args.out_dpo_val or has_explicit_val_inputs)

    if val_requested and not has_explicit_val_inputs and not (bps_val_rows or reason_val_rows or facts_val_rows):
        # Fallback: split train documents by family_id BEFORE building SFT/DPO pools.
        bps_train_rows, bps_val_rows = _split_docs_by_family(bps_train_rows, args.val_ratio)
        reason_train_rows, reason_val_rows = _split_docs_by_family(reason_train_rows, args.val_ratio)
        facts_train_rows, facts_val_rows = _split_docs_by_family(facts_train_rows, args.val_ratio)

    # Cross-split family / doc / text hash leakage guard on raw source records (+ test exclusion).
    train_fam_keys: set[str] = set()
    train_doc_ids: set[str] = set()
    train_txt_hashes: set[str] = set()
    for r in bps_train_rows + reason_train_rows + facts_train_rows:
        fk, did, th = _row_identity_keys(r)
        if fk:
            train_fam_keys.add(fk)
        if did:
            train_doc_ids.add(did)
        if th:
            train_txt_hashes.add(th)
    test_fam_keys: set[str] = set()
    test_doc_ids: set[str] = set()
    for r in raw_bps_test_in:
        fk, did, _ = _row_identity_keys(r)
        if fk:
            test_fam_keys.add(fk)
        if did:
            test_doc_ids.add(did)

    cross_split_blocked = test_leaks_skipped

    def _filter_val_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nonlocal cross_split_blocked
        clean: List[Dict[str, Any]] = []
        for r in rows:
            fk, did, th = _row_identity_keys(r)
            if (fk and fk in train_fam_keys) or (did and did in train_doc_ids) or (th and th in train_txt_hashes):
                cross_split_blocked += 1
                continue
            clean.append(r)
        return clean

    bps_val_rows = _filter_val_rows(bps_val_rows)
    reason_val_rows = _filter_val_rows(reason_val_rows)
    facts_val_rows = _filter_val_rows(facts_val_rows)

    # Build raw SFT pools for train (and collect held-out validation splits from local pools).
    bps_sft_raw = _build_bps_sft_pool(bps_train_rows, reason_train_rows, facts_train_rows, rng, include_anchors=True, split_tag="train")
    local_reason_all = _build_local_reasoning_pool(facts_train_rows, reason_train_rows)
    local_instr_all = _build_local_instruction_pool()
    local_code_all = _build_local_code_pool(facts_train_rows, split_tag="train")

    local_reason = [r for r in local_reason_all if r.get("split") != "validation"]
    local_reason_val = [r for r in local_reason_all if r.get("split") == "validation"]
    local_instr = [r for r in local_instr_all if r.get("split") != "validation"]
    local_instr_val = [r for r in local_instr_all if r.get("split") == "validation"]
    local_code = [r for r in local_code_all if r.get("split") != "validation"]
    local_code_val = [r for r in local_code_all if r.get("split") == "validation"]

    q_bps = int(round(args.target_sft * 0.35))
    q_reason = int(round(args.target_sft * 0.25))
    q_instr = int(round(args.target_sft * 0.20))
    q_code = max(0, args.target_sft - q_bps - q_reason - q_instr)

    hf_reason: List[Dict[str, Any]] = []
    hf_instr: List[Dict[str, Any]] = []
    hf_code: List[Dict[str, Any]] = []
    if not args.no_hf:
        hf_reason, hf_instr, hf_code = _load_hf_sft_sources(q_reason, q_instr, q_code, args.seed)

    # Deduplicate across ALL train categories together and resolve conflicting answers on identical prompts.
    all_train_candidates_raw = (
        bps_sft_raw
        + local_reason + hf_reason
        + local_code + hf_code
        + local_instr + hf_instr
    )
    all_train_candidates: List[Dict[str, Any]] = []
    for r in all_train_candidates_raw:
        fk = str(r.get("family_id") or "").strip()
        did = str(r.get("source_document_id") or "").strip()
        if (fk and fk in test_fam_keys) or (did and did in test_doc_ids):
            cross_split_blocked += 1
            continue
        all_train_candidates.append(r)
    all_train_deduped, sft_dups_removed, sft_conflicts_resolved = _dedup_and_resolve_sft(all_train_candidates)

    bps_sft = [r for r in all_train_deduped if r.get("category") == "bps"]
    reason_pool = [r for r in all_train_deduped if r.get("category") == "reasoning"]
    instr_pool = [r for r in all_train_deduped if r.get("category") == "instruction"]
    code_pool = [r for r in all_train_deduped if r.get("category") == "code"]

    # Build & write independent SFT validation across ALL domains BEFORE any _fill_quota oversampling.
    out_sft = Path(args.out_sft)
    out_sft_val: Optional[Path] = None
    if args.out_sft_val:
        out_sft_val = Path(args.out_sft_val)
    elif val_requested:
        out_sft_val = out_sft.with_name(f"{out_sft.stem}_val{out_sft.suffix}")

    val_sft_unique: List[Dict[str, Any]] = []
    if out_sft_val is not None:
        val_bps_cands = _build_bps_sft_pool(
            bps_val_rows, reason_val_rows, facts_val_rows, rng, include_anchors=False, split_tag="validation"
        )
        val_reason_cands = [r for r in _build_local_reasoning_pool(facts_val_rows, reason_val_rows) if r.get("split") == "validation" or r.get("source") == "bps_stat_cot"]
        val_code_cands = [r for r in _build_local_code_pool(facts_val_rows, split_tag="validation") if r.get("split") == "validation" or r.get("source") in ("local_code_bps_python", "local_code_bps_sql")]
        val_candidates = val_bps_cands + local_reason_val + val_reason_cands + local_instr_val + local_code_val + val_code_cands
        val_deduped, _, val_conflicts = _dedup_and_resolve_sft(val_candidates)
        sft_conflicts_resolved += val_conflicts
        train_prompt_sigs = {_sft_prompt_and_answer_sigs(r["messages"])[0] for r in all_train_deduped}
        for r in val_deduped:
            p_sig, _ = _sft_prompt_and_answer_sigs(r["messages"])
            fk = str(r.get("family_id") or "").strip()
            did = str(r.get("source_document_id") or "").strip()
            if (
                p_sig in train_prompt_sigs
                or (fk and (fk in train_fam_keys or fk in test_fam_keys))
                or (did and (did in train_doc_ids or did in test_doc_ids))
            ):
                cross_split_blocked += 1
                continue
            r["split"] = "validation"
            val_sft_unique.append(r)
        if not val_sft_unique:
            raise RuntimeError(
                "Validation SFT requested, but independent validation pool has 0 unique leak-free examples."
            )
        rng.shuffle(val_sft_unique)
        _write_jsonl_atomic(out_sft_val, val_sft_unique)

    # Apply target quotas & English cap ONLY to train SFT.
    def _fill_cat_with_en_cap(pool: List[Dict[str, Any]], quota: int, en_limit: int) -> List[Dict[str, Any]]:
        if not pool or quota <= 0:
            return []
        id_rows = [r for r in pool if r.get("lang") != "en"]
        en_rows = [r for r in pool if r.get("lang") == "en"]
        take_en = min(en_limit, quota) if en_rows else 0
        if id_rows:
            picked_en = _fill_quota(en_rows, take_en, rng) if take_en > 0 else []
            need_id = max(0, quota - len(picked_en))
            picked_id = _fill_quota(id_rows, need_id, rng)
            return picked_en + picked_id
        return _fill_quota(pool, min(quota, en_limit if en_rows else quota), rng)

    en_cap = int(args.target_sft * EN_RATIO_CAP)
    en_reason = int(en_cap * 0.50)
    en_code = int(en_cap * 0.40)
    en_instr = max(0, en_cap - en_reason - en_code)

    anchor_pool = [r for r in bps_sft if str(r.get("source") or "").startswith("bps_anchor") or r.get("source") == "bps_dynamic_multiturn_switch"]
    anchor_quota = min(q_bps, min(480, max(12, args.target_sft // 300))) if anchor_pool else 0
    sel_anchors = _fill_quota(anchor_pool, anchor_quota, rng) if anchor_quota > 0 else []
    sel_bps = sel_anchors + _fill_quota(bps_sft, max(0, q_bps - len(sel_anchors)), rng)
    sel_reason = _fill_cat_with_en_cap(reason_pool, q_reason, en_reason)
    sel_instr = _fill_cat_with_en_cap(instr_pool, q_instr, en_instr)
    sel_code = _fill_cat_with_en_cap(code_pool, q_code, en_code)

    enforced_sft = sel_bps + sel_reason + sel_instr + sel_code
    id_backup = [r for r in all_train_deduped if r.get("lang") != "en"] or all_train_deduped
    while len(enforced_sft) < args.target_sft and id_backup:
        enforced_sft.append(rng.choice(id_backup))
    enforced_sft = enforced_sft[: args.target_sft]
    rng.shuffle(enforced_sft)
    _write_jsonl_atomic(out_sft, enforced_sft)

    # DPO train & independent multi-domain DPO validation.
    dpo_bps_train_raw = _build_bps_dpo_pool(facts_train_rows, bps_train_rows, rng, include_static=True, split_tag="train")
    local_dpo_all = _build_local_dpo_non_bps_pool(args.seed)
    local_dpo_train = [p for p in local_dpo_all if p.get("split") != "validation"]
    local_dpo_val = [p for p in local_dpo_all if p.get("split") == "validation"]

    q_dpo_bps = args.target_dpo // 2
    q_dpo_gen = args.target_dpo - q_dpo_bps
    hf_dpo = [] if args.no_hf else _load_hf_dpo_sources(q_dpo_gen, args.seed)
    dpo_bps_train, dpo_tr_conf = _dedup_dpo(dpo_bps_train_raw)
    gen_dpo_dedup, dpo_hf_conf = _dedup_dpo(local_dpo_train + hf_dpo)
    dpo_bps_train, late_tr = _check_and_filter_dpo_seq_len(dpo_bps_train, args.seq_len, tokenizer=tok)
    gen_dpo_dedup, late_hf = _check_and_filter_dpo_seq_len(gen_dpo_dedup, args.seq_len, tokenizer=tok)

    out_dpo = Path(args.out_dpo)
    out_dpo_val: Optional[Path] = None
    if args.out_dpo_val:
        out_dpo_val = Path(args.out_dpo_val)
    elif val_requested:
        out_dpo_val = out_dpo.with_name(f"{out_dpo.stem}_val{out_dpo.suffix}")

    dpo_val_unique: List[Dict[str, Any]] = []
    dpo_val_conf = 0
    late_val = 0
    if out_dpo_val is not None:
        # Never copy train BPS into DPO val and never multiply static pairs into val.
        dpo_val_bps = _build_bps_dpo_pool(facts_val_rows, bps_val_rows, rng, include_static=False, split_tag="validation")
        dpo_val_dedup, dpo_val_conf = _dedup_dpo(dpo_val_bps + local_dpo_val)
        dpo_val_dedup, late_val = _check_and_filter_dpo_seq_len(dpo_val_dedup, args.seq_len, tokenizer=tok)
        train_dpo_psigs = {_dpo_prompt_sig(p["prompt_messages"]) for p in (dpo_bps_train + gen_dpo_dedup)}
        for p in dpo_val_dedup:
            psig = _dpo_prompt_sig(p["prompt_messages"])
            fk = str(p.get("family_id") or "").strip()
            did = str(p.get("source_document_id") or "").strip()
            if (
                psig in train_dpo_psigs
                or (fk and (fk in train_fam_keys or fk in test_fam_keys))
                or (did and (did in train_doc_ids or did in test_doc_ids))
            ):
                cross_split_blocked += 1
                continue
            p["split"] = "validation"
            dpo_val_unique.append(p)
        if not dpo_val_unique:
            raise RuntimeError(
                "Validation DPO requested, but independent validation DPO pool has 0 unique leak-free pairs."
            )
        rng.shuffle(dpo_val_unique)
        _write_jsonl_atomic(out_dpo_val, dpo_val_unique)

    gen_dpo_pool = gen_dpo_dedup if gen_dpo_dedup else dpo_bps_train
    dpo_final = _fill_quota(dpo_bps_train, q_dpo_bps, rng) + _fill_quota(gen_dpo_pool, q_dpo_gen, rng)
    rng.shuffle(dpo_final)
    _write_jsonl_atomic(out_dpo, dpo_final)

    def _stats(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
        by_cat: Dict[str, int] = {}
        by_src: Dict[str, int] = {}
        by_lang: Dict[str, int] = {}
        for r in rows:
            c = str(r.get("category") or "other")
            s = str(r.get("source") or "unknown")
            l = str(r.get("lang") or "id")
            by_cat[c] = by_cat.get(c, 0) + 1
            by_src[s] = by_src.get(s, 0) + 1
            by_lang[l] = by_lang.get(l, 0) + 1
        return by_cat, by_src, by_lang

    tr_cat, tr_src, tr_lang = _stats(enforced_sft)
    tr_uniq_cat, tr_uniq_src, tr_uniq_lang = _stats(all_train_deduped)
    val_cat, val_src, val_lang = _stats(val_sft_unique)
    _, dpo_tr_src, _ = _stats(dpo_final)
    _, dpo_val_src, _ = _stats(dpo_val_unique)

    summary = {
        "sft_count": len(enforced_sft),
        "sft_unique_count": len(all_train_deduped),
        "sft_target_quotas": {"bps": q_bps, "reasoning": q_reason, "instruction": q_instr, "code": q_code},
        "sft_by_category": tr_cat,
        "sft_unique_by_category": tr_uniq_cat,
        "sft_by_source": tr_src,
        "sft_unique_by_source": tr_uniq_src,
        "sft_by_lang": tr_lang,
        "sft_unique_by_lang": tr_uniq_lang,
        "sft_en_ratio": round(tr_lang.get("en", 0) / max(1, len(enforced_sft)), 4),
        "sft_val_count": len(val_sft_unique),
        "sft_val_by_category": val_cat,
        "sft_val_by_source": val_src,
        "sft_val_by_lang": val_lang,
        "dpo_count": len(dpo_final),
        "dpo_unique_count": len(dpo_bps_train) + len(gen_dpo_dedup),
        "dpo_by_source": dpo_tr_src,
        "dpo_val_count": len(dpo_val_unique),
        "dpo_val_by_source": dpo_val_src,
        "sft_dups_removed": sft_dups_removed,
        "prompt_conflicts_resolved": sft_conflicts_resolved + dpo_tr_conf + dpo_hf_conf + dpo_val_conf,
        "cross_split_overlap_blocked": cross_split_blocked,
        "dpo_seq_len_checked": args.seq_len,
        "dpo_late_diff_dropped": late_tr + late_hf + late_val,
        "out_sft": str(out_sft),
        "out_sft_val": str(out_sft_val) if out_sft_val else None,
        "out_dpo": str(out_dpo),
        "out_dpo_val": str(out_dpo_val) if out_dpo_val else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 SFT (~150K) and Stage 3 DPO (~15K) mixes")
    parser.add_argument("--bps-jsonl", default="data/processed/allstats_v0.3/train.jsonl")
    parser.add_argument("--bps-val-jsonl", default="", help="Optional independent BPS validation JSONL")
    parser.add_argument("--bps-reasoning-sft", default=None, help="Optional BPS reasoning/IFEval SFT JSONL")
    parser.add_argument("--bps-val-reasoning-sft", default="", help="Optional independent validation BPS reasoning SFT JSONL")
    parser.add_argument("--facts-jsonl", default=None, help="Optional BPS dynamic structured_facts.jsonl")
    parser.add_argument("--facts-val-jsonl", default="", help="Optional independent validation structured_facts.jsonl")
    parser.add_argument("--out-sft", default="data/processed/allstats_v0.3/sft_150k_mix.jsonl")
    parser.add_argument("--out-sft-val", default="", help="Optional separate SFT validation output JSONL (written before oversampling)")
    parser.add_argument("--out-dpo", default="data/processed/allstats_v0.3/dpo_15k_mix.jsonl")
    parser.add_argument("--out-dpo-val", default="", help="Optional separate DPO validation output JSONL (written before oversampling)")
    parser.add_argument("--target-sft", type=int, default=150000)
    parser.add_argument("--target-dpo", type=int, default=15000)
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Family-grouped holdout ratio if validation output requested without --bps-val-*")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length budget for DPO chosen/rejected distinction check")
    parser.add_argument("--tokenizer", default="", help="Optional BPE tokenizer JSON for exact DPO truncation check")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-hf", action="store_true", help="Offline mode: skip HuggingFace datasets")
    args = parser.parse_args()
    build_mixes(args)


if __name__ == "__main__":
    main()
