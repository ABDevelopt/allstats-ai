#!/usr/bin/env python3
"""
Build Stage 2 Multi-Skill SFT (~150K) and Stage 3 DPO (~15K) datasets for Allstats AI.

Target SFT composition (with <= 30% English cap across the final mix):
  - 35% BPS Statistics (Direct/RAG/CoT/IFEval/Abstain)
  - 25% Reasoning & Math (Indonesian BPS CoT + MetaMathQA / GSM8K)
  - 20% General Instruction (alpaca-gpt4-indonesian / alpaca-id-cleaned / tulu-3 / OpenHermes)
  - 20% Coding (Indonesian stat Python/SQL/Rust + flytech/iamtarun/CodeFeedback)

Target DPO composition:
  - 50% BPS Preference Pairs (factual precision, abstain/anti-hallucination, anti-repetition, IFEval)
  - 50% General Alignment DPO Pairs (ultrafeedback_binarized / capybara-dpo)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


SYSTEM_BPS = (
    "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang membantu analisis data BPS, "
    "penalaran kuantitatif, pemrograman, dan instruksi umum secara akurat serta jujur."
)
SYSTEM_CODE = (
    "Anda adalah Allstats AI, asisten pemrograman dan analisis data statistik yang menulis kode "
    "bersih, akurat, dan siap dijalankan."
)

EN_RATIO_CAP = 0.30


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
) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": assistant_text.strip()},
        ],
        "source": source,
        "category": category,
        "lang": lang,
    }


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
            # Reject unclosed markdown code blocks (truncated snippets)
            if txt.count("```") % 2 != 0:
                return False
            words = low[:1400].split()
            if len(words) >= 24:
                trigrams = [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]
                if (len(set(trigrams)) / len(trigrams)) < 0.45:
                    return False
    return asst_found and 12 <= total_chars <= 3600


def _dedup_sft(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for row in rows:
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not _is_clean_sft_messages(msgs):
            continue
        sig_src = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in msgs[-2:])
        digest = hashlib.blake2b(sig_src.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append(row)
    return out


def _build_bps_sft_pool(
    bps_rows: List[Dict[str, Any]],
    reasoning_rows: List[Dict[str, Any]],
    facts_rows: List[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []

    for r in reasoning_rows:
        msgs = _norm_messages(r.get("messages"), SYSTEM_BPS)
        if msgs:
            pool.append(
                {
                    "messages": msgs,
                    "source": str(r.get("source") or "bps_reasoning_ifeval"),
                    "category": "bps",
                    "lang": "id",
                }
            )

    for idx, doc in enumerate(bps_rows):
        text = str(doc.get("text") or "").strip()
        if len(text) < 60:
            continue
        title = str(doc.get("title") or doc.get("topic") or "Statistik Resmi Indonesia").strip()
        topic = str(doc.get("topic") or "statistik").strip()
        snippet = text[:950].strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]
        summary = " ".join(sentences[:3]) if sentences else text[:420]

        abstain_targets = [
            ("tingkat kemiskinan Kabupaten Atlantis tahun 2045", "tahun 2045"),
            ("indeks ekspor antariksa Indonesia tahun 2099", "tahun 2099"),
            ("jumlah penduduk Pulau Fiktif X pada sensus 1901", "sensus 1901"),
            ("angka pengangguran Provinsi Nusantara Timur tahun 2050", "tahun 2050"),
            ("produksi komoditas hipotetis Y tahun 2038", "tahun 2038"),
        ]
        mode = idx % 5
        if mode == 0:
            pool.append(
                _make_sft(
                    f"Ringkas poin utama dari materi BPS bertopik '{title}' berikut ini secara jelas:\n\n{snippet}",
                    summary,
                    "bps_corpus_summary",
                    "bps",
                )
            )
        elif mode == 1:
            pool.append(
                _make_sft(
                    f"Berdasarkan cuplikan dokumen BPS di bawah ini, jelaskan informasi utamanya dalam 2 kalimat.\n\n{snippet}",
                    " ".join(sentences[:2]) if len(sentences) >= 2 else summary,
                    "bps_corpus_2sent",
                    "bps",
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
                )
            )
        elif mode == 3:
            pool.append(
                _make_sft(
                    f"Apa penjelasan inti mengenai '{title}' berdasarkan rujukan resmi BPS berikut?\n\n{snippet}",
                    summary,
                    "bps_corpus_explain",
                    "bps",
                )
            )
        else:
            # Grounded negative/abstain example with varied non-existent indicators/years
            fake_q, fake_tag = abstain_targets[idx % len(abstain_targets)]
            pool.append(
                _make_sft(
                    f"Berdasarkan cuplikan BPS berikut saja, sebutkan nilai pasti untuk {fake_q}:\n\n{snippet[:600]}\n\nJika tidak tercantum, nyatakan secara jujur bahwa data tersebut tidak tersedia pada cuplikan.",
                    f"Berdasarkan cuplikan yang diberikan, informasi atau angka untuk {fake_tag} tersebut tidak tercantum sehingga tidak dapat dipastikan.",
                    "bps_abstain_grounded",
                    "bps",
                )
            )

    for idx, f in enumerate(facts_rows):
        pts = f.get("points") or []
        var_label = str(f.get("indicator") or f.get("var_label") or "Indikator BPS").strip()
        ent_label = str(f.get("entity") or "").strip()
        domain_name = str(f.get("domain_label") or f.get("domain_name") or "Indonesia").strip()
        loc_str = f"{ent_label} ({domain_name})" if ent_label and ent_label != domain_name else domain_name
        period = str(pts[-1][0]) if pts else str(f.get("period_label") or f.get("th_id") or "").strip()
        val = pts[-1][1] if pts else f.get("value")
        unit = str(f.get("unit") or "").strip()
        if val is None or not var_label:
            continue
        val_str = f"{val:g}" if isinstance(val, (int, float)) else str(val)
        unit_suffix = f" {unit}" if unit else ""
        if idx % 2 == 0:
            pool.append(
                _make_sft(
                    f"Berapa nilai {var_label} untuk {loc_str} pada periode {period} berdasarkan data dinamis BPS?",
                    f"Berdasarkan data tabel dinamis BPS, nilai {var_label} untuk {loc_str} pada periode {period} adalah {val_str}{unit_suffix}.",
                    "bps_fact_qa",
                    "bps",
                )
            )
        else:
            payload = json.dumps(
                {"indikator": var_label, "wilayah": loc_str, "periode": period, "nilai": val, "satuan": unit},
                ensure_ascii=False,
            )
            pool.append(
                _make_sft(
                    f"Susun ringkasan fakta BPS berikut ke dalam tepat satu objek JSON valid tanpa teks tambahan: "
                    f"{var_label} di {loc_str} periode {period} bernilai {val_str}{unit_suffix}.",
                    payload,
                    "bps_fact_json_ifeval",
                    "bps",
                )
            )

    # Core casual greetings, varied identity, paraphrased BPS concepts & multi-turn topic-switch dialogs
    anchors = _build_conversation_anchors(facts_rows, rng)
    pool.extend(anchors)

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
    anchors = [_make_sft(q, a, "bps_anchor_conv", "bps") for q, a in single_pairs]

    # Multi-turn topic-switching dialogues to prevent topic bleed across turns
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
        anchors.append({"messages": conv, "source": "bps_anchor_multiturn", "category": "bps", "lang": "id"})

    if len(facts_rows) >= 4:
        sampled = rng.sample(facts_rows, min(40, len(facts_rows)))
        for idx in range(0, len(sampled) - 1, 2):
            f1, f2 = sampled[idx], sampled[idx + 1]
            p1, p2 = f1.get("points") or [], f2.get("points") or []
            if not p1 or not p2:
                continue
            ind1, dom1 = str(f1.get("indicator") or ""), str(f1.get("domain_label") or "Indonesia")
            ind2, dom2 = str(f2.get("indicator") or ""), str(f2.get("domain_label") or "Indonesia")
            if not ind1 or not ind2 or ind1 == ind2:
                continue
            try:
                v1 = float(p1[-1][1])
                v2 = float(p2[-1][1])
                t1, t2 = str(p1[-1][0]), str(p2[-1][0])
            except (TypeError, ValueError, IndexError):
                continue
            u1 = f" {f1.get('unit')}" if f1.get("unit") else ""
            u2 = f" {f2.get('unit')}" if f2.get("unit") else ""
            anchors.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {"role": "user", "content": "hai"},
                        {"role": "assistant", "content": "Hai! Saya Allstats AI. Indikator BPS apa yang sedang Anda cari?"},
                        {"role": "user", "content": f"Berapa {ind1} di {dom1} periode {t1}?"},
                        {"role": "assistant", "content": f"Nilai {ind1} di {dom1} pada {t1} adalah {v1:g}{u1}."},
                        {"role": "user", "content": f"Sekarang ganti topik: berapa {ind2} di {dom2} periode {t2}?"},
                        {"role": "assistant", "content": f"Untuk {ind2} di {dom2} pada periode {t2}, nilainya tercatat {v2:g}{u2}."},
                    ],
                    "source": "bps_dynamic_multiturn_switch",
                    "category": "bps",
                    "lang": "id",
                }
            )
    return anchors


def _build_local_reasoning_pool(facts_rows: List[Dict[str, Any]], reasoning_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    for r in reasoning_rows:
        src = str(r.get("source") or "")
        cat = str(r.get("category") or "")
        msgs = _norm_messages(r.get("messages"), SYSTEM_BPS)
        if not msgs:
            continue
        asst_txt = msgs[-1].get("content", "")
        if cat == "reasoning" or "cot" in src or "math" in src or "reason" in src or "Langkah perhitungan:" in asst_txt:
            pool.append({"messages": msgs, "source": src or "bps_stat_cot", "category": "reasoning", "lang": "id"})

    # Parameterized deterministic Indonesian statistical CoT exercises
    for k in range(1, 21):
        ak = 800 + k * 75
        unemp = 32 + k * 5
        tpt = (unemp / ak) * 100.0
        pool.append(
            _make_sft(
                f"Wilayah contoh {k} mencatat {ak:,} ribu angkatan kerja dan {unemp:,} ribu pengangguran terbuka. Hitung TPT langkah demi langkah.",
                f"Langkah 1: TPT = (Pengangguran / Angkatan Kerja) x 100%.\nLangkah 2: ({unemp} / {ak}) x 100% = {tpt:.2f}%.\nKesimpulan: TPT sebesar {tpt:.2f}%.",
                "local_stat_cot_tpt",
                "reasoning",
            )
        )
        ihk0 = 110.0 + k * 1.5
        ihk1 = ihk0 + 2.5 + (k % 4) * 0.6
        inf = ((ihk1 - ihk0) / ihk0) * 100.0
        pool.append(
            _make_sft(
                f"IHK bulan ini naik dari {ihk0:.1f} tahun lalu menjadi {ihk1:.1f}. Hitung inflasi tahunan (YoY) secara rinci.",
                f"Langkah 1: Selisih IHK = {ihk1:.1f} - {ihk0:.1f} = {ihk1 - ihk0:.2f}.\nLangkah 2: Inflasi YoY = ({ihk1 - ihk0:.2f} / {ihk0:.1f}) x 100% = {inf:.2f}%.\nKesimpulan: Inflasi tahunan sebesar {inf:.2f}%.",
                "local_stat_cot_yoy",
                "reasoning",
            )
        )
        tot_p = 1_500_000 + k * 120_000
        poor_p = 90_000 + k * 8_500
        p0 = (poor_p / tot_p) * 100.0
        pool.append(
            _make_sft(
                f"Dari total {tot_p:,} penduduk, tercatat {poor_p:,} jiwa berada di bawah Garis Kemiskinan. Hitung persentase penduduk miskin (P0).",
                f"Langkah 1: P0 = (Penduduk Miskin / Total Penduduk) x 100%.\nLangkah 2: ({poor_p} / {tot_p}) x 100% = {p0:.2f}%.\nKesimpulan: P0 adalah {p0:.2f}%.",
                "local_stat_cot_p0",
                "reasoning",
            )
        )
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
    ]
    return [_make_sft(q, a, "local_instruction_id", "instruction") for q, a in items]


def _build_local_code_pool(facts_rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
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
    ]
    pool = [_make_sft(q, a, "local_code_stat", "code", system_text=SYSTEM_CODE) for q, a in items]
    for idx, f in enumerate((facts_rows or [])[:1500]):
        pts = f.get("points") or []
        ind = str(f.get("indicator") or "").strip()
        dom = str(f.get("domain_label") or "Indonesia").strip()
        if len(pts) < 2 or not ind:
            continue
        try:
            vals = [round(float(v), 4) for _, v in pts]
            periods = [str(p) for p, _ in pts]
        except (TypeError, ValueError):
            continue
        if idx % 2 == 0:
            pool.append(
                _make_sft(
                    f"Tulis skrip Python untuk menghitung rata-rata serta perubahan {ind} ({dom}) pada periode {periods}.",
                    f"```python\nperiode = {periods!r}\nnilai = {vals!r}\n"
                    f"rata2 = sum(nilai) / len(nilai)\nperubahan = nilai[-1] - nilai[-2]\n"
                    f"print(f'Rata-rata={{rata2:.2f}}, Perubahan={{perubahan:+.2f}}')\n```",
                    "local_code_bps_python",
                    "code",
                    system_text=SYSTEM_CODE,
                )
            )
        else:
            ind_sql = ind.replace("'", "''")
            dom_sql = dom.replace("'", "''")
            pool.append(
                _make_sft(
                    f"Tulis query SQL untuk mengambil tren nilai indikator '{ind}' pada domain '{dom}' berurutan menurut tahun.",
                    f"```sql\nSELECT tahun, nilai\nFROM data_dinamis_bps\n"
                    f"WHERE indikator = '{ind_sql}' AND wilayah = '{dom_sql}'\nORDER BY tahun ASC;\n```",
                    "local_code_bps_sql",
                    "code",
                    system_text=SYSTEM_CODE,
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

    # 1. Instruction: Indonesian first, then English mixture
    for ex in _iter_ds("FreedomIntelligence/alpaca-gpt4-indonesian", None, "train", max(1000, need_instruction // 2)):
        msgs = _norm_messages(ex.get("conversations"), SYSTEM_BPS)
        if msgs:
            instruction.append({"messages": msgs, "source": "alpaca-gpt4-indonesian", "category": "instruction", "lang": "id"})
        else:
            q = str(ex.get("instruction") or "").strip()
            inp = str(ex.get("input") or "").strip()
            a = str(ex.get("output") or "").strip()
            if q and a:
                prompt = f"{q}\n\nKonteks:\n{inp}" if inp else q
                instruction.append(_make_sft(prompt, a, "alpaca-gpt4-indonesian", "instruction", lang="id"))

    for ex in _iter_ds("cahya/alpaca-id-cleaned", None, "train", max(1000, need_instruction // 3)):
        q = str(ex.get("instruction") or "").strip()
        inp = str(ex.get("input") or "").strip()
        a = str(ex.get("output") or "").strip()
        if q and a:
            prompt = f"{q}\n\nInput:\n{inp}" if inp else q
            instruction.append(_make_sft(prompt, a, "cahya-alpaca-id", "instruction", lang="id"))

    for ex in _iter_ds("allenai/tulu-3-sft-mixture", None, "train", max(500, need_instruction // 3)):
        msgs = _norm_messages(ex.get("messages"), SYSTEM_BPS)
        if msgs:
            instruction.append({"messages": msgs, "source": "tulu-3-sft", "category": "instruction", "lang": "en"})

    # 2. Reasoning & Math
    for ex in _iter_ds("meta-math/MetaMathQA", None, "train", max(500, need_reasoning // 2)):
        q = str(ex.get("query") or "").strip()
        a = str(ex.get("response") or "").strip()
        if q and a:
            reasoning.append(_make_sft(q, a, "MetaMathQA", "reasoning", lang="en"))

    for ex in _iter_ds("openai/gsm8k", "main", "train", max(500, min(7500, need_reasoning // 4))):
        q = str(ex.get("question") or "").strip()
        a = str(ex.get("answer") or "").strip()
        if q and a:
            reasoning.append(_make_sft(q, a, "gsm8k", "reasoning", lang="en"))

    # 3. Code
    for ex in _iter_ds("flytech/python-codes-25k", None, "train", max(500, need_code // 2)):
        q = str(ex.get("instruction") or "").strip()
        inp = str(ex.get("input") or "").strip()
        a = str(ex.get("output") or "").strip()
        if q and a:
            prompt = f"{q}\n{inp}".strip() if inp else q
            code.append(_make_sft(prompt, a, "python-codes-25k", "code", lang="en", system_text=SYSTEM_CODE))

    for ex in _iter_ds("iamtarun/python_code_instructions_18k_alpaca", None, "train", max(500, need_code // 3)):
        q = str(ex.get("instruction") or "").strip()
        inp = str(ex.get("input") or "").strip()
        a = str(ex.get("output") or "").strip()
        if q and a:
            prompt = f"{q}\n\n{inp}" if inp else q
            code.append(_make_sft(prompt, a, "python-code-18k", "code", lang="en", system_text=SYSTEM_CODE))

    return reasoning, instruction, code


def _fill_quota(pool: List[Dict[str, Any]], target_n: int, rng: random.Random) -> List[Dict[str, Any]]:
    if not pool or target_n <= 0:
        return []
    out: List[Dict[str, Any]] = []
    if len(pool) >= target_n:
        return rng.sample(pool, target_n)
    # Deterministic cycling when pool is smaller than requested quota (e.g. offline mode)
    indices = list(range(len(pool)))
    while len(out) < target_n:
        rng.shuffle(indices)
        for i in indices:
            out.append(pool[i])
            if len(out) >= target_n:
                break
    return out


def _build_bps_dpo_pool(facts_rows: List[Dict[str, Any]], bps_rows: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for idx, f in enumerate(facts_rows):
        pts = f.get("points") or []
        var_label = str(f.get("indicator") or f.get("var_label") or "").strip()
        domain = str(f.get("domain_label") or f.get("domain_name") or "Indonesia").strip()
        ent = str(f.get("entity") or "").strip()
        loc_str = f"{ent} ({domain})" if ent and ent != domain else domain
        period = str(pts[-1][0]) if pts else str(f.get("period_label") or "").strip()
        val = pts[-1][1] if pts else f.get("value")
        unit = str(f.get("unit") or "").strip()
        if not var_label or val is None:
            continue
        val_str = f"{val:g}" if isinstance(val, (int, float)) else str(val)
        u_str = f" {unit}" if unit else ""
        if isinstance(val, (int, float)):
            wrong_val = f"{(val * 1.43 + 3.1):.2f}"
        else:
            wrong_val = "99,9"

        if idx % 2 == 0:
            pairs.append(
                {
                    "prompt_messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {"role": "user", "content": f"Berdasarkan data BPS, berapa nilai {var_label} untuk {loc_str} periode {period}?"},
                    ],
                    "chosen": f"Nilai {var_label} untuk {loc_str} pada periode {period} tercatat sebesar {val_str}{u_str}.",
                    "rejected": f"Nilai {var_label} untuk {loc_str} pada periode {period} diperkirakan sekitar {wrong_val}{u_str}.",
                    "source": "bps_dpo_fact_accuracy",
                    "category": "bps_dpo",
                }
            )
        else:
            pairs.append(
                {
                    "prompt_messages": [
                        {"role": "system", "content": SYSTEM_BPS},
                        {"role": "user", "content": f"Sebutkan tepat 2 kalimat mengenai fakta BPS ini tanpa mengulang kata: {var_label} ({loc_str}, {period}) = {val_str}{u_str}."},
                    ],
                    "chosen": f"Indikator {var_label} untuk {loc_str} pada periode {period} bernilai {val_str}{u_str}. Angka ini berasal dari pencatatan resmi tabel dinamis Badan Pusat Statistik.",
                    "rejected": f"{var_label} adalah {var_label} yang nilainya {val_str}{u_str}, dan {var_label} di {loc_str} selalu {val_str}{u_str} dan lain lain lain.",
                    "source": "bps_dpo_anti_repeat",
                    "category": "bps_dpo",
                }
            )

    for doc in bps_rows[:300]:
        text = str(doc.get("text") or "").strip()
        if len(text) < 80:
            continue
        snip = text[:550].strip()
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
            }
        )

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
        for _ in range(12):
            pairs.append(
                {
                    "prompt_messages": [{"role": "system", "content": SYSTEM_BPS}, {"role": "user", "content": q}],
                    "chosen": ch,
                    "rejected": rj,
                    "source": src,
                    "category": "bps_dpo",
                }
            )

    # Anti-topic-bleed DPO pairs across multi-turn context switches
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
        for _ in range(12):
            pairs.append(
                {
                    "prompt_messages": p_msgs,
                    "chosen": ch,
                    "rejected": rj,
                    "source": src,
                    "category": "bps_dpo",
                }
            )

    rng.shuffle(pairs)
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
                    }
                )
                cnt += 1
                if cnt >= take_n:
                    break
        except Exception as exc:
            print(f"[Warn] gagal memuat DPO {repo}: {exc}", flush=True)
    return pairs


def build_mixes(args: argparse.Namespace) -> Dict[str, Any]:
    rng = random.Random(args.seed)

    bps_rows = _read_jsonl(Path(args.bps_jsonl))
    reasoning_rows = _read_jsonl(Path(args.bps_reasoning_sft))
    facts_rows = _read_jsonl(Path(args.facts_jsonl))

    bps_sft = _dedup_sft(_build_bps_sft_pool(bps_rows, reasoning_rows, facts_rows, rng))
    local_reason = _build_local_reasoning_pool(facts_rows, reasoning_rows)
    local_instr = _build_local_instruction_pool()
    local_code = _build_local_code_pool(facts_rows)

    q_bps = int(round(args.target_sft * 0.35))
    q_reason = int(round(args.target_sft * 0.25))
    q_instr = int(round(args.target_sft * 0.20))
    q_code = max(0, args.target_sft - q_bps - q_reason - q_instr)

    hf_reason: List[Dict[str, Any]] = []
    hf_instr: List[Dict[str, Any]] = []
    hf_code: List[Dict[str, Any]] = []
    if not args.no_hf:
        hf_reason, hf_instr, hf_code = _load_hf_sft_sources(q_reason, q_instr, q_code, args.seed)

    reason_pool = _dedup_sft(local_reason + hf_reason)
    instr_pool = _dedup_sft(local_instr + hf_instr)
    code_pool = _dedup_sft(local_code + hf_code)

    def _fill_cat_with_en_cap(pool: List[Dict[str, Any]], quota: int, en_limit: int) -> List[Dict[str, Any]]:
        if not pool or quota <= 0:
            return []
        id_rows = [r for r in pool if r.get("lang") != "en"]
        en_rows = [r for r in pool if r.get("lang") == "en"]
        take_en = min(en_limit, quota) if en_rows else 0
        # Reserve EN allowance without letting EN consume the category quota beyond its share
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

    anchor_pool = _build_conversation_anchors(facts_rows, rng)
    anchor_quota = min(q_bps, min(480, max(12, args.target_sft // 300)))
    sel_anchors = _fill_quota(anchor_pool, anchor_quota, rng)
    sel_bps = sel_anchors + _fill_quota(bps_sft, max(0, q_bps - len(sel_anchors)), rng)
    sel_reason = _fill_cat_with_en_cap(reason_pool, q_reason, en_reason)
    sel_instr = _fill_cat_with_en_cap(instr_pool, q_instr, en_instr)
    sel_code = _fill_cat_with_en_cap(code_pool, q_code, en_code)

    enforced_sft = sel_bps + sel_reason + sel_instr + sel_code
    id_backup = _dedup_sft(bps_sft + local_reason + local_instr + local_code)
    while len(enforced_sft) < args.target_sft and id_backup:
        enforced_sft.append(rng.choice(id_backup))
    enforced_sft = enforced_sft[: args.target_sft]
    rng.shuffle(enforced_sft)

    out_sft = Path(args.out_sft)
    out_sft.parent.mkdir(parents=True, exist_ok=True)
    with out_sft.open("w", encoding="utf-8") as f:
        for row in enforced_sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # DPO pairs: 50% BPS + 50% general HF (or local fallback if --no-hf)
    dpo_bps = _build_bps_dpo_pool(facts_rows, bps_rows, rng)
    q_dpo_bps = args.target_dpo // 2
    q_dpo_gen = args.target_dpo - q_dpo_bps
    hf_dpo = [] if args.no_hf else _load_hf_dpo_sources(q_dpo_gen, args.seed)
    gen_dpo_pool = hf_dpo if hf_dpo else dpo_bps
    dpo_final = _fill_quota(dpo_bps, q_dpo_bps, rng) + _fill_quota(gen_dpo_pool, q_dpo_gen, rng)
    rng.shuffle(dpo_final)

    out_dpo = Path(args.out_dpo)
    out_dpo.parent.mkdir(parents=True, exist_ok=True)
    with out_dpo.open("w", encoding="utf-8") as f:
        for row in dpo_final:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_cat: Dict[str, int] = {}
    en_final = 0
    for row in enforced_sft:
        cat = str(row.get("category") or "other")
        by_cat[cat] = by_cat.get(cat, 0) + 1
        if row.get("lang") == "en":
            en_final += 1

    summary = {
        "sft_count": len(enforced_sft),
        "sft_by_category": by_cat,
        "sft_en_ratio": round(en_final / max(1, len(enforced_sft)), 4),
        "dpo_count": len(dpo_final),
        "out_sft": str(out_sft),
        "out_dpo": str(out_dpo),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 SFT (~150K) and Stage 3 DPO (~15K) mixes")
    parser.add_argument("--bps-jsonl", default="data/processed/allstats_v0.3/train.jsonl")
    parser.add_argument("--bps-reasoning-sft", default="data/processed/allstats_v0.3/bps_reasoning_ifeval_sft.jsonl")
    parser.add_argument("--facts-jsonl", default="data/raw/bps_dynamic_verbalized/structured_facts.jsonl")
    parser.add_argument("--out-sft", default="data/processed/allstats_v0.3/sft_150k_mix.jsonl")
    parser.add_argument("--out-dpo", default="data/processed/allstats_v0.3/dpo_15k_mix.jsonl")
    parser.add_argument("--target-sft", type=int, default=150000)
    parser.add_argument("--target-dpo", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-hf", action="store_true", help="Offline mode: skip HuggingFace datasets")
    args = parser.parse_args()
    build_mixes(args)


if __name__ == "__main__":
    main()
