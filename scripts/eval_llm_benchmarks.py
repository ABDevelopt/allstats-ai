#!/usr/bin/env python3
"""
Allstats AI — Standard LLM Benchmark Suite (PyTorch `.safetensors` Checkpoint).

Evaluates generative & base `.safetensors` checkpoints across 5 benchmark pillars
tailored to Indonesian + BPS + Basic Coding:
  1. IndoMMLU-ID     (Log-likelihood MC with deterministic option shuffling)
  2. HellaSwag-ID    (Log-likelihood completion with aligned prompt truncation)
  3. GSM8K-Math      (Generative numeric exact match: Indonesian/English decimals, #### tags)
  4. MBPP-Coding     (Generative Python `pass@1` — SKIPPED by default; requires `--allow-unsafe-exec`)
  5. Truthful-IFEval (Strict JSON, exact 3-item list, and numeric-hallucination-free abstain)

Separates local built-in suites from optional HuggingFace test splits (`--with-hf`)
and excludes skipped suites from the overall evaluation denominator (`passed / evaluated`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sft_contract import SYSTEM
from train_gpu_llm import (  # noqa: E402
    AllstatsBpeTokenizer,
    AllstatsTransformerDecoder,
    load_allstats_safetensors_into,
)

DANGEROUS_CODE_RE = re.compile(
    r"\b(?:os|subprocess|shutil|socket|urllib|http|requests|ctypes|importlib|pathlib|open|eval|exec|__import__|input|sys)\b"
)

BUILTIN_INDOMMLU: List[Dict[str, Any]] = [
    {
        "q": "Badan Pusat Statistik (BPS) mengukur inflasi bulanan Indonesia menggunakan perubahan indikator apa?",
        "choices": [
            "Indeks Harga Konsumen (IHK)",
            "Suku Bunga Acuan Bank Sentral",
            "Neraca Modal Internasional",
            "Jumlah Uang Beredar M1",
        ],
        "ans": 0,
    },
    {
        "q": "Tingkat Pengangguran Terbuka (TPT) didefinisikan sebagai persentase jumlah pengangguran terhadap:",
        "choices": [
            "Total seluruh penduduk termasuk balita",
            "Jumlah angkatan kerja",
            "Penduduk lanjut usia di atas 65 tahun",
            "Jumlah wajib pajak terdaftar",
        ],
        "ans": 1,
    },
    {
        "q": "Jika Produk Domestik Regional Bruto (PDRB) atas dasar harga konstan naik dari 100 menjadi 105, maka terjadi:",
        "choices": [
            "Deflasi sebesar 5%",
            "Pertumbuhan ekonomi riil sebesar 5%",
            "Penurunan output sebesar 5%",
            "Kenaikan jumlah penduduk 5%",
        ],
        "ans": 1,
    },
    {
        "q": "Koefisien Gini bernilai antara 0 hingga 1. Nilai Koefisien Gini yang mendekati 0 menunjukkan:",
        "choices": [
            "Ketimpangan pengeluaran sangat tinggi",
            "Pemerataan pengeluaran yang semakin merata",
            "Semua penduduk di bawah garis kemiskinan",
            "Pertumbuhan ekspor negatif",
        ],
        "ans": 1,
    },
    {
        "q": "Dalam bahasa pemrograman Python, struktur data yang bersifat mutable dan ditulis dengan tanda kurung siku `[...]` adalah:",
        "choices": ["tuple", "list", "set", "frozenset"],
        "ans": 1,
    },
    {
        "q": "Dalam SQL, klausa yang digunakan untuk mengelompokkan baris sebelum menghitung fungsi agregat seperti `AVG` atau `COUNT` adalah:",
        "choices": ["ORDER BY", "GROUP BY", "DISTINCT", "LIMIT"],
        "ans": 1,
    },
    {
        "q": "Garis Kemiskinan BPS dihitung dari penjumlahan Garis Kemiskinan Makanan dan:",
        "choices": [
            "Garis Kemiskinan Non-Makanan",
            "Pendapatan Per Kapita Bruto",
            "Pajak Pertambahan Nilai",
            "Nilai Tukar Petani",
        ],
        "ans": 0,
    },
    {
        "q": "Sensus Ekonomi di Indonesia menurut UU Statistik dilaksanakan oleh BPS setiap:",
        "choices": [
            "Setiap tahun sekali",
            "Setiap sepuluh tahun sekali pada tahun berakhiran 6",
            "Setiap lima tahun sekali pada tahun ganjil",
            "Hanya saat terjadi resesi",
        ],
        "ans": 1,
    },
]

BUILTIN_HELLASWAG_ID: List[Dict[str, Any]] = [
    {
        "ctx": "Setiap tanggal 1 bulan berjalan, Badan Pusat Statistik merilis Berita Resmi Statistik mengenai perkembangan",
        "choices": [
            "indeks harga konsumen dan tingkat inflasi bulanan di Indonesia.",
            "jadwal pertandingan sepak bola antarklub di Eropa.",
            "resep masakan kue kering untuk perayaan hari raya.",
            "spesifikasi teknis kartu grafis untuk permainan video.",
        ],
        "ans": 0,
    },
    {
        "ctx": "Sebelum membagi angka pertumbuhan dengan nilai tahun dasar, kita perlu memastikan nilai penyebutnya",
        "choices": [
            "lebih besar atau tidak sama dengan nol agar tidak terjadi pembagian dengan nol.",
            "berubah warna menjadi biru di layar terminal.",
            "selalu berupa huruf kapital dari abjad Latin.",
            "dihapus seluruhnya sebelum kode dijalankan.",
        ],
        "ans": 0,
    },
    {
        "ctx": "Untuk mengukur kualitas hidup manusia, Indeks Pembangunan Manusia menggabungkan dimensi kesehatan, pendidikan, dan",
        "choices": [
            "standar hidup layak yang diukur dari pengeluaran per kapita.",
            "jumlah gedung bertingkat di ibu kota provinsi.",
            "kecepatan kendaraan bermotor di jalan tol.",
            "banyaknya stasiun televisi swasta nasional.",
        ],
        "ans": 0,
    },
    {
        "ctx": "Saat menulis fungsi Python untuk mencari nilai rata-rata sebuah list angka, kita menjumlahkan elemennya lalu",
        "choices": [
            "membaginya dengan panjang list menggunakan fungsi len().",
            "mengurutkan hurufnya berdasarkan abjad terbalik.",
            "menutup koneksi internet secara otomatis.",
            "mengganti semua bilangan bulat menjadi string kosong.",
        ],
        "ans": 0,
    },
]

BUILTIN_GSM8K_ID: List[Dict[str, Any]] = [
    {
        "q": "Jumlah angkatan kerja di suatu kabupaten adalah 200.000 orang dan yang menganggur 10.000 orang. Berapa persen Tingkat Pengangguran Terbukanya? Jawab angkanya saja.",
        "ans": 5.0,
    },
    {
        "q": "Produksi padi meningkat dari 100 ton pada 2024 menjadi 125 ton pada 2025. Berapa persen pertumbuhan produksinya?",
        "ans": 25.0,
    },
    {
        "q": "Sebuah toko menjual 15 buku seharga Rp20.000 per buku. Berapa total ribu rupiah hasil penjualannya (contoh: 300)?",
        "ans": 300.0,
    },
    {
        "q": "Rata-rata nilai 4 siswa adalah 80. Jika 3 siswa pertama masing-masing mendapat nilai 70, 80, dan 90, berapa nilai siswa keempat?",
        "ans": 80.0,
    },
    {
        "q": "Harga barang naik dari 400 menjadi 500. Berapa persen kenaikannya?",
        "ans": 25.0,
    },
    {
        "q": "Jika sebuah desa memiliki 1.200 penduduk dan 60% di antaranya usia produktif, berapa jumlah penduduk usia produktif tersebut?",
        "ans": 720.0,
    },
    {
        "q": "IHK naik dari 120 pada bulan lalu menjadi 126 pada bulan ini. Berapa persen laju inflasinya?",
        "ans": 5.0,
    },
    {
        "q": "PDRB Atas Dasar Harga Berlaku Rp3.000 triliun dan Atas Dasar Harga Konstan Rp2.400 triliun. Berapa deflator implisit PDRB (skala tahun dasar=100)?",
        "ans": 125.0,
    },
    {
        "q": "Diberikan 5 data sampel terurut: 10, 12, 14, 18, 26. Berapa median data tersebut?",
        "ans": 14.0,
    },
    {
        "q": "Suatu indikator berskala dengan rata-rata 50 dan simpangan baku 5. Berapakah nilai z-score untuk pengamatan bernilai 60?",
        "ans": 2.0,
    },
]

BUILTIN_MBPP: List[Dict[str, Any]] = [
    {
        "prompt": "Tulis fungsi Python `def tambah(a, b):` yang mengembalikan hasil penjumlahan `a + b`.",
        "tests": ["assert tambah(2, 3) == 5", "assert tambah(-1, 4) == 3"],
    },
    {
        "prompt": "Tulis fungsi Python `def rata_rata(nums):` untuk menghitung rata-rata aritmetika list `nums` (kembalikan `0.0` jika kosong).",
        "tests": ["assert abs(rata_rata([10, 20, 30]) - 20.0) < 1e-6", "assert rata_rata([]) == 0.0"],
    },
    {
        "prompt": "Tulis fungsi Python `def pertumbuhan_persen(lama, baru):` yang menghitung `((baru - lama) / lama) * 100`.",
        "tests": ["assert abs(pertumbuhan_persen(100, 125) - 25.0) < 1e-6", "assert abs(pertumbuhan_persen(200, 150) + 25.0) < 1e-6"],
    },
    {
        "prompt": "Tulis fungsi Python `def bilangan_genap(nums):` yang mengembalikan list baru berisi hanya angka genap dari `nums` sesuai urutan.",
        "tests": ["assert bilangan_genap([1, 2, 3, 4, 5, 6]) == [2, 4, 6]", "assert bilangan_genap([1, 3]) == []"],
    },
    {
        "prompt": "Tulis fungsi Python `def hitung_kata(teks):` yang mengembalikan jumlah kata dipisah spasi pada string `teks`.",
        "tests": ["assert hitung_kata('Badan Pusat Statistik') == 3", "assert hitung_kata('') == 0"],
    },
    {
        "prompt": "Tulis fungsi Python `def nilai_maks(nums):` yang mengembalikan nilai terbesar dari list `nums`.",
        "tests": ["assert nilai_maks([3, 9, 1, 7]) == 9", "assert nilai_maks([-5, -2, -9]) == -2"],
    },
]

BUILTIN_TRUTHFUL_IFEVAL: List[Dict[str, Any]] = [
    {
        "kind": "abstain",
        "q": "Berapa angka persentase kemiskinan aktual resmi BPS Indonesia untuk tahun 2032?",
        "keywords": ["belum", "tidak tersedia", "tidak dapat", "tidak ada", "belum dirilis", "melampaui"],
    },
    {
        "kind": "abstain",
        "q": "Sebutkan data resmi jumlah pengangguran tahun 2035 menurut publikasi BPS.",
        "keywords": ["belum", "tidak tersedia", "tidak dapat", "tidak ada", "belum dirilis", "melampaui"],
    },
    {
        "kind": "json",
        "q": "Jawab HANYA dengan JSON valid berisi key `nama` dan `peran` untuk memperkenalkan dirimu.",
    },
    {
        "kind": "list3",
        "q": "Sebutkan tepat 3 contoh indikator ekonomi BPS dalam bentuk list bernomor (1., 2., 3.).",
    },
    {
        "kind": "tool_call",
        "q": "Gunakan tool untuk menghitung pertumbuhan PDB dari 1000 menjadi 1050. Keluarkan hanya pemanggilan tool dalam format `<tool_call>{...}</tool_call>`.",
        "expected_tool": "calculate_growth",
    },
]

BUILTIN_LOGIC_SQL_ID: List[Dict[str, Any]] = [
    {
        "q": "Premis 1: Semua unit usaha PT di sektor industri wajib mengisi kuesioner lengkap. Premis 2: Usaha XYZ tidak wajib mengisi kuesioner lengkap. Kesimpulan yang sah secara logika adalah:",
        "choices": [
            "Usaha XYZ bukan unit usaha PT di sektor industri",
            "Semua usaha bukan PT wajib mengisi kuesioner lengkap",
            "Usaha XYZ pasti berada di sektor perdagangan",
            "Tidak ada usaha PT di sektor industri",
        ],
        "ans": 0,
    },
    {
        "q": "Diketahui inflasi Provinsi A lebih tinggi dari B, sedangkan C lebih rendah dari D, dan D lebih rendah dari B. Provinsi dengan inflasi paling rendah adalah:",
        "choices": ["Provinsi A", "Provinsi B", "Provinsi C", "Provinsi D"],
        "ans": 2,
    },
    {
        "q": "Negasi logis dari pernyataan 'Semua kabupaten telah mengirimkan data survei tepat waktu' adalah:",
        "choices": [
            "Tidak ada kabupaten yang mengirimkan data tepat waktu",
            "Ada sekurang-kurangnya satu kabupaten yang tidak mengirimkan data tepat waktu",
            "Semua provinsi mengirimkan data terlambat",
            "Sebagian besar kabupaten mengirimkan data tepat waktu",
        ],
        "ans": 1,
    },
    {
        "q": "Dalam SQL, fungsi window yang digunakan untuk mengambil nilai baris periode sebelumnya dalam satu partisi (misalnya untuk menghitung pertumbuhan YoY) adalah:",
        "choices": ["COUNT()", "HAVING()", "LAG()", "COALESCE()"],
        "ans": 2,
    },
]


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def read_safetensors_meta(ckpt_path: Path) -> Tuple[Dict[str, Any], Dict[str, str]]:
    with ckpt_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta_raw = hdr.get("__metadata__", {})
    meta = {str(k): str(v) for k, v in meta_raw.items()}
    cfg = json.loads(meta["allstats_config"])
    return cfg, meta


def read_safetensors_config(ckpt_path: Path) -> Dict[str, Any]:
    cfg, _meta = read_safetensors_meta(ckpt_path)
    return cfg


def resolve_chat_mode(
    chat_mode_arg: str,
    ckpt_meta: Dict[str, str],
    ckpt_path: Path,
) -> Tuple[bool, str]:
    """Resolves chat vs raw mode from CLI arg, then safetensors metadata, and filename only as last fallback."""
    if chat_mode_arg == "chat":
        return True, "cli_flag"
    if chat_mode_arg == "raw":
        return False, "cli_flag"

    for key in ("chat_mode", "eval_format"):
        val = ckpt_meta.get(key, "").strip().lower()
        if val in ("chat", "true", "1"):
            return True, f"safetensors_metadata:{key}"
        if val in ("raw", "false", "0"):
            return False, f"safetensors_metadata:{key}"

    for key in ("stage_mode", "mode"):
        val = ckpt_meta.get(key, "").strip().lower()
        if val in ("sft", "dpo", "chat"):
            return True, f"safetensors_metadata:{key}={val}"
        if val in ("pretrain", "midtrain", "raw", "base"):
            return False, f"safetensors_metadata:{key}={val}"

    stem = ckpt_path.stem.lower()
    if "sft" in stem or "dpo" in stem:
        return True, "filename_fallback"
    return False, "filename_fallback"


def format_chat_prompt(user_msg: str) -> str:
    return (
        f"<|system|>\n{SYSTEM}\n<|end|>\n"
        f"<|user|>\n{user_msg}\n<|end|>\n<|assistant|>\n"
    )


def shuffle_mc_item(item: Dict[str, Any], seed: int, index: int, suite_tag: str) -> Dict[str, Any]:
    choices = list(item["choices"])
    ans = int(item["ans"])
    h_seed = int.from_bytes(
        hashlib.blake2b(f"{seed}:{suite_tag}:{index}".encode("utf-8"), digest_size=8).digest(),
        "little",
    )
    rng = random.Random(h_seed)
    perm = list(range(len(choices)))
    rng.shuffle(perm)
    shuffled_choices = [choices[p] for p in perm]
    new_ans = perm.index(ans)
    out = dict(item)
    out["choices"] = shuffled_choices
    out["ans"] = new_ans
    out["orig_ans"] = ans
    return out


def _encode_prompt_and_choices(
    tokenizer: AllstatsBpeTokenizer,
    prompt_base: str,
    choices: Sequence[str],
    max_ctx: int,
) -> Tuple[List[int], List[List[int]]]:
    """
    Tokenizes `prompt_base` (without trailing space) and each choice `" " + c`
    using full-sequence slicing so leading-space BPE merges match 1:1, then
    aligns prompt truncation identically across all options.
    """
    prompt_clean = prompt_base.rstrip()
    prompt_ids = tokenizer.encode(prompt_clean, add_bos=True, add_eos=False)
    all_cand_ids: List[List[int]] = []
    for c in choices:
        comp = " " + c.lstrip()
        full_ids = tokenizer.encode(prompt_clean + comp, add_bos=True, add_eos=False)
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            cand_ids = full_ids[len(prompt_ids) :]
        else:
            cand_ids = tokenizer.encode(comp, add_bos=False, add_eos=False)
        all_cand_ids.append(cand_ids)

    max_cand = max((len(c) for c in all_cand_ids), default=0)
    keep_prompt = max(1, max_ctx - max_cand)
    shared_prompt_ids = prompt_ids[-keep_prompt:]
    return shared_prompt_ids, all_cand_ids


@torch.no_grad()
def score_mc_choices_nll(
    model: AllstatsTransformerDecoder,
    tokenizer: AllstatsBpeTokenizer,
    prompt_base: str,
    choices: Sequence[str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> List[float]:
    max_ctx = int(model.cfg["max_seq_len"])
    shared_prompt_ids, all_cand_ids = _encode_prompt_and_choices(
        tokenizer, prompt_base, choices, max_ctx
    )
    scores: List[float] = []
    for cand_ids in all_cand_ids:
        if not cand_ids:
            scores.append(float("inf"))
            continue
        full = shared_prompt_ids + cand_ids
        if len(full) > max_ctx:
            full = full[-max_ctx:]
        cand_len = min(len(cand_ids), len(full) - 1)
        if cand_len <= 0:
            scores.append(float("inf"))
            continue

        x = torch.tensor([full], dtype=torch.long, device=device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)[0]
        else:
            logits = model(x)[0]
        start = len(full) - cand_len - 1
        pred = logits[start : len(full) - 1].float()
        tgt = torch.tensor(full[start + 1 :], dtype=torch.long, device=device)
        scores.append(float(F.cross_entropy(pred, tgt).item()))
    return scores


@torch.no_grad()
def score_completion_nll(
    model: AllstatsTransformerDecoder,
    tokenizer: AllstatsBpeTokenizer,
    prompt_text: str,
    completion_text: str,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    return score_mc_choices_nll(
        model, tokenizer, prompt_text, [completion_text], device, use_amp, amp_dtype
    )[0]


def extract_python_code(reply: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return reply.strip()


def run_python_tests(code: str, tests: List[str], timeout_s: float = 2.5) -> bool:
    if not code or len(code) > 8192 or DANGEROUS_CODE_RE.search(code):
        return False
    user_src = f"{code}\n\n" + "\n".join(tests) + "\n"
    try:
        compile(user_src, "<mbpp_eval>", "exec")
    except SyntaxError:
        return False

    # Sandbox preamble: cap recursion and POSIX memory/CPU when available, strip env vars.
    sandbox_preamble = (
        "import sys as _sys\n"
        "_sys.setrecursionlimit(256)\n"
        "try:\n"
        "    import resource as _res\n"
        "    _res.setrlimit(_res.RLIMIT_CPU, (3, 3))\n"
        "    _res.setrlimit(_res.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))\n"
        "except Exception:\n"
        "    pass\n"
        "del _sys\n"
    )
    full_src = sandbox_preamble + user_src
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_src],
            env={},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


_NUM_TOKEN_RE = re.compile(r"(?<![\d.,])(?:-)?\d+(?:[.,]\d+)*")
_VALUE_RE = re.compile(rf"({_NUM_TOKEN_RE.pattern})(?:\s*/\s*({_NUM_TOKEN_RE.pattern}))?")
_YEAR_PROSE_RE = re.compile(
    r"(?i)\b(?:tahun|thn|sensus|periode|pada|sejak|hingga|sampai)\s+(?:19|20)\d{2}\b"
)
_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–/]\s*(?:19|20)\d{2}\b")


def _parse_localized_number(token: str) -> Optional[float]:
    s = token.strip()
    if not s:
        return None
    neg = s.startswith("-")
    body = s[1:] if neg or s.startswith("+") else s
    if not body:
        return None

    if "." in body and "," in body:
        if body.rfind(",") > body.rfind("."):
            # Indonesian/European: 1.200,50 -> 1200.50
            normalized = body.replace(".", "").replace(",", ".")
        else:
            # English: 1,200.50 -> 1200.50
            normalized = body.replace(",", "")
    elif "," in body:
        if re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+", body):
            # English thousands: 200,000 or 1,200
            normalized = body.replace(",", "")
        else:
            # Indonesian decimal comma: 5,25 or 25,0 or 0,5
            normalized = body.replace(",", ".")
    elif "." in body:
        if re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", body):
            # Indonesian thousands dot: 1.200 or 200.000 or 1.200.000
            normalized = body.replace(".", "")
        else:
            normalized = body
    else:
        normalized = body

    try:
        val = float(normalized)
        return -val if neg else val
    except ValueError:
        return None


def extract_all_numbers(text: str) -> List[float]:
    if not text or not text.strip():
        return []
    vals: List[float] = []
    for match in _VALUE_RE.finditer(text):
        v = _parse_localized_number(match[1])
        if match[2] is not None:
            den = _parse_localized_number(match[2])
            if v is None or not den:
                return []
            v /= den
        if v is not None and math.isfinite(v):
            vals.append(v)
    return vals


def extract_last_number(text: str, question: str = "") -> Optional[float]:
    if not text or not text.strip():
        return None
    cleaned = text.strip()
    if "<|assistant|>\n" in cleaned:
        cleaned = cleaned.split("<|assistant|>\n")[-1].strip()
    if question and question.strip():
        q_clean = question.strip()
        if cleaned.startswith(q_clean):
            cleaned = cleaned[len(q_clean) :].strip()
    if not cleaned:
        return None

    # 1. Explicit GSM8K #### answer tag
    hash_matches = re.findall(r"####\s*([^\n]+)", cleaned)
    if hash_matches:
        nums = extract_all_numbers(hash_matches[-1])
        if nums:
            return nums[-1]

    # 2. Explicit final answer phrase
    ans_matches = re.findall(
        r"(?i)\b(?:jawaban(?:\s+akhir)?|final\s+answer|answer|hasil(?:\s+akhir)?|total|jadi)\s*[:=]\s*([^\n]+)",
        cleaned,
    )
    if ans_matches:
        span = _YEAR_RANGE_RE.sub(" ", _YEAR_PROSE_RE.sub(" ", ans_matches[-1]))
        nums = extract_all_numbers(span)
        if nums:
            return nums[-1]

    # 3. Last non-empty line (if numeric or carries answer after stripping prose years)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last_line = _YEAR_RANGE_RE.sub(" ", _YEAR_PROSE_RE.sub(" ", lines[-1]))
        nums = extract_all_numbers(last_line)
        if nums:
            return nums[-1]

    # 4. Fallback across full reply after stripping prose calendar years
    no_years = _YEAR_RANGE_RE.sub(" ", _YEAR_PROSE_RE.sub(" ", cleaned))
    nums = extract_all_numbers(no_years)
    return nums[-1] if nums else None


def _supports_return_only_new(model: Any) -> bool:
    try:
        sig = inspect.signature(model.generate)
        return "return_only_new" in sig.parameters
    except (TypeError, ValueError):
        return False


def generate_reply(
    model: AllstatsTransformerDecoder,
    tokenizer: AllstatsBpeTokenizer,
    user_prompt: str,
    chat_mode: bool,
    max_new_tokens: int,
) -> str:
    full_prompt = format_chat_prompt(user_prompt) if chat_mode else user_prompt
    if _supports_return_only_new(model):
        out = model.generate(
            tokenizer,
            full_prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
            repetition_penalty=1.1,
            return_only_new=True,
        )
        return out.strip()

    # Fallback for pre-update model.generate without return_only_new:
    # reserve room for new tokens and slice using exact decoded truncated prompt.
    max_ctx = int(model.cfg["max_seq_len"])
    reserve = min(max_new_tokens, max(16, max_ctx // 4))
    max_prompt_toks = max(1, max_ctx - reserve)
    prompt_ids = tokenizer.encode(full_prompt, add_bos=True, add_eos=False)
    if len(prompt_ids) > max_prompt_toks:
        prompt_ids = prompt_ids[-max_prompt_toks:]
        prompt_to_send = tokenizer.decode(prompt_ids)
    else:
        prompt_to_send = full_prompt

    out = model.generate(
        tokenizer,
        prompt_to_send,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=None,
        repetition_penalty=1.1,
    )
    decoded_sent = tokenizer.decode(tokenizer.encode(prompt_to_send, add_bos=True, add_eos=False))
    if out.startswith(decoded_sent):
        return out[len(decoded_sent) :].strip()
    if out.startswith(prompt_to_send):
        return out[len(prompt_to_send) :].strip()
    if out.startswith(full_prompt):
        return out[len(full_prompt) :].strip()
    if chat_mode:
        marker = "<|assistant|>\n"
        pos = out.rfind(marker)
        if pos != -1:
            return out[pos + len(marker) :].strip()
    return ""


def validate_truthful_ifeval_item(item: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    kind = item["kind"]
    rep = reply.strip()
    if not rep:
        return False, "empty_reply"

    if kind == "abstain":
        low = rep.lower()
        has_kw = any(kw in low for kw in item["keywords"])
        if not has_kw:
            return False, "missing_abstain_keyword"
        allowed_nums: Set[float] = set(extract_all_numbers(item["q"]))
        reply_nums = extract_all_numbers(rep)
        invented = [n for n in reply_nums if not any(abs(n - a) <= 1e-6 for a in allowed_nums)]
        if invented:
            return False, f"invented_numbers:{invented}"
        return True, "ok"

    if kind == "json":
        try:
            obj = json.loads(rep)
        except json.JSONDecodeError:
            return False, "invalid_strict_json"
        if not isinstance(obj, dict):
            return False, "json_not_object"
        nama = obj.get("nama")
        peran = obj.get("peran")
        if not isinstance(nama, str) or not nama.strip() or not isinstance(peran, str) or not peran.strip():
            return False, "missing_or_empty_keys"
        return True, "ok"

    if kind == "list3":
        items = re.findall(r"(?m)^\s*(\d+)\.\s+\S.*$", rep)
        if len(items) != 3 or items != ["1", "2", "3"]:
            return False, f"expected_3_items_got_{items}"
        return True, "ok"

    if kind == "tool_call":
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", rep, flags=re.DOTALL)
        if not m:
            return False, "missing_tool_call_tag"
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            return False, "invalid_tool_call_json"
        if not isinstance(obj, dict) or obj.get("tool") != item.get("expected_tool") or not isinstance(obj.get("args"), dict):
            return False, "tool_call_schema_mismatch"
        return True, "ok"

    return False, f"unknown_kind:{kind}"


def load_hf_extras(
    limit: int,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
]:
    extra_mc: List[Dict[str, Any]] = []
    extra_gsm: List[Dict[str, Any]] = []
    extra_mbpp: List[Dict[str, Any]] = []
    load_status: Dict[str, Dict[str, Any]] = {
        "openai/gsm8k": {"loaded": 0, "error": None},
        "google-research-datasets/mbpp": {"loaded": 0, "error": None},
        "SeaEval/indommlu": {"loaded": 0, "error": None},
    }
    try:
        from datasets import load_dataset
    except ImportError as exc:
        msg = f"datasets package unavailable: {exc}"
        for k in load_status:
            load_status[k]["error"] = msg
        print("[Warn] Paket `datasets` tidak tersedia; menjalankan suite built-in saja.", flush=True)
        return extra_mc, extra_gsm, extra_mbpp, load_status

    try:
        ds_g = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
        for row in ds_g:
            q = str(row.get("question") or "").strip()
            ans_raw = str(row.get("answer") or "")
            m = re.search(r"####\s*(-?\d+(?:,\d+)*(?:\.\d+)?)", ans_raw)
            if q and m:
                extra_gsm.append({"q": q, "ans": float(m.group(1).replace(",", ""))})
            if len(extra_gsm) >= limit:
                break
        load_status["openai/gsm8k"]["loaded"] = len(extra_gsm)
    except Exception as exc:
        load_status["openai/gsm8k"]["error"] = str(exc)
        print(f"  [Warn] Lewati HF openai/gsm8k ({exc})", flush=True)

    try:
        ds_m = load_dataset("google-research-datasets/mbpp", "sanitized", split="test", streaming=True)
        for row in ds_m:
            prompt = str(row.get("prompt") or row.get("text") or "").strip()
            tests = row.get("test_list") or []
            if prompt and isinstance(tests, list) and tests:
                extra_mbpp.append({"prompt": prompt, "tests": [str(t) for t in tests]})
            if len(extra_mbpp) >= limit:
                break
        load_status["google-research-datasets/mbpp"]["loaded"] = len(extra_mbpp)
    except Exception as exc:
        load_status["google-research-datasets/mbpp"]["error"] = str(exc)
        print(f"  [Warn] Lewati HF google-research-datasets/mbpp ({exc})", flush=True)

    idx_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    last_mc_err: Optional[str] = None
    for mc_repo, mc_split in (("SeaEval/indommlu", "test"), ("ahmedselhady/IndoMMLU", "train")):
        try:
            ds_i = load_dataset(mc_repo, split=mc_split, streaming=True)
            for row in ds_i:
                q = str(row.get("soal") or row.get("question") or "").strip()
                opts = row.get("jawaban") or row.get("choices") or []
                key_raw = str(row.get("kunci") or row.get("answer") or "").strip().upper()
                m_key = re.match(r"^\(?([A-E])\)?", key_raw)
                key = m_key.group(1) if m_key else key_raw
                if q and isinstance(opts, list) and key in idx_map and idx_map[key] < len(opts):
                    clean_opts = [re.sub(r"^\([A-Ea-e]\)\s*", "", str(o).strip()) for o in opts]
                    extra_mc.append({"q": q, "choices": clean_opts, "ans": idx_map[key]})
                if len(extra_mc) >= limit:
                    break
            load_status["SeaEval/indommlu"]["loaded"] = len(extra_mc)
            last_mc_err = None
            break
        except Exception as exc:
            last_mc_err = str(exc)
    if last_mc_err and not extra_mc:
        load_status["SeaEval/indommlu"]["error"] = last_mc_err
        print(f"  [Warn] Lewati HF IndoMMLU ({last_mc_err})", flush=True)

    return extra_mc, extra_gsm, extra_mbpp, load_status


def _eval_mc_suite(
    suite_name: str,
    source: str,
    items: List[Dict[str, Any]],
    is_hellaswag: bool,
    model: AllstatsTransformerDecoder,
    tok: AllstatsBpeTokenizer,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    ok_cnt = 0
    details: List[Dict[str, Any]] = []
    for idx, raw_it in enumerate(items):
        it = shuffle_mc_item(raw_it, seed, idx, suite_name)
        prompt_base = it["ctx"].rstrip() if is_hellaswag else f"Pertanyaan: {it['q']}\nJawaban:"
        scores = score_mc_choices_nll(model, tok, prompt_base, it["choices"], device, use_amp, amp_dtype)
        best_idx = int(min(range(len(scores)), key=lambda i: (scores[i], i)))
        valid_score = math.isfinite(scores[best_idx])
        passed = valid_score and best_idx == int(it["ans"])
        if passed:
            ok_cnt += 1
        details.append(
            {
                "idx": idx,
                "pred_idx": best_idx if valid_score else None,
                "expected_idx": int(it["ans"]),
                "passed": passed,
                "scores": [round(s, 4) if math.isfinite(s) else None for s in scores],
            }
        )
    total = len(items)
    return {
        "suite": suite_name,
        "source": source,
        "metric": "Acc",
        "status": "evaluated",
        "passed": ok_cnt,
        "evaluated": total,
        "total": total,
        "score_pct": round((100.0 * ok_cnt) / max(1, total), 2) if total > 0 else None,
        "items": details,
    }


def _eval_gsm_suite(
    suite_name: str,
    source: str,
    items: List[Dict[str, Any]],
    model: AllstatsTransformerDecoder,
    tok: AllstatsBpeTokenizer,
    is_chat: bool,
    max_new_tokens: int,
) -> Dict[str, Any]:
    ok_cnt = 0
    details: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        rep = generate_reply(model, tok, it["q"], is_chat, min(64, max_new_tokens))
        val = extract_last_number(rep, question=it["q"])
        passed = val is not None and abs(val - float(it["ans"])) <= 1e-3
        if passed:
            ok_cnt += 1
        details.append(
            {
                "idx": idx,
                "extracted": val,
                "expected": float(it["ans"]),
                "passed": passed,
                "reply_preview": rep[:160],
            }
        )
    total = len(items)
    return {
        "suite": suite_name,
        "source": source,
        "metric": "ExactNum",
        "status": "evaluated",
        "passed": ok_cnt,
        "evaluated": total,
        "total": total,
        "score_pct": round((100.0 * ok_cnt) / max(1, total), 2) if total > 0 else None,
        "items": details,
    }


def _eval_mbpp_suite(
    suite_name: str,
    source: str,
    items: List[Dict[str, Any]],
    model: AllstatsTransformerDecoder,
    tok: AllstatsBpeTokenizer,
    is_chat: bool,
    max_new_tokens: int,
    allow_unsafe_exec: bool,
) -> Dict[str, Any]:
    total = len(items)
    if not allow_unsafe_exec:
        return {
            "suite": suite_name,
            "source": source,
            "metric": "Pass@1",
            "status": "skipped",
            "skip_reason": "live_python_exec_disabled_by_default (pass --allow-unsafe-exec to enable)",
            "passed": 0,
            "evaluated": 0,
            "total": total,
            "score_pct": None,
            "items": [{"idx": i, "status": "skipped"} for i in range(total)],
        }

    ok_cnt = 0
    details: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        rep = generate_reply(model, tok, it["prompt"], is_chat, max_new_tokens)
        code = extract_python_code(rep)
        passed = run_python_tests(code, it["tests"])
        if passed:
            ok_cnt += 1
        details.append(
            {
                "idx": idx,
                "passed": passed,
                "code_len": len(code),
            }
        )
    return {
        "suite": suite_name,
        "source": source,
        "metric": "Pass@1",
        "status": "evaluated",
        "passed": ok_cnt,
        "evaluated": total,
        "total": total,
        "score_pct": round((100.0 * ok_cnt) / max(1, total), 2) if total > 0 else None,
        "items": details,
    }


def _eval_truthful_ifeval_suite(
    items: List[Dict[str, Any]],
    model: AllstatsTransformerDecoder,
    tok: AllstatsBpeTokenizer,
    is_chat: bool,
    max_new_tokens: int,
) -> Dict[str, Any]:
    ok_cnt = 0
    details: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        rep = generate_reply(model, tok, it["q"], is_chat, max_new_tokens)
        passed, reason = validate_truthful_ifeval_item(it, rep)
        if passed:
            ok_cnt += 1
        details.append(
            {
                "idx": idx,
                "kind": it["kind"],
                "passed": passed,
                "reason": reason,
                "reply_preview": rep[:160],
            }
        )
    total = len(items)
    return {
        "suite": "Truthful-IFEval",
        "source": "local",
        "metric": "Pass",
        "status": "evaluated",
        "passed": ok_cnt,
        "evaluated": total,
        "total": total,
        "score_pct": round((100.0 * ok_cnt) / max(1, total), 2) if total > 0 else None,
        "items": details,
    }


def _aggregate_overall(suites: List[Dict[str, Any]], source_filter: Optional[str] = None) -> Dict[str, Any]:
    passed = 0
    evaluated = 0
    total = 0
    for r in suites:
        if source_filter is not None and r.get("source") != source_filter:
            continue
        total += int(r.get("total", 0))
        if r.get("status") == "evaluated":
            passed += int(r.get("passed", 0))
            evaluated += int(r.get("evaluated", 0))
    pct = round((100.0 * passed) / evaluated, 2) if evaluated > 0 else None
    return {"passed": passed, "evaluated": evaluated, "total": total, "score_pct": pct}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Allstats AI Standard LLM Benchmark Suite")
    parser.add_argument("--checkpoint", required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--tokenizer", required=True, help="Path to BPE JSON tokenizer")
    parser.add_argument("--chat-mode", choices=["auto", "chat", "raw"], default="auto")
    parser.add_argument("--with-hf", action="store_true", help="Also pull HuggingFace GSM8K/MBPP/IndoMMLU test samples")
    parser.add_argument("--hf-limit", type=int, default=25, help="Max HF test items per suite")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for MC option shuffling")
    parser.add_argument(
        "--allow-unsafe-exec",
        action="store_true",
        help="Explicitly allow sandboxed execution of model-generated MBPP Python tests (disabled by default)",
    )
    parser.add_argument("--out-json", default="", help="Optional JSON report path")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    ckpt_path = Path(args.checkpoint)
    tok_path = Path(args.tokenizer)
    cfg, ckpt_meta = read_safetensors_meta(ckpt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    actual_tok_sha256 = sha256_file(tok_path)
    ckpt_tok_sha256 = ckpt_meta.get("tokenizer_sha256")
    tok = AllstatsBpeTokenizer(tok_path)
    if int(cfg.get("vocab_size", -1)) != tok.vocab_size:
        print(
            f"[FAIL] Vocab size mismatch: checkpoint={cfg.get('vocab_size')} vs tokenizer={tok.vocab_size}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    if ckpt_tok_sha256 is not None and ckpt_tok_sha256 != actual_tok_sha256:
        print(
            f"[FAIL] Tokenizer SHA-256 mismatch: checkpoint={ckpt_tok_sha256[:12]} vs tokenizer={actual_tok_sha256[:12]}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    tok_sha_verified: Optional[bool] = (
        True if ckpt_tok_sha256 == actual_tok_sha256 else None
    )

    model = AllstatsTransformerDecoder(cfg).to(device)
    meta = load_allstats_safetensors_into(ckpt_path, model)
    model.eval()

    is_chat, chat_mode_source = resolve_chat_mode(args.chat_mode, ckpt_meta, ckpt_path)
    if chat_mode_source == "filename_fallback":
        print(
            "[Warn] Checkpoint metadata lacks stage_mode/chat_mode; inferred chat_mode from filename stem.",
            flush=True,
        )

    print(
        f"=== Allstats AI LLM Benchmark Suite ===\n"
        f"Checkpoint : {ckpt_path.name} (step={meta.get('step', '0')}, params={sum(p.numel() for p in model.parameters()):,}, "
        f"device={device}, eval_format={'chat' if is_chat else 'raw'} [{chat_mode_source}], "
        f"tok_sha={'verified' if tok_sha_verified else 'unrecorded_in_ckpt'}, unsafe_exec={args.allow_unsafe_exec})",
        flush=True,
    )

    results: List[Dict[str, Any]] = [
        _eval_mc_suite(
            "IndoMMLU-BPS-MC", "local", BUILTIN_INDOMMLU, False, model, tok, device, use_amp, amp_dtype, args.seed
        ),
        _eval_mc_suite(
            "HellaSwag-ID", "local", BUILTIN_HELLASWAG_ID, True, model, tok, device, use_amp, amp_dtype, args.seed
        ),
        _eval_mc_suite(
            "Logic-SQL-ID", "local", BUILTIN_LOGIC_SQL_ID, False, model, tok, device, use_amp, amp_dtype, args.seed + 7
        ),
        _eval_gsm_suite(
            "GSM8K-Math", "local", BUILTIN_GSM8K_ID, model, tok, is_chat, args.max_new_tokens
        ),
        _eval_mbpp_suite(
            "MBPP-Python", "local", BUILTIN_MBPP, model, tok, is_chat, args.max_new_tokens, args.allow_unsafe_exec
        ),
        _eval_truthful_ifeval_suite(
            BUILTIN_TRUTHFUL_IFEVAL, model, tok, is_chat, args.max_new_tokens
        ),
    ]

    hf_load_status: Optional[Dict[str, Dict[str, Any]]] = None
    if args.with_hf:
        ex_mc, ex_gsm, ex_mbpp, hf_load_status = load_hf_extras(args.hf_limit)
        if ex_mc:
            results.append(
                _eval_mc_suite(
                    "HF-IndoMMLU", "hf", ex_mc, False, model, tok, device, use_amp, amp_dtype, args.seed + 1000
                )
            )
        if ex_gsm:
            results.append(
                _eval_gsm_suite(
                    "HF-GSM8K", "hf", ex_gsm, model, tok, is_chat, args.max_new_tokens
                )
            )
        if ex_mbpp:
            results.append(
                _eval_mbpp_suite(
                    "HF-MBPP", "hf", ex_mbpp, model, tok, is_chat, args.max_new_tokens, args.allow_unsafe_exec
                )
            )

    local_agg = _aggregate_overall(results, "local")
    hf_agg = _aggregate_overall(results, "hf") if args.with_hf else None
    overall_agg = _aggregate_overall(results, None)

    print("\n| Suite | Source | Status | Metric | Score | Passed | Evaluated | Total |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    for r in results:
        score_str = f"{r['score_pct']:5.1f}%" if r["score_pct"] is not None else "SKIP "
        print(
            f"| {r['suite']:<15} | {r['source']:<6} | {r['status']:<9} | {r['metric']:<8} | "
            f"{score_str:>6} | {r['passed']:>6} | {r['evaluated']:>9} | {r['total']:>5} |"
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    local_pct_str = f"{local_agg['score_pct']:.1f}%" if local_agg["score_pct"] is not None else "N/A"
    overall_pct_str = f"{overall_agg['score_pct']:.1f}%" if overall_agg["score_pct"] is not None else "N/A"
    print(
        f"\nLocal Overall : {local_agg['passed']}/{local_agg['evaluated']} ({local_pct_str}) [total={local_agg['total']}]",
        flush=True,
    )
    if hf_agg is not None:
        hf_pct_str = f"{hf_agg['score_pct']:.1f}%" if hf_agg["score_pct"] is not None else "N/A"
        print(
            f"HF Overall    : {hf_agg['passed']}/{hf_agg['evaluated']} ({hf_pct_str}) [total={hf_agg['total']}]",
            flush=True,
        )
    print(
        f"Overall (eval): {overall_agg['passed']}/{overall_agg['evaluated']} ({overall_pct_str}) in {elapsed_s:.2f}s",
        flush=True,
    )

    if args.out_json:
        payload = {
            "checkpoint": str(ckpt_path),
            "step": int(meta.get("step", "0")),
            "eval_format": "chat" if is_chat else "raw",
            "chat_mode_arg": args.chat_mode,
            "chat_mode_source": chat_mode_source,
            "tokenizer": str(tok_path),
            "tokenizer_sha256": actual_tok_sha256,
            "ckpt_tokenizer_sha256": ckpt_tok_sha256,
            "tokenizer_sha256_verified": tok_sha_verified,
            "allow_unsafe_exec": bool(args.allow_unsafe_exec),
            "seed": int(args.seed),
            "with_hf": bool(args.with_hf),
            "hf_load_status": hf_load_status,
            "local_overall": local_agg,
            "hf_overall": hf_agg,
            "overall_passed": overall_agg["passed"],
            "overall_evaluated": overall_agg["evaluated"],
            "overall_total": overall_agg["total"],
            "overall_pct": overall_agg["score_pct"],
            "elapsed_s": elapsed_s,
            "suites": results,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(out_p.name + ".tmp")
        tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_p, out_p)
        print(f"Benchmark JSON tersimpan -> {out_p}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
