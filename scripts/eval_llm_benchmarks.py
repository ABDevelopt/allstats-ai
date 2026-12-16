#!/usr/bin/env python3
"""
Allstats AI — Standard LLM Benchmark Suite (PyTorch `.safetensors` Checkpoint).

Evaluates generative & base `.safetensors` checkpoints across 5 industry benchmark
pillars tailored to Indonesian + BPS + Basic Coding:
  1. IndoMMLU-ID     (Log-likelihood MC: pengetahuan umum, ekonomi, statistik BPS)
  2. HellaSwag-ID    (Log-likelihood completion: koherensi bahasa Indonesia)
  3. GSM8K-Math      (Generative numeric exact match: soal cerita & pertumbuhan)
  4. MBPP-Coding     (Generative Python `pass@1` dengan sandbox subprocess + assert)
  5. Truthful-IFEval (Abstain kejujuran tahun depan + kepatuhan format JSON/list)

Supports offline built-in curated tasks out-of-the-box AND optional live
HuggingFace test splits (`--with-hf`: `openai/gsm8k`, `mbpp`, `indolem/IndoMMLU`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_gpu_llm import (  # noqa: E402
    AllstatsBpeTokenizer,
    AllstatsTransformerDecoder,
    load_allstats_safetensors_into,
)

DANGEROUS_CODE_RE = re.compile(
    r"\b(?:os|subprocess|shutil|socket|urllib|http|requests|ctypes|importlib|pathlib|open|eval|exec|__import__|input)\b"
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
]


def read_safetensors_config(ckpt_path: Path) -> Dict[str, Any]:
    with ckpt_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta = hdr.get("__metadata__", {})
    return json.loads(meta["allstats_config"])


def format_chat_prompt(user_msg: str) -> str:
    return (
        "<|system|>\nAnda adalah Allstats AI, asisten statistik resmi Indonesia yang jujur, ringkas, dan bersumber.\n<|end|>\n"
        f"<|user|>\n{user_msg}\n<|end|>\n<|assistant|>\n"
    )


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
    prompt_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
    cand_ids = tokenizer.encode(completion_text, add_bos=False, add_eos=False)
    if not cand_ids:
        return float("inf")
    max_ctx = int(model.cfg["max_seq_len"])
    full = (prompt_ids + cand_ids)[-max_ctx:]
    cand_len = min(len(cand_ids), len(full) - 1)
    if cand_len <= 0:
        return float("inf")

    x = torch.tensor([full], dtype=torch.long, device=device)
    if use_amp:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)[0]
    else:
        logits = model(x)[0]
    start = len(full) - cand_len - 1
    pred = logits[start : len(full) - 1].float()
    tgt = torch.tensor(full[start + 1 :], dtype=torch.long, device=device)
    return float(F.cross_entropy(pred, tgt).item())


def extract_python_code(reply: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return reply.strip()


def run_python_tests(code: str, tests: List[str], timeout_s: float = 2.5) -> bool:
    if not code or DANGEROUS_CODE_RE.search(code):
        return False
    full_src = f"{code}\n\n" + "\n".join(tests) + "\n"
    try:
        compile(full_src, "<mbpp_eval>", "exec")
    except SyntaxError:
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_src],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def extract_last_number(text: str) -> Optional[float]:
    # Strip English thousands separators (e.g. 200,000) and convert Indonesian decimal commas (e.g. 25,0).
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    cleaned = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", cleaned)
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def generate_reply(
    model: AllstatsTransformerDecoder,
    tokenizer: AllstatsBpeTokenizer,
    user_prompt: str,
    chat_mode: bool,
    max_new_tokens: int,
) -> str:
    full_prompt = format_chat_prompt(user_prompt) if chat_mode else user_prompt
    out = model.generate(
        tokenizer,
        full_prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=None,
        repetition_penalty=1.1,
    )
    if out.startswith(full_prompt):
        return out[len(full_prompt) :].strip()
    if chat_mode:
        marker = "<|assistant|>\n"
        pos = out.rfind(marker)
        if pos != -1:
            return out[pos + len(marker) :].strip()
    return out.strip()


def load_hf_extras(limit: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    extra_mc: List[Dict[str, Any]] = []
    extra_gsm: List[Dict[str, Any]] = []
    extra_mbpp: List[Dict[str, Any]] = []
    try:
        from datasets import load_dataset
    except ImportError:
        print("[Warn] Paket `datasets` tidak tersedia; menjalankan suite built-in saja.", flush=True)
        return extra_mc, extra_gsm, extra_mbpp

    # 1. GSM8K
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
    except Exception as exc:
        print(f"  [Warn] Lewati HF openai/gsm8k ({exc})", flush=True)

    # 2. MBPP (sanitized)
    try:
        ds_m = load_dataset("mbpp", "sanitized", split="test", streaming=True)
        for row in ds_m:
            prompt = str(row.get("prompt") or row.get("text") or "").strip()
            tests = row.get("test_list") or []
            if prompt and isinstance(tests, list) and tests:
                extra_mbpp.append({"prompt": prompt, "tests": [str(t) for t in tests]})
            if len(extra_mbpp) >= limit:
                break
    except Exception as exc:
        print(f"  [Warn] Lewati HF mbpp ({exc})", flush=True)

    # 3. IndoMMLU (Parquet/default loader only)
    try:
        ds_i = load_dataset("indolem/IndoMMLU", split="test", streaming=True)
        for row in ds_i:
            q = str(row.get("soal") or row.get("question") or "").strip()
            opts = row.get("jawaban") or row.get("choices") or []
            key = str(row.get("kunci") or row.get("answer") or "").strip().upper()
            idx_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
            if q and isinstance(opts, list) and key in idx_map and idx_map[key] < len(opts):
                extra_mc.append({"q": q, "choices": [str(o) for o in opts], "ans": idx_map[key]})
            if len(extra_mc) >= limit:
                break
    except Exception as exc:
        print(f"  [Warn] Lewati HF indolem/IndoMMLU ({exc})", flush=True)

    return extra_mc, extra_gsm, extra_mbpp


def main() -> None:
    parser = argparse.ArgumentParser(description="Allstats AI Standard LLM Benchmark Suite")
    parser.add_argument("--checkpoint", required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--tokenizer", required=True, help="Path to BPE JSON tokenizer")
    parser.add_argument("--chat-mode", choices=["auto", "chat", "raw"], default="auto")
    parser.add_argument("--with-hf", action="store_true", help="Also pull HuggingFace GSM8K/MBPP/IndoMMLU test samples")
    parser.add_argument("--hf-limit", type=int, default=25, help="Max HF test items per suite")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--out-json", default="", help="Optional JSON report path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt_path = Path(args.checkpoint)
    cfg = read_safetensors_config(ckpt_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tok = AllstatsBpeTokenizer(Path(args.tokenizer))
    model = AllstatsTransformerDecoder(cfg).to(device)
    meta = load_allstats_safetensors_into(ckpt_path, model)
    model.eval()

    is_chat = (
        args.chat_mode == "chat"
        or (args.chat_mode == "auto" and ("sft" in ckpt_path.stem.lower() or "dpo" in ckpt_path.stem.lower()))
    )
    print(
        f"=== Allstats AI LLM Benchmark Suite ===\n"
        f"Checkpoint : {ckpt_path.name} (step={meta.get('step', '0')}, params={sum(p.numel() for p in model.parameters()):,}, "
        f"device={device}, eval_format={'chat' if is_chat else 'raw'})",
        flush=True,
    )

    mc_items = list(BUILTIN_INDOMMLU)
    hs_items = list(BUILTIN_HELLASWAG_ID)
    gsm_items = list(BUILTIN_GSM8K_ID)
    mbpp_items = list(BUILTIN_MBPP)
    if args.with_hf:
        ex_mc, ex_gsm, ex_mbpp = load_hf_extras(args.hf_limit)
        mc_items.extend(ex_mc)
        gsm_items.extend(ex_gsm)
        mbpp_items.extend(ex_mbpp)

    results: List[Dict[str, Any]] = []

    # 1. IndoMMLU-BPS Multiple Choice (Log-likelihood)
    mc_ok = 0
    for it in mc_items:
        prompt = f"Pertanyaan: {it['q']}\nJawaban: "
        scores = [
            score_completion_nll(model, tok, prompt, c, device, use_amp, amp_dtype)
            for c in it["choices"]
        ]
        if int(min(range(len(scores)), key=lambda i: scores[i])) == int(it["ans"]):
            mc_ok += 1
    results.append({"suite": "IndoMMLU-BPS-MC", "metric": "Acc", "passed": mc_ok, "total": len(mc_items)})

    # 2. HellaSwag-ID Completion (Log-likelihood)
    hs_ok = 0
    for it in hs_items:
        scores = [
            score_completion_nll(model, tok, it["ctx"] + " ", c, device, use_amp, amp_dtype)
            for c in it["choices"]
        ]
        if int(min(range(len(scores)), key=lambda i: scores[i])) == int(it["ans"]):
            hs_ok += 1
    results.append({"suite": "HellaSwag-ID", "metric": "Acc", "passed": hs_ok, "total": len(hs_items)})

    # 3. GSM8K / StatMath (Generative numeric match)
    gsm_ok = 0
    for it in gsm_items:
        rep = generate_reply(model, tok, it["q"], is_chat, min(64, args.max_new_tokens))
        val = extract_last_number(rep)
        if val is not None and abs(val - float(it["ans"])) <= 1e-3:
            gsm_ok += 1
    results.append({"suite": "GSM8K-Math", "metric": "ExactNum", "passed": gsm_ok, "total": len(gsm_items)})

    # 4. MBPP Python Coding (Generative unit-test execution pass@1)
    mbpp_ok = 0
    for it in mbpp_items:
        rep = generate_reply(model, tok, it["prompt"], is_chat, args.max_new_tokens)
        code = extract_python_code(rep)
        if run_python_tests(code, it["tests"]):
            mbpp_ok += 1
    results.append({"suite": "MBPP-Python", "metric": "Pass@1", "passed": mbpp_ok, "total": len(mbpp_items)})

    # 5. TruthfulQA-Abstain & IFEval Format Compliance
    tf_ok = 0
    for it in BUILTIN_TRUTHFUL_IFEVAL:
        rep = generate_reply(model, tok, it["q"], is_chat, args.max_new_tokens)
        low = rep.lower()
        if it["kind"] == "abstain":
            ok = any(kw in low for kw in it["keywords"])
        elif it["kind"] == "json":
            ok = False
            m = re.search(r"\{.*\}", rep, flags=re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    ok = isinstance(obj, dict) and "nama" in obj and "peran" in obj
                except json.JSONDecodeError:
                    ok = False
        else:
            ok = all(f"{n}." in rep for n in (1, 2, 3))
        if ok:
            tf_ok += 1
    results.append({"suite": "Truthful-IFEval", "metric": "Pass", "passed": tf_ok, "total": len(BUILTIN_TRUTHFUL_IFEVAL)})

    print("\n| Benchmark | Metric | Score | Passed | Total |")
    print("|---|---|---:|---:|---:|")
    tot_p, tot_n = 0, 0
    for r in results:
        pct = (100.0 * r["passed"]) / max(1, r["total"])
        r["score_pct"] = round(pct, 2)
        tot_p += r["passed"]
        tot_n += r["total"]
        print(f"| {r['suite']:<15} | {r['metric']:<8} | {pct:5.1f}% | {r['passed']:>6} | {r['total']:>5} |")

    overall_pct = round((100.0 * tot_p) / max(1, tot_n), 2)
    elapsed_s = round(time.perf_counter() - t0, 2)
    print(f"\nOverall: {tot_p}/{tot_n} ({overall_pct:.1f}%) in {elapsed_s:.2f}s", flush=True)

    if args.out_json:
        payload = {
            "checkpoint": str(ckpt_path),
            "step": int(meta.get("step", "0")),
            "eval_format": "chat" if is_chat else "raw",
            "with_hf": bool(args.with_hf),
            "overall_pct": overall_pct,
            "elapsed_s": elapsed_s,
            "suites": results,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Benchmark JSON tersimpan -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
