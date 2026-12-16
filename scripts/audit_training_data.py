#!/usr/bin/env python3
"""
Allstats AI — Data Quality Audit for Pre-training Binary Streams & SFT JSONL.

Evaluates:
1. Pre-training `.bin` (`uint16`/`uint32` memmap): special token rates, chars/token
   fertility, garbage/replacement chars, domain mix (BPS / Code / Prose),
   sampled train-vs-val 16-token n-gram overlap, PII scan, and redacted samples.
2. SFT `.jsonl`: schema validity, duplicate prompts, token length percentiles,
   truncation/EOS-loss rate at `--seq-len`, source mix, and PII scan.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_gpu_llm import (  # noqa: E402
    BPE_BOS_ID,
    BPE_EOS_ID,
    BPE_PAD_ID,
    BPE_UNK_ID,
    AllstatsBpeTokenizer,
)

RE_NIK_16 = re.compile(r"(?<!\d)\d{16}(?!\d)")
RE_PHONE_ID = re.compile(r"(?<!\d)(?:\+62|62|0)8[1-9]\d{7,10}(?!\d)")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
RE_CODE_HINT = re.compile(
    r"\b(?:def |class |import |from |return |SELECT |FROM |WHERE |fn |let |const |function )\b|```"
)
RE_BPS_HINT = re.compile(
    r"\b(?:bps|badan pusat statistik|kbli|kbji|sdsn|msind|sirusa|inflasi|pdrb|tpt|ipm|kemiskinan)\b",
    re.IGNORECASE,
)


def mask_pii(text: str) -> str:
    text = RE_NIK_16.sub("[REDACTED_16DIGIT]", text)
    text = RE_PHONE_ID.sub("[REDACTED_PHONE]", text)
    text = RE_EMAIL.sub("[REDACTED_EMAIL]", text)
    return text


def count_pii_hits(text: str) -> Dict[str, int]:
    emails = [e for e in RE_EMAIL.findall(text) if not e.lower().endswith("bps.go.id")]
    return {
        "digits_16": len(RE_NIK_16.findall(text)),
        "phone_id": len(RE_PHONE_ID.findall(text)),
        "personal_email": len(emails),
    }


def percentile(sorted_vals: List[int], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def audit_binary_stream(
    train_bin: Path,
    val_bin: Optional[Path],
    tokenizer: AllstatsBpeTokenizer,
    n_samples: int,
    sample_len: int,
    seed: int,
    show_samples: int,
) -> Dict[str, Any]:
    np_dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    train_mm = np.memmap(train_bin, dtype=np_dtype, mode="r")
    n_train = len(train_mm)
    if n_train < sample_len + 1:
        raise ValueError(f"train_bin terlalu kecil ({n_train} tokens < {sample_len})")

    state_meta: Dict[str, Any] = {}
    state_path = train_bin.with_suffix(".state.json")
    if state_path.exists():
        state_meta = json.loads(state_path.read_text(encoding="utf-8"))

    rng = random.Random(seed)
    total_toks = 0
    total_chars = 0
    special_counts = Counter()
    domain_counts = Counter()
    pii_totals = Counter()
    replacement_chars = 0
    control_chars = 0
    empty_slices = 0
    train_ngrams: set[bytes] = set()
    previews: List[Dict[str, str]] = []

    max_st = n_train - sample_len - 1
    for s_idx in range(n_samples):
        st = rng.randint(0, max_st)
        raw_ids = train_mm[st : st + sample_len].tolist()
        total_toks += len(raw_ids)

        for tid in raw_ids:
            if tid in (BPE_PAD_ID, BPE_UNK_ID, BPE_BOS_ID, BPE_EOS_ID):
                special_counts[tid] += 1

        # Hash 16-token slices for leakage check against val_bin
        for j in range(0, len(raw_ids) - 16 + 1, 16):
            sig = hashlib.blake2b(train_mm[st + j : st + j + 16].tobytes(), digest_size=8).digest()
            train_ngrams.add(sig)

        decoded = tokenizer.decode(raw_ids)
        if not decoded.strip():
            empty_slices += 1
            continue

        total_chars += len(decoded)
        replacement_chars += decoded.count("\ufffd")
        control_chars += sum(1 for c in decoded if ord(c) < 32 and c not in "\n\r\t")

        hits = count_pii_hits(decoded)
        for k, v in hits.items():
            pii_totals[k] += v

        has_code = bool(RE_CODE_HINT.search(decoded))
        has_bps = bool(RE_BPS_HINT.search(decoded))
        if has_code and not has_bps:
            kind = "code"
        elif has_bps and not has_code:
            kind = "bps_id"
        elif has_code and has_bps:
            kind = "code_and_bps"
        else:
            kind = "prose_general"
        domain_counts[kind] += 1

        if s_idx < show_samples:
            snippet = mask_pii(decoded[:220]).replace("\n", "\\n")
            previews.append({"kind": kind, "snippet": snippet})

    val_overlap_pct = 0.0
    n_val = 0
    val_checked = 0
    if val_bin is not None and val_bin.exists():
        val_mm = np.memmap(val_bin, dtype=np_dtype, mode="r")
        n_val = len(val_mm)
        if n_val >= sample_len + 1:
            v_hits = 0
            v_max = n_val - sample_len - 1
            for _ in range(min(200, n_samples)):
                vst = rng.randint(0, v_max)
                for j in range(0, sample_len - 16 + 1, 32):
                    val_checked += 1
                    sig = hashlib.blake2b(val_mm[vst + j : vst + j + 16].tobytes(), digest_size=8).digest()
                    if sig in train_ngrams:
                        v_hits += 1
            val_overlap_pct = (100.0 * v_hits) / max(1, val_checked)

    chars_per_tok = total_chars / max(1, total_toks)
    unk_pct = (100.0 * special_counts[BPE_UNK_ID]) / max(1, total_toks)
    repl_pct = (100.0 * replacement_chars) / max(1, total_chars)
    ctrl_pct = (100.0 * control_chars) / max(1, total_chars)

    return {
        "train_tokens_total": n_train,
        "train_bin_gb": round(train_bin.stat().st_size / (1024**3), 3),
        "val_tokens_total": n_val,
        "state_meta": {
            "code_tokens_written": state_meta.get("code_tokens_written"),
            "bps_docs_interleaved": state_meta.get("bps_docs_interleaved"),
            "completed": state_meta.get("completed"),
        },
        "sampled_windows": n_samples,
        "sampled_tokens": total_toks,
        "chars_per_token": round(chars_per_tok, 2),
        "unk_pct": round(unk_pct, 4),
        "eos_pct": round((100.0 * special_counts[BPE_EOS_ID]) / max(1, total_toks), 3),
        "replacement_char_pct": round(repl_pct, 4),
        "control_char_pct": round(ctrl_pct, 4),
        "empty_slices": empty_slices,
        "domain_mix": dict(domain_counts),
        "val_16gram_overlap_pct": round(val_overlap_pct, 3),
        "pii_hits": dict(pii_totals),
        "previews": previews,
    }


def audit_sft_jsonl(
    sft_path: Path,
    tokenizer: AllstatsBpeTokenizer,
    seq_len: int,
    max_rows: int,
    seed: int,
) -> Dict[str, Any]:
    total_lines = 0
    valid_schema = 0
    invalid_schema = 0
    dup_user_prompts = 0
    empty_assistant = 0
    truncated_rows = 0
    eos_lost_rows = 0
    code_fence_rows = 0
    pii_totals = Counter()
    source_counts = Counter()
    tok_lens: List[int] = []
    seen_prompts: set[str] = set()

    rng = random.Random(seed)
    all_lines: List[str] = []
    with sft_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                total_lines += 1
                if len(all_lines) < max_rows:
                    all_lines.append(s)
                else:
                    # Reservoir sampling so large SFT files are audited uniformly across all sources.
                    r = rng.randint(0, total_lines - 1)
                    if r < max_rows:
                        all_lines[r] = s

    for s in all_lines:
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            invalid_schema += 1
            continue

        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2 or not all(isinstance(m, dict) for m in msgs):
            invalid_schema += 1
            continue

        valid_schema += 1
        user_txt = ""
        asst_txt = ""
        all_turns: List[str] = []
        asst_turns: List[str] = []
        total_tok = 2  # BOS + trailing EOS
        for m in msgs:
            role = str(m.get("role", "")).lower()
            content = str(m.get("content", "")).strip()
            all_turns.append(content)
            if role == "user":
                user_txt = content
            elif role == "assistant":
                asst_txt = content
                asst_turns.append(content)
            total_tok += len(tokenizer.encode(f"<|{role}|>\n{content}\n<|end|>\n", add_bos=False, add_eos=False))

        if not asst_txt:
            empty_assistant += 1
        prompt_sig = hashlib.blake2b(user_txt.encode("utf-8", errors="ignore"), digest_size=8).digest()
        if prompt_sig in seen_prompts:
            dup_user_prompts += 1
        else:
            seen_prompts.add(prompt_sig)

        tok_lens.append(total_tok)
        if total_tok > seq_len + 1:
            truncated_rows += 1
            eos_lost_rows += 1

        all_asst = "\n".join(asst_turns)
        if "```" in all_asst or RE_CODE_HINT.search(all_asst):
            code_fence_rows += 1
            source_counts["code_or_sql"] += 1
        elif user_txt.startswith("Konteks BPS:"):
            source_counts["bps_rag"] += 1
        elif RE_BPS_HINT.search(user_txt) or RE_BPS_HINT.search(all_asst):
            source_counts["bps_direct"] += 1
        else:
            source_counts["chat_general"] += 1

        for k, v in count_pii_hits("\n".join(all_turns)).items():
            pii_totals[k] += v

    tok_lens.sort()
    sampled_n = max(1, len(all_lines))
    return {
        "total_rows": total_lines,
        "audited_sample_rows": len(all_lines),
        "valid_schema": valid_schema,
        "invalid_schema": invalid_schema,
        "duplicate_user_prompts_in_sample": dup_user_prompts,
        "empty_assistant": empty_assistant,
        "token_len_min": tok_lens[0] if tok_lens else 0,
        "token_len_p50": int(percentile(tok_lens, 0.50)),
        "token_len_p95": int(percentile(tok_lens, 0.95)),
        "token_len_max": tok_lens[-1] if tok_lens else 0,
        "truncated_over_seq_len_pct": round((100.0 * truncated_rows) / sampled_n, 2),
        "eos_cut_pct": round((100.0 * eos_lost_rows) / sampled_n, 2),
        "code_reply_pct": round((100.0 * code_fence_rows) / sampled_n, 2),
        "source_mix_sample": dict(source_counts),
        "pii_hits": dict(pii_totals),
    }


def evaluate_flags(report: Dict[str, Any]) -> List[str]:
    flags: List[str] = []
    b = report.get("pretrain_bin")
    if isinstance(b, dict):
        if b["replacement_char_pct"] > 0.2 or b["control_char_pct"] > 0.1:
            flags.append(f"WARN: high garbage chars (repl={b['replacement_char_pct']}%, ctrl={b['control_char_pct']}%)")
        if b["chars_per_token"] < 2.6:
            flags.append(f"WARN: low chars/token ({b['chars_per_token']}), tokenizer mungkin belum optimal")
        if b["unk_pct"] > 0.5:
            flags.append(f"WARN: high <unk> token rate ({b['unk_pct']}%)")
        if b["val_16gram_overlap_pct"] > 5.0:
            flags.append(f"WARN: high train/val overlap ({b['val_16gram_overlap_pct']}%)")
        if sum(b["pii_hits"].values()) > 0:
            flags.append(f"WARN: potential PII patterns detected in sampled pretrain slices ({b['pii_hits']})")
    s = report.get("sft_jsonl")
    if isinstance(s, dict):
        if s["invalid_schema"] > 0 or s["empty_assistant"] > 0:
            flags.append(f"WARN: SFT schema/empty errors (invalid={s['invalid_schema']}, empty={s['empty_assistant']})")
        if s["truncated_over_seq_len_pct"] > 10.0:
            flags.append(f"WARN: {s['truncated_over_seq_len_pct']}% SFT rows > seq_len (pertimbangkan naikkan seq_len atau pangkas input)")
        if sum(s["pii_hits"].values()) > 0:
            flags.append(f"WARN: potential PII patterns detected in sampled SFT rows ({s['pii_hits']})")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description="Allstats AI Training Data Quality Auditor")
    parser.add_argument("--tokenizer", required=True, help="Path to BPE JSON tokenizer")
    parser.add_argument("--train-bin", default="", help="Optional path to pretrain .bin file")
    parser.add_argument("--val-bin", default="", help="Optional path to validation .bin file")
    parser.add_argument("--sft-jsonl", default="", help="Optional path to SFT messages .jsonl")
    parser.add_argument("--seq-len", type=int, default=1024, help="Target context length for truncation audit")
    parser.add_argument("--bin-samples", type=int, default=400, help="Number of random .bin slices to audit")
    parser.add_argument("--bin-window", type=int, default=256, help="Tokens per sampled .bin slice")
    parser.add_argument("--max-sft-rows", type=int, default=3000, help="Reservoir sample size for SFT audit")
    parser.add_argument("--show-samples", type=int, default=3, help="Number of redacted decoded .bin previews to print")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default="", help="Optional output path for JSON audit report")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tok = AllstatsBpeTokenizer(Path(args.tokenizer))
    report: Dict[str, Any] = {
        "tokenizer": args.tokenizer,
        "vocab_size": tok.vocab_size,
        "seq_len": args.seq_len,
    }

    print(f"=== Allstats AI Data Quality Audit (vocab={tok.vocab_size:,}, seq_len={args.seq_len}) ===", flush=True)
    if args.train_bin:
        tb = Path(args.train_bin)
        vb = Path(args.val_bin) if args.val_bin else None
        bin_rep = audit_binary_stream(
            tb, vb, tok, args.bin_samples, args.bin_window, args.seed, args.show_samples
        )
        report["pretrain_bin"] = bin_rep
        print(
            f"\n[1/2 Pretrain .bin] train={bin_rep['train_tokens_total']:,} tok ({bin_rep['train_bin_gb']} GB) | "
            f"val={bin_rep['val_tokens_total']:,} tok\n"
            f"  Fertility    : {bin_rep['chars_per_token']} chars/tok | UNK={bin_rep['unk_pct']}% | EOS={bin_rep['eos_pct']}%\n"
            f"  Noise        : replacement={bin_rep['replacement_char_pct']}% | control={bin_rep['control_char_pct']}% | empty={bin_rep['empty_slices']}\n"
            f"  Domain mix   : {bin_rep['domain_mix']} (sample={bin_rep['sampled_windows']})\n"
            f"  Val overlap  : {bin_rep['val_16gram_overlap_pct']}% (16-gram) | PII hits={bin_rep['pii_hits']}",
            flush=True,
        )
        if bin_rep["previews"]:
            print("  Sample previews (masked):")
            for idx, pv in enumerate(bin_rep["previews"], 1):
                print(f"    #{idx} [{pv['kind']}]: {pv['snippet']}")

    if args.sft_jsonl:
        sft_rep = audit_sft_jsonl(
            Path(args.sft_jsonl), tok, args.seq_len, args.max_sft_rows, args.seed
        )
        report["sft_jsonl"] = sft_rep
        print(
            f"\n[2/2 SFT JSONL] total={sft_rep['total_rows']:,} rows (sampled={sft_rep['audited_sample_rows']:,})\n"
            f"  Schema       : valid={sft_rep['valid_schema']} | invalid={sft_rep['invalid_schema']} | "
            f"empty_asst={sft_rep['empty_assistant']} | dup_prompts={sft_rep['duplicate_user_prompts_in_sample']}\n"
            f"  Token length : min={sft_rep['token_len_min']} | p50={sft_rep['token_len_p50']} | "
            f"p95={sft_rep['token_len_p95']} | max={sft_rep['token_len_max']}\n"
            f"  Truncation   : >seq_len({args.seq_len})={sft_rep['truncated_over_seq_len_pct']}% | code_replies={sft_rep['code_reply_pct']}%\n"
            f"  Source mix   : {sft_rep['source_mix_sample']} | PII hits={sft_rep['pii_hits']}",
            flush=True,
        )

    flags = evaluate_flags(report)
    report["flags"] = flags
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(f"\n[Verdict] {'PASS (Semua metrik sehat)' if not flags else '; '.join(flags)} | selesai {report['elapsed_s']}s", flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report tersimpan -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
