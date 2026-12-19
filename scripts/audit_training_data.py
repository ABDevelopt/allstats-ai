#!/usr/bin/env python3
"""
Allstats AI — Data Quality Audit for Pre-training Binary Streams, SFT JSONL & DPO JSONL.

Evaluates:
1. Pre-training `.bin` (`uint16`/`uint32` memmap): SHA-256 & high-coverage 16-gram train/val
   leakage detection, metadata & `tokenizer_sha256` verification, special token rates,
   chars/token fertility, garbage/replacement chars, domain mix, PII scan, and redacted previews.
2. SFT `.jsonl` (and optional `--sft-val-jsonl`): schema & role-sequence validity, empty assistant
   turns, exact duplicates, prompt-answer conflicts, train-val cross-overlap, PII scan on ALL
   turns before tokenization, and exact surviving EOS/answer tokens via `train_gpu_llm._encode_chat_messages`.
3. DPO `.jsonl` (and optional `--dpo-val-jsonl`): schema & role-sequence validity, identical
   chosen/rejected pairs, label conflicts, train-val cross-overlap, PII scan on ALL prompt turns
   plus BOTH `chosen` and `rejected` branches before tokenization, and exact truncation/EOS
   metrics via `train_gpu_llm.build_dpo_triples`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sft_contract import SYSTEM, valid_dialog, turn_keys
from train_gpu_llm import (  # noqa: E402
    BPE_BOS_ID,
    BPE_EOS_ID,
    BPE_PAD_ID,
    BPE_UNK_ID,
    AllstatsBpeTokenizer,
    _encode_chat_messages,
    build_dpo_triples,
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

VALID_ROLES = {"system", "user", "assistant"}


def mask_pii(text: str) -> str:
    text = RE_NIK_16.sub("[REDACTED_16DIGIT]", text)
    text = RE_PHONE_ID.sub("[REDACTED_PHONE]", text)
    text = RE_EMAIL.sub("[REDACTED_EMAIL]", text)
    return text


def redact_preview(text: str, limit: int = 220) -> str:
    """Redacts PII BEFORE truncating so boundary-spanning PII is never leaked."""
    return mask_pii(text)[:limit].replace("\n", "\\n")


def count_pii_hits(text: str) -> Dict[str, int]:
    emails = [e for e in RE_EMAIL.findall(text) if not e.lower().endswith("bps.go.id")]
    return {
        "digits_16": len(RE_NIK_16.findall(text)),
        "phone_id": len(RE_PHONE_ID.findall(text)),
        "personal_email": len(emails),
    }


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def percentile(sorted_vals: List[int], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def _blake_sig(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=12).digest()


def _hash_16grams_matrix(mat_u64: np.ndarray) -> np.ndarray:
    h = np.full(mat_u64.shape[0], np.uint64(14695981039346656037), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    for k in range(16):
        h = (h ^ (mat_u64[:, k] + np.uint64(0x9E3779B97F4A7C15 + k))) * prime
    return h


def _hash_16grams_chunk(chunk_u64: np.ndarray) -> np.ndarray:
    n_w = len(chunk_u64) - 15
    h = np.full(n_w, np.uint64(14695981039346656037), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    for k in range(16):
        h = (h ^ (chunk_u64[k : n_w + k] + np.uint64(0x9E3779B97F4A7C15 + k))) * prime
    return h


def _load_bin_metadata(bin_path: Path, default_state_name: str) -> Tuple[Optional[Path], Dict[str, Any]]:
    candidates = [
        bin_path.with_suffix(".state.json"),
        bin_path.parent / default_state_name,
        bin_path.with_suffix(".meta.json"),
        bin_path.parent / "source_manifest.json",
        bin_path.parent / "manifest.json",
    ]
    merged: Dict[str, Any] = {}
    found_path: Optional[Path] = None
    for cand in candidates:
        if cand.exists() and cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                if found_path is None:
                    found_path = cand
                for k, v in data.items():
                    merged.setdefault(k, v)
    return found_path, merged


def _check_bin_tokenizer_meta(
    bin_path: Path,
    default_state_name: str,
    tokenizer: AllstatsBpeTokenizer,
    tokenizer_sha256: str,
) -> Dict[str, Any]:
    meta_path, meta = _load_bin_metadata(bin_path, default_state_name)
    state_exists = bin_path.with_suffix(".state.json").exists() or (bin_path.parent / default_state_name).exists()
    if meta_path is None:
        return {
            "meta_path": None,
            "tokenizer_sha256_status": "no_metadata",
            "expected_tokenizer_sha256": None,
            "vocab_match": None,
            "meta": {},
        }
    meta_tok_sha = meta.get("tokenizer_sha256")
    if meta_tok_sha is None:
        tok_status = "missing_hash" if state_exists else "no_metadata"
    elif str(meta_tok_sha) == tokenizer_sha256:
        tok_status = "matched"
    else:
        tok_status = "mismatch"

    vocab_val = meta.get("vocab_size")
    vocab_match = None if vocab_val is None else (int(vocab_val) == int(tokenizer.vocab_size))
    return {
        "meta_path": str(meta_path),
        "tokenizer_sha256_status": tok_status,
        "expected_tokenizer_sha256": str(meta_tok_sha) if meta_tok_sha is not None else None,
        "vocab_match": vocab_match,
        "meta": meta,
    }


def _compute_bin_16gram_overlap(
    train_mm: np.memmap,
    val_mm: np.memmap,
    max_val_windows: int = 100_000,
    full_scan_limit_tokens: int = 30_000_000,
) -> Tuple[float, int, int, str]:
    n_train = len(train_mm)
    n_val = len(val_mm)
    if n_train < 16 or n_val < 16:
        return 0.0, 0, 0, "skipped_too_short"

    total_val_w = n_val - 15
    val_stride = 1 if total_val_w <= max_val_windows else max(1, total_val_w // max_val_windows)
    val_starts = np.arange(0, total_val_w, val_stride, dtype=np.int64)[:max_val_windows]

    # Materialize sampled val 16-grams (bounded to <=100k rows)
    idx_mat = val_starts[:, None] + np.arange(16, dtype=np.int64)[None, :]
    val_windows = np.asarray(val_mm[idx_mat], dtype=np.uint64)
    val_hashes = _hash_16grams_matrix(val_windows)

    unique_hashes, inv_idx = np.unique(val_hashes, return_inverse=True)
    hash_to_rows: Dict[int, List[bytes]] = defaultdict(list)
    # Only keep exact bytes map per unique hash (if collisions ever occur, store list)
    for row_i in range(len(val_windows)):
        hv = int(val_hashes[row_i])
        b = val_windows[row_i].tobytes()
        if b not in hash_to_rows[hv]:
            hash_to_rows[hv].append(b)
    matched_unique = np.zeros(len(unique_hashes), dtype=bool)

    chunk_size = 2_000_000
    ranges: List[Tuple[int, int]] = []
    if n_train <= full_scan_limit_tokens:
        scan_mode = "full_scan"
        pos = 0
        while pos < n_train - 15:
            end = min(n_train, pos + chunk_size)
            ranges.append((pos, end))
            if end >= n_train:
                break
            pos = end - 15
    else:
        scan_mode = "strided_chunk_scan"
        n_chunks = max(1, full_scan_limit_tokens // 1_000_000)
        span = max(1, n_train - 1_000_000)
        seen_starts: Set[int] = set()
        for c_idx in range(n_chunks):
            st = int(round((c_idx * span) / max(1, n_chunks - 1))) if n_chunks > 1 else 0
            st = max(0, min(n_train - 16, st))
            if st not in seen_starts:
                seen_starts.add(st)
                ranges.append((st, min(n_train, st + 1_000_000)))
        if (n_train - min(n_train, 1_000_000)) not in seen_starts:
            ranges.append((max(0, n_train - 1_000_000), n_train))

    for st, en in ranges:
        if en - st < 16:
            continue
        chunk_u64 = np.asarray(train_mm[st:en], dtype=np.uint64)
        ch_hashes = _hash_16grams_chunk(chunk_u64)
        pos_arr = np.searchsorted(unique_hashes, ch_hashes)
        in_bounds = pos_arr < len(unique_hashes)
        if not np.any(in_bounds):
            continue
        hit_idx = np.flatnonzero(in_bounds)
        matched_mask = unique_hashes[pos_arr[hit_idx]] == ch_hashes[hit_idx]
        if not np.any(matched_mask):
            continue
        for local_w in hit_idx[matched_mask]:
            u_idx = int(pos_arr[local_w])
            if matched_unique[u_idx]:
                continue
            hv = int(unique_hashes[u_idx])
            cand_bytes = chunk_u64[local_w : local_w + 16].tobytes()
            if cand_bytes in hash_to_rows[hv]:
                matched_unique[u_idx] = True

    matched_count = int(matched_unique[inv_idx].sum())
    overlap_pct = (100.0 * matched_count) / max(1, len(val_starts))
    return overlap_pct, matched_count, len(val_starts), scan_mode


def audit_binary_stream(
    train_bin: Path,
    val_bin: Optional[Path],
    tokenizer: AllstatsBpeTokenizer,
    tokenizer_sha256: str,
    n_samples: int,
    sample_len: int,
    seed: int,
    show_samples: int,
    max_val_overlap_pct: float,
) -> Dict[str, Any]:
    if not train_bin.exists() or not train_bin.is_file():
        return {
            "status": "FAIL",
            "error": f"train_bin not found: {train_bin}",
            "train_bin": str(train_bin),
            "val_bin": str(val_bin) if val_bin else None,
        }
    train_bytes = train_bin.stat().st_size
    if train_bytes == 0:
        return {
            "status": "FAIL",
            "error": f"train_bin is empty (0 bytes): {train_bin}",
            "train_bin": str(train_bin),
            "val_bin": str(val_bin) if val_bin else None,
        }

    np_dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    item_bytes = np.dtype(np_dtype).itemsize
    if train_bytes % item_bytes != 0:
        return {
            "status": "FAIL",
            "error": f"train_bin byte size ({train_bytes}) not aligned to dtype itemsize ({item_bytes})",
            "train_bin": str(train_bin),
        }

    train_mm = np.memmap(train_bin, dtype=np_dtype, mode="r")
    n_train = len(train_mm)
    if n_train < 16:
        return {
            "status": "FAIL",
            "error": f"train_bin terlalu kecil ({n_train} tokens < 16)",
            "train_tokens_total": n_train,
            "train_bin": str(train_bin),
        }

    train_meta_check = _check_bin_tokenizer_meta(
        train_bin, "train_tokens.state.json", tokenizer, tokenizer_sha256
    )
    state_meta = train_meta_check["meta"]

    eff_window = min(sample_len, n_train)
    rng = random.Random(seed)
    total_toks = 0
    total_chars = 0
    special_counts: Counter[int] = Counter()
    domain_counts: Counter[str] = Counter()
    pii_totals: Counter[str] = Counter()
    replacement_chars = 0
    control_chars = 0
    empty_slices = 0
    oob_tokens = 0
    previews: List[Dict[str, str]] = []

    max_st = max(0, n_train - eff_window)
    for s_idx in range(n_samples):
        st = rng.randint(0, max_st) if max_st > 0 else 0
        raw_ids = train_mm[st : st + eff_window].tolist()
        total_toks += len(raw_ids)

        for tid in raw_ids:
            if tid in (BPE_PAD_ID, BPE_UNK_ID, BPE_BOS_ID, BPE_EOS_ID):
                special_counts[tid] += 1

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
            previews.append({"kind": kind, "snippet": redact_preview(decoded, 220)})

    # Also check full-array token ID upper bound in chunks so OOB IDs cannot hide outside samples
    for st in range(0, n_train, 2_000_000):
        chunk = train_mm[st : st + 2_000_000]
        if int(np.max(chunk)) >= tokenizer.vocab_size:
            oob_tokens += int(np.sum(chunk >= tokenizer.vocab_size))

    val_overlap_pct: Optional[float] = None
    val_overlap_display = "N/A (no val_bin)"
    val_checked = 0
    val_matched = 0
    val_scan_mode = "none"
    n_val = 0
    identical_train_val = False
    val_error: Optional[str] = None
    val_meta_check: Dict[str, Any] = {
        "meta_path": None,
        "tokenizer_sha256_status": "skipped",
        "expected_tokenizer_sha256": None,
        "vocab_match": None,
        "meta": {},
    }

    if val_bin is not None:
        if not val_bin.exists() or not val_bin.is_file():
            val_error = f"val_bin not found: {val_bin}"
        elif val_bin.stat().st_size == 0:
            val_error = f"val_bin is empty (0 bytes): {val_bin}"
        elif val_bin.stat().st_size % item_bytes != 0:
            val_error = f"val_bin byte size not aligned to itemsize ({item_bytes})"
        else:
            val_meta_check = _check_bin_tokenizer_meta(
                val_bin, "val_tokens.state.json", tokenizer, tokenizer_sha256
            )
            val_mm = np.memmap(val_bin, dtype=np_dtype, mode="r")
            n_val = len(val_mm)
            for st in range(0, n_val, 2_000_000):
                chunk = val_mm[st : st + 2_000_000]
                if len(chunk) > 0 and int(np.max(chunk)) >= tokenizer.vocab_size:
                    oob_tokens += int(np.sum(chunk >= tokenizer.vocab_size))

            train_sha = sha256_file(train_bin)
            val_sha = sha256_file(val_bin)
            if train_sha == val_sha:
                identical_train_val = True
                val_overlap_pct = 100.0
                val_checked = max(1, n_val - 15)
                val_matched = val_checked
                val_scan_mode = "sha256_identical"
                val_overlap_display = "100.0% (IDENTICAL SHA-256)"
            else:
                ov_pct, m_cnt, c_cnt, s_mode = _compute_bin_16gram_overlap(train_mm, val_mm)
                val_overlap_pct = round(ov_pct, 3)
                val_matched = m_cnt
                val_checked = c_cnt
                val_scan_mode = s_mode
                val_overlap_display = f"{val_overlap_pct:.3f}% ({s_mode}, {m_cnt}/{c_cnt})"

    chars_per_tok = total_chars / max(1, total_toks)
    unk_pct = (100.0 * special_counts[BPE_UNK_ID]) / max(1, total_toks)
    repl_pct = (100.0 * replacement_chars) / max(1, total_chars)
    ctrl_pct = (100.0 * control_chars) / max(1, total_chars)

    failures: List[str] = []
    if val_error:
        failures.append(val_error)
    if identical_train_val:
        failures.append("train_bin and val_bin are byte-identical (SHA-256 match, 100% leakage)")
    if val_overlap_pct is not None and val_overlap_pct > max_val_overlap_pct:
        failures.append(f"train/val 16-gram overlap {val_overlap_pct:.2f}% > {max_val_overlap_pct:.2f}%")
    if sum(pii_totals.values()) > 0:
        failures.append(f"PII hits detected in pretrain .bin ({dict(pii_totals)})")
    if oob_tokens > 0:
        failures.append(f"out-of-range token IDs >= vocab_size ({oob_tokens})")
    if train_meta_check["vocab_match"] is False:
        failures.append("train_bin state vocab_size mismatch against tokenizer")
    if train_meta_check["tokenizer_sha256_status"] == "mismatch":
        failures.append("train_bin metadata tokenizer_sha256 mismatch")
    if val_bin is not None and val_error is None:
        if val_meta_check["vocab_match"] is False:
            failures.append("val_bin state vocab_size mismatch against tokenizer")
        if val_meta_check["tokenizer_sha256_status"] in ("mismatch", "missing_hash"):
            failures.append(
                f"val_bin metadata tokenizer_sha256 {val_meta_check['tokenizer_sha256_status']}"
            )

    status = "FAIL" if failures else "PASS"
    return {
        "status": status,
        "failures": failures,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin) if val_bin else None,
        "train_tokens_total": n_train,
        "train_bin_gb": round(train_bytes / (1024**3), 3),
        "val_tokens_total": n_val,
        "identical_train_val": identical_train_val,
        "oob_tokens": oob_tokens,
        "train_tokenizer_sha256_status": train_meta_check["tokenizer_sha256_status"],
        "val_tokenizer_sha256_status": val_meta_check["tokenizer_sha256_status"],
        "state_meta": {
            "bps_tokens_written": state_meta.get("bps_tokens_written"),
            "code_tokens_written": state_meta.get("code_tokens_written"),
            "edu_tokens_written": state_meta.get("edu_tokens_written"),
            "reason_tokens_written": state_meta.get("reason_tokens_written"),
            "bps_docs_interleaved": state_meta.get("bps_docs_interleaved"),
            "completed": state_meta.get("completed"),
            "val_completed": state_meta.get("val_completed"),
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
        "val_16gram_overlap_pct": val_overlap_pct,
        "val_16gram_checked": val_checked,
        "val_16gram_matched": val_matched,
        "val_scan_mode": val_scan_mode,
        "val_overlap_display": val_overlap_display,
        "pii_hits": dict(pii_totals),
        "previews": previews,
    }


def _validate_sft_messages(raw_msgs: Any) -> Tuple[bool, Optional[List[Dict[str, str]]], bool, bool]:
    """Returns (schema_ok, norm_msgs, bad_role_seq, has_empty_assistant)."""
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return False, None, False, False
    if not all(isinstance(m, dict) for m in raw_msgs):
        return False, None, False, False

    norm_msgs: List[Dict[str, str]] = []
    has_empty_asst = False
    for m in raw_msgs:
        role_raw = m.get("role")
        content_raw = m.get("content")
        if not isinstance(role_raw, str) or not isinstance(content_raw, str):
            return False, None, False, False
        role = role_raw.strip().lower()
        content = content_raw.strip()
        if role not in VALID_ROLES:
            return False, None, False, False
        if not content:
            if role == "assistant":
                has_empty_asst = True
            else:
                return False, None, False, False
        norm_msgs.append({"role": role, "content": content})

    # Validate role sequence: optional leading system turns, then alternating user -> assistant ending in assistant.
    idx = 0
    while idx < len(norm_msgs) and norm_msgs[idx]["role"] == "system":
        idx += 1
    rest = norm_msgs[idx:]
    bad_role_seq = False
    if len(rest) < 2 or rest[0]["role"] != "user" or rest[-1]["role"] != "assistant":
        bad_role_seq = True
    else:
        for pos, msg in enumerate(rest):
            expected = "user" if pos % 2 == 0 else "assistant"
            if msg["role"] != expected:
                bad_role_seq = True
                break

    return True, norm_msgs, bad_role_seq, has_empty_asst


def _validate_dpo_record(
    rec: Any,
) -> Tuple[bool, Optional[List[Dict[str, str]]], str, str, bool]:
    """Returns (schema_ok, prompt_msgs, chosen, rejected, bad_role_seq)."""
    if not isinstance(rec, dict):
        return False, None, "", "", False

    chosen_raw = rec.get("chosen")
    rejected_raw = rec.get("rejected")
    if not isinstance(chosen_raw, str) or not isinstance(rejected_raw, str):
        return False, None, "", "", False
    chosen = chosen_raw.strip()
    rejected = rejected_raw.strip()
    if not chosen or not rejected:
        return False, None, "", "", False

    p_msgs_raw = rec.get("prompt_messages")
    prompt_msgs: List[Dict[str, str]] = []
    bad_role_seq = False
    if p_msgs_raw is not None:
        if not isinstance(p_msgs_raw, list) or not p_msgs_raw or not all(isinstance(m, dict) for m in p_msgs_raw):
            return False, None, "", "", False
        for m in p_msgs_raw:
            role_raw = m.get("role")
            content_raw = m.get("content")
            if not isinstance(role_raw, str) or not isinstance(content_raw, str):
                return False, None, "", "", False
            role = role_raw.strip().lower()
            content = content_raw.strip()
            if role not in VALID_ROLES or not content:
                return False, None, "", "", False
            prompt_msgs.append({"role": role, "content": content})

        idx = 0
        while idx < len(prompt_msgs) and prompt_msgs[idx]["role"] == "system":
            idx += 1
        rest = prompt_msgs[idx:]
        if not rest or rest[0]["role"] != "user" or rest[-1]["role"] != "user":
            bad_role_seq = True
        else:
            for pos, msg in enumerate(rest):
                expected = "user" if pos % 2 == 0 else "assistant"
                if msg["role"] != expected:
                    bad_role_seq = True
                    break
    else:
        prompt_raw = rec.get("prompt")
        if not isinstance(prompt_raw, str) or not prompt_raw.strip():
            return False, None, "", "", False
        prompt_msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt_raw.strip()},
        ]

    return True, prompt_msgs, chosen, rejected, bad_role_seq


def _call_encode_chat_messages(
    messages: List[Dict[str, str]], tokenizer: AllstatsBpeTokenizer, seq_len: int
) -> Optional[Tuple[List[int], List[int]]]:
    return _encode_chat_messages(messages, tokenizer, seq_len)


def _call_build_dpo_triples(
    jsonl_path: Path, tokenizer: AllstatsBpeTokenizer, seq_len: int, limit: int
) -> List[Tuple[List[int], List[int], List[int], List[int]]]:
    sig = inspect.signature(build_dpo_triples)
    kwargs: Dict[str, Any] = {}
    if "label" in sig.parameters:
        kwargs["label"] = "AuditDPO"
    res = build_dpo_triples(jsonl_path, tokenizer, seq_len, limit, **kwargs)
    if isinstance(res, tuple):
        return list(res[0])
    return list(res)


def _sft_prompt_and_answer_sigs(norm_msgs: List[Dict[str, str]]) -> Tuple[bytes, bytes, bytes, str, str]:
    prompt_turns = [
        f"{m['role']}:{_normalize_ws(m['content'])}"
        for m in norm_msgs[:-1]
        if m["role"] != "system"
    ]
    if not prompt_turns:
        prompt_turns = [f"{m['role']}:{_normalize_ws(m['content'])}" for m in norm_msgs[:-1]]
    prompt_key = "\n".join(prompt_turns)
    asst_key = _normalize_ws(norm_msgs[-1]["content"])
    full_key = "\n".join(f"{m['role']}:{_normalize_ws(m['content'])}" for m in norm_msgs)

    user_txt = "\n".join(m["content"] for m in norm_msgs if m["role"] == "user")
    asst_txt = "\n".join(m["content"] for m in norm_msgs if m["role"] == "assistant")
    return _blake_sig(full_key), _blake_sig(prompt_key), _blake_sig(asst_key), user_txt, asst_txt


def _scan_sft_file(
    sft_path: Path,
    tokenizer: AllstatsBpeTokenizer,
    seq_len: int,
    max_rows: int,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    total_lines = 0
    valid_schema = 0
    invalid_schema = 0
    role_seq_errors = 0
    empty_assistant = 0
    exact_duplicates = 0
    dup_user_prompts = 0

    seen_exact: Set[bytes] = set()
    supervised_prompts: Set[bytes] = set()
    prompt_to_answers: Dict[bytes, Set[bytes]] = defaultdict(set)
    pii_totals: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    code_fence_rows = 0

    sample_msgs: List[List[Dict[str, str]]] = []
    valid_seen_for_sample = 0

    with sft_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            total_lines += 1
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                invalid_schema += 1
                continue
            if not isinstance(rec, dict):
                invalid_schema += 1
                continue

            schema_ok, norm_msgs, bad_role_seq, has_empty_asst = _validate_sft_messages(rec.get("messages"))
            if not schema_ok or norm_msgs is None:
                invalid_schema += 1
                continue

            if bad_role_seq or not valid_dialog(rec["messages"]):
                role_seq_errors += 1
            else:
                supervised_prompts.update(turn_keys(rec["messages"]))
            if has_empty_asst:
                empty_assistant += 1
            valid_schema += 1

            # Scan ALL turns for PII BEFORE tokenization
            all_turns_text = "\n".join(m["content"] for m in norm_msgs)
            for k, v in count_pii_hits(all_turns_text).items():
                pii_totals[k] += v

            exact_sig, prompt_sig, ans_sig, user_txt, asst_txt = _sft_prompt_and_answer_sigs(norm_msgs)
            if exact_sig in seen_exact:
                exact_duplicates += 1
            else:
                seen_exact.add(exact_sig)

            if prompt_sig in prompt_to_answers:
                dup_user_prompts += 1
            prompt_to_answers[prompt_sig].add(ans_sig)

            if "```" in asst_txt or RE_CODE_HINT.search(asst_txt):
                code_fence_rows += 1
                source_counts["code_or_sql"] += 1
            elif user_txt.startswith("Konteks BPS:"):
                source_counts["bps_rag"] += 1
            elif RE_BPS_HINT.search(user_txt) or RE_BPS_HINT.search(asst_txt):
                source_counts["bps_direct"] += 1
            else:
                source_counts["chat_general"] += 1

            if not has_empty_asst:
                valid_seen_for_sample += 1
                if max_rows <= 0 or len(sample_msgs) < max_rows:
                    sample_msgs.append(norm_msgs)
                else:
                    r = rng.randint(0, valid_seen_for_sample - 1)
                    if r < max_rows:
                        sample_msgs[r] = norm_msgs

    prompt_answer_conflicts = sum(1 for ans_set in prompt_to_answers.values() if len(ans_set) > 1)

    # Measure true surviving EOS and answer tokens using trainer's _encode_chat_messages
    tok_lens: List[int] = []
    surviving_ans_lens: List[int] = []
    truncated_rows = 0
    eos_surviving_rows = 0
    eos_lost_rows = 0
    dropped_zero_ans_rows = 0

    for msgs in sample_msgs:
        full_tok = 2  # BOS + trailing EOS
        for m in msgs:
            full_tok += len(
                tokenizer.encode(
                    f"<|{m['role']}|>\n{m['content']}\n<|end|>\n",
                    add_bos=False,
                    add_eos=False,
                )
            )
        tok_lens.append(full_tok)
        if full_tok > seq_len + 1:
            truncated_rows += 1

        enc = _call_encode_chat_messages(msgs, tokenizer, seq_len)
        if enc is None:
            dropped_zero_ans_rows += 1
            eos_lost_rows += 1
            surviving_ans_lens.append(0)
        else:
            _inp, tgt = enc
            ans_toks = sum(1 for t in tgt if t != BPE_PAD_ID)
            surviving_ans_lens.append(ans_toks)
            if BPE_EOS_ID in tgt:
                eos_surviving_rows += 1
            else:
                eos_lost_rows += 1

    tok_lens.sort()
    surviving_ans_lens.sort()
    sample_n = max(1, len(sample_msgs))
    total_n = max(1, total_lines)

    return {
        "path": str(sft_path),
        "total_rows": total_lines,
        "audited_sample_rows": len(sample_msgs),
        "valid_schema": valid_schema,
        "invalid_schema": invalid_schema,
        "invalid_schema_ratio": round(invalid_schema / total_n, 4),
        "role_sequence_errors": role_seq_errors,
        "empty_assistant": empty_assistant,
        "exact_duplicates": exact_duplicates,
        "exact_dup_pct": round((100.0 * exact_duplicates) / total_n, 2),
        "unique_rows": max(0, valid_schema - exact_duplicates),
        "duplicate_user_prompts": dup_user_prompts,
        "prompt_answer_conflicts": prompt_answer_conflicts,
        "token_len_min": tok_lens[0] if tok_lens else 0,
        "token_len_p50": int(percentile(tok_lens, 0.50)),
        "token_len_p95": int(percentile(tok_lens, 0.95)),
        "token_len_max": tok_lens[-1] if tok_lens else 0,
        "surviving_answer_tokens_p50": int(percentile(surviving_ans_lens, 0.50)),
        "surviving_answer_tokens_min": surviving_ans_lens[0] if surviving_ans_lens else 0,
        "eos_surviving_rows": eos_surviving_rows,
        "eos_lost_rows": eos_lost_rows,
        "dropped_zero_answer_rows": dropped_zero_ans_rows,
        "truncated_over_seq_len_pct": round((100.0 * truncated_rows) / sample_n, 2),
        "eos_cut_pct": round((100.0 * eos_lost_rows) / sample_n, 2),
        "code_reply_pct": round((100.0 * code_fence_rows) / max(1, valid_schema), 2),
        "source_mix": dict(source_counts),
        "pii_hits": dict(pii_totals),
        "_seen_exact": seen_exact,
        "_seen_prompts": supervised_prompts,
    }


def audit_sft_jsonl(
    sft_path: Path,
    sft_val_path: Optional[Path],
    tokenizer: AllstatsBpeTokenizer,
    seq_len: int,
    max_rows: int,
    seed: int,
    max_invalid_schema_ratio: float,
    max_val_overlap_pct: float,
) -> Dict[str, Any]:
    if not sft_path.exists() or not sft_path.is_file():
        return {"status": "FAIL", "failures": [f"sft_jsonl not found: {sft_path}"], "path": str(sft_path)}
    if sft_path.stat().st_size == 0:
        return {"status": "FAIL", "failures": [f"sft_jsonl is empty (0 bytes): {sft_path}"], "path": str(sft_path)}

    train_res = _scan_sft_file(sft_path, tokenizer, seq_len, max_rows, seed)
    train_exact = train_res.pop("_seen_exact")
    train_prompts = train_res.pop("_seen_prompts")

    failures: List[str] = []
    if train_res["eos_lost_rows"] or train_res["role_sequence_errors"]:
        failures.append("Invalid SFT train dialog or lost EOS")
    if train_res["total_rows"] == 0:
        failures.append("sft_jsonl contains 0 non-empty rows")
    if train_res["valid_schema"] == 0 and train_res["total_rows"] > 0:
        failures.append("sft_jsonl has 0 valid schema rows")
    if train_res["invalid_schema_ratio"] > max_invalid_schema_ratio:
        failures.append(
            f"SFT invalid schema ratio {train_res['invalid_schema_ratio']:.4f} > {max_invalid_schema_ratio:.4f}"
        )
    if sum(train_res["pii_hits"].values()) > 0:
        failures.append(f"PII hits detected in SFT train ({train_res['pii_hits']})")
    if train_res["empty_assistant"] > 0:
        empty_ratio = train_res["empty_assistant"] / max(1, train_res["total_rows"])
        if empty_ratio > max_invalid_schema_ratio:
            failures.append(f"SFT empty assistant turns={train_res['empty_assistant']} ({empty_ratio:.2%})")

    val_summary: Optional[Dict[str, Any]] = None
    if sft_val_path is not None:
        if not sft_val_path.exists() or not sft_val_path.is_file():
            failures.append(f"sft_val_jsonl not found: {sft_val_path}")
        elif sft_val_path.stat().st_size == 0:
            failures.append(f"sft_val_jsonl is empty (0 bytes): {sft_val_path}")
        else:
            identical = sha256_file(sft_path) == sha256_file(sft_val_path)
            val_res = _scan_sft_file(sft_val_path, tokenizer, seq_len, max_rows, seed + 1)
            val_exact = val_res.pop("_seen_exact")
            val_prompts = val_res.pop("_seen_prompts")
            exact_overlap = len(train_exact & val_exact)
            prompt_overlap = len(train_prompts & val_prompts)
            exact_overlap_pct = round((100.0 * exact_overlap) / max(1, len(val_exact)), 2)
            prompt_overlap_pct = round((100.0 * prompt_overlap) / max(1, len(val_prompts)), 2)

            val_res["identical_to_train"] = identical
            val_res["train_val_exact_overlap_count"] = exact_overlap
            val_res["train_val_exact_overlap_pct"] = exact_overlap_pct
            val_res["train_val_prompt_overlap_count"] = prompt_overlap
            val_res["train_val_prompt_overlap_pct"] = prompt_overlap_pct
            val_summary = val_res

            if val_res["eos_lost_rows"] or val_res["role_sequence_errors"]:
                failures.append("Invalid SFT validation dialog or lost EOS")
            if identical:
                failures.append("sft_jsonl and sft_val_jsonl are byte-identical (100% leakage)")
            if prompt_overlap_pct > max_val_overlap_pct or exact_overlap_pct > max_val_overlap_pct:
                failures.append(
                    f"SFT train/val cross-overlap too high (prompt={prompt_overlap_pct}%, exact={exact_overlap_pct}%)"
                )
            if val_res["total_rows"] == 0 or val_res["valid_schema"] == 0:
                failures.append("sft_val_jsonl has 0 valid rows")
            if val_res["invalid_schema_ratio"] > max_invalid_schema_ratio:
                failures.append(
                    f"SFT val invalid schema ratio {val_res['invalid_schema_ratio']:.4f} > {max_invalid_schema_ratio:.4f}"
                )
            if sum(val_res["pii_hits"].values()) > 0:
                failures.append(f"PII hits detected in SFT val ({val_res['pii_hits']})")

    train_res["status"] = "FAIL" if failures else "PASS"
    train_res["failures"] = failures
    if val_summary is not None:
        train_res["val"] = val_summary
    return train_res


def _scan_dpo_file(
    dpo_path: Path,
    tokenizer: AllstatsBpeTokenizer,
    seq_len: int,
    max_rows: int,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    total_lines = 0
    valid_schema = 0
    invalid_schema = 0
    role_seq_errors = 0
    identical_chosen_rejected = 0
    exact_duplicates = 0
    dup_prompts = 0

    seen_exact: Set[bytes] = set()
    prompt_to_pairs: Dict[bytes, Set[Tuple[bytes, bytes]]] = defaultdict(set)
    prompt_to_unordered: Dict[bytes, Set[Tuple[bytes, bytes]]] = defaultdict(set)
    pii_totals: Counter[str] = Counter()
    pii_branch_hits: Counter[str] = Counter()

    sample_records: List[Dict[str, Any]] = []
    valid_seen_for_sample = 0

    with dpo_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            total_lines += 1
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                invalid_schema += 1
                continue

            schema_ok, prompt_msgs, chosen, rejected, bad_role_seq = _validate_dpo_record(rec)
            if not schema_ok or prompt_msgs is None:
                invalid_schema += 1
                continue

            if bad_role_seq:
                role_seq_errors += 1
            valid_schema += 1

            # Scan ALL prompt turns AND BOTH chosen & rejected branches for PII BEFORE tokenization
            prompt_all_text = "\n".join(m["content"] for m in prompt_msgs)
            for branch_name, branch_text in (
                ("prompt", prompt_all_text),
                ("chosen", chosen),
                ("rejected", rejected),
            ):
                hits = count_pii_hits(branch_text)
                b_sum = sum(hits.values())
                if b_sum > 0:
                    pii_branch_hits[branch_name] += b_sum
                for k, v in hits.items():
                    pii_totals[k] += v

            prompt_norm = "\n".join(
                f"{m['role']}:{_normalize_ws(m['content'])}"
                for m in prompt_msgs
                if m["role"] != "system"
            ) or "\n".join(f"{m['role']}:{_normalize_ws(m['content'])}" for m in prompt_msgs)
            c_norm = _normalize_ws(chosen)
            r_norm = _normalize_ws(rejected)
            if c_norm == r_norm:
                identical_chosen_rejected += 1

            p_sig = _blake_sig(prompt_norm)
            c_sig = _blake_sig(c_norm)
            r_sig = _blake_sig(r_norm)
            ex_sig = _blake_sig(f"{prompt_norm}\n<<C>>\n{c_norm}\n<<R>>\n{r_norm}")
            if ex_sig in seen_exact:
                exact_duplicates += 1
            else:
                seen_exact.add(ex_sig)

            if p_sig in prompt_to_pairs:
                dup_prompts += 1
            prompt_to_pairs[p_sig].add((c_sig, r_sig))
            unordered = (c_sig, r_sig) if c_sig <= r_sig else (r_sig, c_sig)
            prompt_to_unordered[p_sig].add(unordered)

            valid_seen_for_sample += 1
            sample_obj = {
                "prompt_messages": prompt_msgs,
                "chosen": chosen,
                "rejected": rejected,
            }
            if max_rows <= 0 or len(sample_records) < max_rows:
                sample_records.append(sample_obj)
            else:
                r = rng.randint(0, valid_seen_for_sample - 1)
                if r < max_rows:
                    sample_records[r] = sample_obj

    # Conflict: identical prompt with flipped (chosen, rejected) vs (rejected, chosen), or >1 distinct pair
    flipped_label_conflicts = sum(
        1
        for p_sig, pairs in prompt_to_pairs.items()
        if any((r, c) in pairs and c != r for (c, r) in pairs)
    )

    # Measure true surviving EOS, answer tokens, and post-truncation drops via trainer's build_dpo_triples
    chosen_ans_lens: List[int] = []
    rejected_ans_lens: List[int] = []
    chosen_eos_surviving = 0
    rejected_eos_surviving = 0
    identical_after_truncation = 0
    triples_built = 0
    dropped_by_encoder = 0

    if sample_records:
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".jsonl", encoding="utf-8", delete=False
            ) as tf:
                tmp_path = Path(tf.name)
                for obj in sample_records:
                    tf.write(json.dumps(obj, ensure_ascii=False) + "\n")
            triples = _call_build_dpo_triples(tmp_path, tokenizer, seq_len, limit=0)
            triples_built = len(triples)
            dropped_by_encoder = max(0, len(sample_records) - triples_built)
            for _cx, cy, _rx, ry in triples:
                chosen_ans_lens.append(sum(1 for t in cy if t != BPE_PAD_ID))
                rejected_ans_lens.append(sum(1 for t in ry if t != BPE_PAD_ID))
                if BPE_EOS_ID in cy:
                    chosen_eos_surviving += 1
                if BPE_EOS_ID in ry:
                    rejected_eos_surviving += 1
                if cy == ry:
                    identical_after_truncation += 1
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    chosen_ans_lens.sort()
    rejected_ans_lens.sort()
    total_n = max(1, total_lines)
    built_n = max(1, triples_built)

    return {
        "path": str(dpo_path),
        "total_rows": total_lines,
        "audited_sample_rows": len(sample_records),
        "valid_schema": valid_schema,
        "invalid_schema": invalid_schema,
        "invalid_schema_ratio": round(invalid_schema / total_n, 4),
        "role_sequence_errors": role_seq_errors,
        "identical_chosen_rejected": identical_chosen_rejected,
        "exact_duplicates": exact_duplicates,
        "duplicate_prompts": dup_prompts,
        "flipped_label_conflicts": flipped_label_conflicts,
        "triples_surviving_encoder": triples_built,
        "dropped_by_encoder": dropped_by_encoder,
        "identical_after_truncation": identical_after_truncation,
        "chosen_answer_tokens_p50": int(percentile(chosen_ans_lens, 0.50)),
        "rejected_answer_tokens_p50": int(percentile(rejected_ans_lens, 0.50)),
        "chosen_eos_surviving_pct": round((100.0 * chosen_eos_surviving) / built_n, 2) if triples_built else 0.0,
        "rejected_eos_surviving_pct": round((100.0 * rejected_eos_surviving) / built_n, 2) if triples_built else 0.0,
        "pii_hits": dict(pii_totals),
        "pii_hits_by_branch": dict(pii_branch_hits),
        "_seen_exact": seen_exact,
        "_seen_prompts": set(prompt_to_pairs.keys()),
    }


def audit_dpo_jsonl(
    dpo_path: Path,
    dpo_val_path: Optional[Path],
    tokenizer: AllstatsBpeTokenizer,
    seq_len: int,
    max_rows: int,
    seed: int,
    max_invalid_schema_ratio: float,
    max_val_overlap_pct: float,
) -> Dict[str, Any]:
    if not dpo_path.exists() or not dpo_path.is_file():
        return {"status": "FAIL", "failures": [f"dpo_jsonl not found: {dpo_path}"], "path": str(dpo_path)}
    if dpo_path.stat().st_size == 0:
        return {"status": "FAIL", "failures": [f"dpo_jsonl is empty (0 bytes): {dpo_path}"], "path": str(dpo_path)}

    train_res = _scan_dpo_file(dpo_path, tokenizer, seq_len, max_rows, seed)
    train_exact = train_res.pop("_seen_exact")
    train_prompts = train_res.pop("_seen_prompts")

    failures: List[str] = []
    if train_res["total_rows"] == 0:
        failures.append("dpo_jsonl contains 0 non-empty rows")
    if train_res["valid_schema"] == 0 and train_res["total_rows"] > 0:
        failures.append("dpo_jsonl has 0 valid schema rows")
    if train_res["invalid_schema_ratio"] > max_invalid_schema_ratio:
        failures.append(
            f"DPO invalid schema ratio {train_res['invalid_schema_ratio']:.4f} > {max_invalid_schema_ratio:.4f}"
        )
    if sum(train_res["pii_hits"].values()) > 0:
        failures.append(
            f"PII hits detected in DPO train ({train_res['pii_hits']}, branches={train_res['pii_hits_by_branch']})"
        )
    if train_res["flipped_label_conflicts"] > 0:
        failures.append(f"DPO flipped label conflicts detected ({train_res['flipped_label_conflicts']})")

    val_summary: Optional[Dict[str, Any]] = None
    if dpo_val_path is not None:
        if not dpo_val_path.exists() or not dpo_val_path.is_file():
            failures.append(f"dpo_val_jsonl not found: {dpo_val_path}")
        elif dpo_val_path.stat().st_size == 0:
            failures.append(f"dpo_val_jsonl is empty (0 bytes): {dpo_val_path}")
        else:
            identical = sha256_file(dpo_path) == sha256_file(dpo_val_path)
            val_res = _scan_dpo_file(dpo_val_path, tokenizer, seq_len, max_rows, seed + 1)
            val_exact = val_res.pop("_seen_exact")
            val_prompts = val_res.pop("_seen_prompts")
            exact_overlap = len(train_exact & val_exact)
            prompt_overlap = len(train_prompts & val_prompts)
            exact_overlap_pct = round((100.0 * exact_overlap) / max(1, len(val_exact)), 2)
            prompt_overlap_pct = round((100.0 * prompt_overlap) / max(1, len(val_prompts)), 2)

            val_res["identical_to_train"] = identical
            val_res["train_val_exact_overlap_count"] = exact_overlap
            val_res["train_val_exact_overlap_pct"] = exact_overlap_pct
            val_res["train_val_prompt_overlap_count"] = prompt_overlap
            val_res["train_val_prompt_overlap_pct"] = prompt_overlap_pct
            val_summary = val_res

            if identical:
                failures.append("dpo_jsonl and dpo_val_jsonl are byte-identical (100% leakage)")
            if prompt_overlap_pct > max_val_overlap_pct or exact_overlap_pct > max_val_overlap_pct:
                failures.append(
                    f"DPO train/val cross-overlap too high (prompt={prompt_overlap_pct}%, exact={exact_overlap_pct}%)"
                )
            if val_res["total_rows"] == 0 or val_res["valid_schema"] == 0:
                failures.append("dpo_val_jsonl has 0 valid rows")
            if val_res["invalid_schema_ratio"] > max_invalid_schema_ratio:
                failures.append(
                    f"DPO val invalid schema ratio {val_res['invalid_schema_ratio']:.4f} > {max_invalid_schema_ratio:.4f}"
                )
            if sum(val_res["pii_hits"].values()) > 0:
                failures.append(
                    f"PII hits detected in DPO val ({val_res['pii_hits']}, branches={val_res['pii_hits_by_branch']})"
                )
            if val_res["flipped_label_conflicts"] > 0:
                failures.append(
                    f"DPO val flipped label conflicts detected ({val_res['flipped_label_conflicts']})"
                )

    train_res["status"] = "FAIL" if failures else "PASS"
    train_res["failures"] = failures
    if val_summary is not None:
        train_res["val"] = val_summary
    return train_res


def evaluate_flags(report: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Returns (critical_failures, warnings)."""
    critical: List[str] = []
    warnings: List[str] = []

    audited_sections = 0
    for key in ("pretrain_bin", "sft_jsonl", "dpo_jsonl"):
        sec = report.get(key)
        if not isinstance(sec, dict):
            continue
        st = sec.get("status")
        if st == "SKIPPED":
            continue
        audited_sections += 1
        for f in sec.get("failures", []):
            critical.append(f"FAIL [{key}]: {f}")

    if audited_sections == 0:
        critical.append("FAIL: zero dataset inputs audited (provide --train-bin, --sft-jsonl, or --dpo-jsonl)")

    b = report.get("pretrain_bin")
    if isinstance(b, dict) and b.get("status") != "SKIPPED":
        if b.get("replacement_char_pct", 0.0) > 0.2 or b.get("control_char_pct", 0.0) > 0.1:
            warnings.append(
                f"WARN: high garbage chars (repl={b.get('replacement_char_pct')}%, ctrl={b.get('control_char_pct')}%)"
            )
        if b.get("chars_per_token") is not None and b["chars_per_token"] < 2.6:
            warnings.append(f"WARN: low chars/token ({b['chars_per_token']}), tokenizer mungkin belum optimal")
        if b.get("unk_pct") is not None and b["unk_pct"] > 0.5:
            warnings.append(f"WARN: high <unk> token rate ({b['unk_pct']}%)")
        if b.get("val_tokenizer_sha256_status") == "no_metadata" and b.get("val_bin"):
            warnings.append("WARN: val_bin has no state/manifest metadata to verify tokenizer_sha256")
        if b.get("train_tokenizer_sha256_status") in ("missing_hash", "no_metadata"):
            warnings.append(f"WARN: train_bin tokenizer_sha256 status={b.get('train_tokenizer_sha256_status')}")

    s = report.get("sft_jsonl")
    if isinstance(s, dict) and s.get("status") != "SKIPPED":
        if s.get("role_sequence_errors", 0) > 0:
            warnings.append(f"WARN: SFT role_sequence_errors={s['role_sequence_errors']}")
        if s.get("prompt_answer_conflicts", 0) > 0:
            warnings.append(f"WARN: SFT prompt_answer_conflicts={s['prompt_answer_conflicts']}")
        if s.get("exact_dup_pct", 0.0) > 15.0:
            warnings.append(f"WARN: SFT exact duplication high ({s['exact_dup_pct']}%; pertimbangkan sumber unik tambahan)")
        if s.get("truncated_over_seq_len_pct", 0.0) > 10.0:
            warnings.append(
                f"WARN: {s['truncated_over_seq_len_pct']}% SFT rows > seq_len (pertimbangkan naikkan seq_len)"
            )
        if s.get("eos_cut_pct", 0.0) > 5.0:
            warnings.append(f"WARN: {s['eos_cut_pct']}% SFT rows lose trailing EOS at seq_len")

    d = report.get("dpo_jsonl")
    if isinstance(d, dict) and d.get("status") != "SKIPPED":
        if d.get("identical_chosen_rejected", 0) > 0:
            warnings.append(f"WARN: DPO identical_chosen_rejected={d['identical_chosen_rejected']}")
        if d.get("identical_after_truncation", 0) > 0:
            warnings.append(f"WARN: DPO identical_after_truncation={d['identical_after_truncation']}")

    return critical, warnings


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Allstats AI Training Data Quality Auditor")
    parser.add_argument("--tokenizer", required=True, help="Path to BPE JSON tokenizer")
    parser.add_argument("--train-bin", default="", help="Optional path to pretrain .bin file")
    parser.add_argument("--val-bin", default="", help="Optional path to validation .bin file")
    parser.add_argument("--sft-jsonl", default="", help="Optional path to SFT messages .jsonl")
    parser.add_argument("--sft-val-jsonl", default="", help="Optional path to validation SFT .jsonl")
    parser.add_argument("--dpo-jsonl", default="", help="Optional path to DPO preference .jsonl")
    parser.add_argument("--dpo-val-jsonl", default="", help="Optional path to validation DPO .jsonl")
    parser.add_argument("--seq-len", type=int, default=1024, help="Target context length for truncation audit")
    parser.add_argument("--bin-samples", type=int, default=400, help="Number of random .bin slices to audit")
    parser.add_argument("--bin-window", type=int, default=256, help="Tokens per sampled .bin slice")
    parser.add_argument("--max-sft-rows", type=int, default=3000, help="Reservoir sample size for SFT/DPO token audit")
    parser.add_argument("--show-samples", type=int, default=3, help="Number of redacted decoded .bin previews to print")
    parser.add_argument("--max-invalid-schema-ratio", type=float, default=0.01, help="Max allowed invalid schema ratio")
    parser.add_argument("--max-val-overlap-pct", type=float, default=5.0, help="Max allowed train/val overlap pct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default="", help="Optional output path for JSON audit report")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    tok_path = Path(args.tokenizer)
    if not tok_path.exists() or not tok_path.is_file():
        print(f"[FAIL] Tokenizer not found: {tok_path}", file=sys.stderr, flush=True)
        return 1

    tok_sha256 = sha256_file(tok_path)
    tok = AllstatsBpeTokenizer(tok_path)

    report: Dict[str, Any] = {
        "tokenizer": str(tok_path),
        "tokenizer_sha256": tok_sha256,
        "vocab_size": tok.vocab_size,
        "seq_len": args.seq_len,
        "pretrain_bin": {"status": "SKIPPED"},
        "sft_jsonl": {"status": "SKIPPED"},
        "dpo_jsonl": {"status": "SKIPPED"},
    }

    print(
        f"=== Allstats AI Data Quality Audit (vocab={tok.vocab_size:,}, seq_len={args.seq_len}, tok_sha256={tok_sha256[:12]}) ===",
        flush=True,
    )

    if args.train_bin:
        tb = Path(args.train_bin)
        vb = Path(args.val_bin) if args.val_bin else None
        bin_rep = audit_binary_stream(
            tb,
            vb,
            tok,
            tok_sha256,
            args.bin_samples,
            args.bin_window,
            args.seed,
            args.show_samples,
            args.max_val_overlap_pct,
        )
        report["pretrain_bin"] = bin_rep
        if "error" in bin_rep:
            print(f"\n[1/3 Pretrain .bin] status=FAIL | {bin_rep['error']}", flush=True)
        else:
            print(
                f"\n[1/3 Pretrain .bin] status={bin_rep['status']} | train={bin_rep['train_tokens_total']:,} tok ({bin_rep['train_bin_gb']} GB) | "
                f"val={bin_rep['val_tokens_total']:,} tok\n"
                f"  Fertility    : {bin_rep['chars_per_token']} chars/tok | UNK={bin_rep['unk_pct']}% | EOS={bin_rep['eos_pct']}%\n"
                f"  Noise        : replacement={bin_rep['replacement_char_pct']}% | control={bin_rep['control_char_pct']}% | empty={bin_rep['empty_slices']} | oob={bin_rep['oob_tokens']}\n"
                f"  Domain mix   : {bin_rep['domain_mix']} (sample={bin_rep['sampled_windows']})\n"
                f"  Val overlap  : {bin_rep['val_overlap_display']} | val_tok_sha={bin_rep['val_tokenizer_sha256_status']} | PII hits={bin_rep['pii_hits']}",
                flush=True,
            )
            if bin_rep["previews"]:
                print("  Sample previews (masked):")
                for idx, pv in enumerate(bin_rep["previews"], 1):
                    print(f"    #{idx} [{pv['kind']}]: {pv['snippet']}")
    else:
        if args.val_bin:
            report["pretrain_bin"] = {
                "status": "FAIL",
                "failures": ["--val-bin provided without --train-bin"],
            }
            print("\n[1/3 Pretrain .bin] status=FAIL | --val-bin provided without --train-bin", flush=True)
        else:
            print("\n[1/3 Pretrain .bin] status=SKIPPED (no --train-bin)", flush=True)

    if args.sft_jsonl:
        sv = Path(args.sft_val_jsonl) if args.sft_val_jsonl else None
        sft_rep = audit_sft_jsonl(
            Path(args.sft_jsonl),
            sv,
            tok,
            args.seq_len,
            args.max_sft_rows,
            args.seed,
            args.max_invalid_schema_ratio,
            args.max_val_overlap_pct,
        )
        report["sft_jsonl"] = sft_rep
        if "total_rows" not in sft_rep:
            print(f"\n[2/3 SFT JSONL] status=FAIL | {sft_rep.get('failures')}", flush=True)
        else:
            print(
                f"\n[2/3 SFT JSONL] status={sft_rep['status']} | total={sft_rep['total_rows']:,} rows (sampled={sft_rep['audited_sample_rows']:,})\n"
                f"  Schema       : valid={sft_rep['valid_schema']} | invalid={sft_rep['invalid_schema']} | role_err={sft_rep['role_sequence_errors']} | "
                f"empty_asst={sft_rep['empty_assistant']} | exact_dup={sft_rep['exact_duplicates']} ({sft_rep.get('exact_dup_pct', 0.0)}%) | conflicts={sft_rep['prompt_answer_conflicts']}\n"
                f"  Token length : min={sft_rep['token_len_min']} | p50={sft_rep['token_len_p50']} | "
                f"p95={sft_rep['token_len_p95']} | max={sft_rep['token_len_max']}\n"
                f"  Survival     : ans_tok_p50={sft_rep['surviving_answer_tokens_p50']} | eos_ok={sft_rep['eos_surviving_rows']} | "
                f"eos_cut={sft_rep['eos_cut_pct']}% | dropped_zero_ans={sft_rep['dropped_zero_answer_rows']}\n"
                f"  Source mix   : {sft_rep['source_mix']} | PII hits={sft_rep['pii_hits']}",
                flush=True,
            )
            if "val" in sft_rep:
                vr = sft_rep["val"]
                print(
                    f"  SFT Val      : rows={vr['total_rows']:,} | valid={vr['valid_schema']} | "
                    f"cross_overlap(prompt={vr['train_val_prompt_overlap_pct']}%, exact={vr['train_val_exact_overlap_pct']}%) | PII={vr['pii_hits']}",
                    flush=True,
                )
    else:
        if args.sft_val_jsonl:
            report["sft_jsonl"] = {
                "status": "FAIL",
                "failures": ["--sft-val-jsonl provided without --sft-jsonl"],
            }
            print("\n[2/3 SFT JSONL] status=FAIL | --sft-val-jsonl provided without --sft-jsonl", flush=True)
        else:
            print("\n[2/3 SFT JSONL] status=SKIPPED (no --sft-jsonl)", flush=True)

    if args.dpo_jsonl:
        dv = Path(args.dpo_val_jsonl) if args.dpo_val_jsonl else None
        dpo_rep = audit_dpo_jsonl(
            Path(args.dpo_jsonl),
            dv,
            tok,
            args.seq_len,
            args.max_sft_rows,
            args.seed,
            args.max_invalid_schema_ratio,
            args.max_val_overlap_pct,
        )
        report["dpo_jsonl"] = dpo_rep
        if "total_rows" not in dpo_rep:
            print(f"\n[3/3 DPO JSONL] status=FAIL | {dpo_rep.get('failures')}", flush=True)
        else:
            print(
                f"\n[3/3 DPO JSONL] status={dpo_rep['status']} | total={dpo_rep['total_rows']:,} rows (sampled={dpo_rep['audited_sample_rows']:,})\n"
                f"  Schema       : valid={dpo_rep['valid_schema']} | invalid={dpo_rep['invalid_schema']} | role_err={dpo_rep['role_sequence_errors']} | "
                f"same_c_r={dpo_rep['identical_chosen_rejected']} | flipped_conflicts={dpo_rep['flipped_label_conflicts']}\n"
                f"  Encoder      : triples={dpo_rep['triples_surviving_encoder']} | dropped={dpo_rep['dropped_by_encoder']} | "
                f"identical_after_trunc={dpo_rep['identical_after_truncation']} | eos_c={dpo_rep['chosen_eos_surviving_pct']}% eos_r={dpo_rep['rejected_eos_surviving_pct']}%\n"
                f"  PII hits     : {dpo_rep['pii_hits']} (branches={dpo_rep['pii_hits_by_branch']})",
                flush=True,
            )
            if "val" in dpo_rep:
                vr = dpo_rep["val"]
                print(
                    f"  DPO Val      : rows={vr['total_rows']:,} | valid={vr['valid_schema']} | "
                    f"cross_overlap(prompt={vr['train_val_prompt_overlap_pct']}%, exact={vr['train_val_exact_overlap_pct']}%) | PII={vr['pii_hits']}",
                    flush=True,
                )
    else:
        if args.dpo_val_jsonl:
            report["dpo_jsonl"] = {
                "status": "FAIL",
                "failures": ["--dpo-val-jsonl provided without --dpo-jsonl"],
            }
            print("\n[3/3 DPO JSONL] status=FAIL | --dpo-val-jsonl provided without --dpo-jsonl", flush=True)
        else:
            print("\n[3/3 DPO JSONL] status=SKIPPED (no --dpo-jsonl)", flush=True)

    critical_failures, warnings = evaluate_flags(report)
    overall_status = "FAIL" if critical_failures else "PASS"
    report["status"] = overall_status
    report["failures"] = critical_failures
    report["warnings"] = warnings
    report["flags"] = critical_failures + warnings
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)

    verdict_msg = overall_status
    if critical_failures:
        verdict_msg += f" ({'; '.join(critical_failures)})"
    elif warnings:
        verdict_msg += f" with warnings ({'; '.join(warnings)})"
    else:
        verdict_msg += " (Semua metrik sehat)"
    print(f"\n[Verdict] {verdict_msg} | selesai {report['elapsed_s']}s", flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(out_p.name + ".tmp")
        tmp_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_p, out_p)
        print(f"Report tersimpan -> {out_p}", flush=True)

    return 1 if critical_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
