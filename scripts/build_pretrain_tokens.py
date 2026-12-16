#!/usr/bin/env python3
"""
Allstats AI — Resume-Safe Streaming Token Builder (`uint16`/`uint32` `.bin`).

Streams large-scale public Indonesian corpora (`wikimedia/wikipedia`,
`HuggingFaceFW/fineweb-2` `ind_Latn`, `allenai/c4` `id`), interleaves official
BPS records (`--bps-jsonl`), encodes with `AllstatsBpeTokenizer` (`bpe_v0.2.json`),
and writes directly to binary `uint16`/`uint32` `.bin` files ready for
zero-copy `np.memmap` pre-training in `scripts/train_gpu_llm.py --train-bin`.

Default `--target-tokens 2_200_000_000` (Chinchilla 20:1 for `small` ~110M, ~4.4 GB `.bin`).
"""

from __future__ import annotations

import argparse
import array
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_gpu_llm import AllstatsBpeTokenizer, fmt_bar  # noqa: E402

DEFAULT_HF_SOURCES: List[Tuple[str, Optional[str], str]] = [
    ("wikimedia/wikipedia", "20231101.id", "train"),
    ("HuggingFaceFW/fineweb-2", "ind_Latn", "train"),
    ("allenai/c4", "id", "train"),
]

CODE_HF_SOURCES: List[Tuple[str, Optional[str], str]] = [
    ("codeparrot/codeparrot-clean", None, "train"),
    ("bigcode/the-stack-smol", None, "train"),
]

EDU_HF_SOURCES: List[Tuple[str, Optional[str], str]] = [
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train"),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train"),
]

REASON_HF_SOURCES: List[Tuple[str, Optional[str], str]] = [
    ("meta-math/MetaMathQA", None, "train"),
]

_WORKER_TOK: Optional[AllstatsBpeTokenizer] = None


def _init_worker(bpe_path_str: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = AllstatsBpeTokenizer(Path(bpe_path_str))


def _encode_batch_worker(texts: List[str]) -> List[List[int]]:
    assert _WORKER_TOK is not None
    return [_WORKER_TOK.encode(t, add_bos=True, add_eos=True) for t in texts]


_HTML_NOISE_MARKERS = ("<!doctype", "<html", "<body", "</body>", "<script", "<style", "</div>")
_BOILERPLATE_MARKERS = (
    "accept all cookies",
    "kebijakan cookie",
    "halaman ini menggunakan cookie",
    "all rights reserved",
    "javascript is required",
    "enable javascript",
)


def _has_excessive_repetition(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 6 and (len(set(lines)) / len(lines)) < 0.55:
        return True
    words = text[:1600].lower().split()
    if len(words) >= 24:
        trigrams = [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]
        if (len(set(trigrams)) / len(trigrams)) < 0.45:
            return True
    return False


def is_clean_indonesian_text(text: str, min_chars: int = 120) -> bool:
    if len(text) < min_chars:
        return False
    low = text[:2048].lower()
    if any(m in low for m in _HTML_NOISE_MARKERS) or any(m in low for m in _BOILERPLATE_MARKERS):
        return False
    if low.count("http://") + low.count("https://") >= 5:
        return False
    sample = text[:512]
    printable = sum(1 for ch in sample if ch.isalpha() or ch.isspace() or ch in ".,;:!?()-/%'\"0123456789")
    alpha = sum(1 for ch in sample if ch.isalpha())
    if (printable / len(sample)) < 0.85 or (alpha / len(sample)) < 0.45:
        return False
    return not _has_excessive_repetition(text)


def is_clean_reasoning_text(text: str, min_chars: int = 80) -> bool:
    if len(text) < min_chars:
        return False
    low = text[:2048].lower()
    if any(m in low for m in _HTML_NOISE_MARKERS) or any(m in low for m in _BOILERPLATE_MARKERS):
        return False
    if low.count("http://") + low.count("https://") >= 5:
        return False
    sample = text[:512]
    printable = sum(
        1
        for ch in sample
        if ch.isalpha() or ch.isspace() or ch in ".,;:!?()-/%'\"0123456789+=*^_{}[]<>~$|\\"
    )
    alpha = sum(1 for ch in sample if ch.isalpha())
    if (printable / len(sample)) < 0.85 or (alpha / len(sample)) < 0.30:
        return False
    return not _has_excessive_repetition(text)


def is_clean_code_text(text: str, min_chars: int = 80) -> bool:
    if len(text) < min_chars:
        return False
    low = text[:1024].lower()
    # Keep HTML markup out of code streams unless truly small examples; block minified JS/HTML dumps
    if "<!doctype" in low or "<html" in low or "</body>" in low:
        return False
    lines = text[:2048].splitlines()
    if lines:
        avg_line = len(text[:2048]) / max(1, len(lines))
        if avg_line > 180 or max((len(l) for l in lines), default=0) > 480:
            return False
    sample = text[:512]
    printable = sum(1 for ch in sample if ch == "\n" or ch == "\t" or (32 <= ord(ch) <= 126))
    non_ws = sum(1 for ch in sample if not ch.isspace())
    return (printable / len(sample)) >= 0.90 and non_ws >= 30 and not _has_excessive_repetition(text)


def load_bps_token_chunks(
    bps_jsonl: Optional[Path], tokenizer: AllstatsBpeTokenizer
) -> List[List[int]]:
    if bps_jsonl is None or not bps_jsonl.exists():
        return []
    chunks: List[List[int]] = []
    with bps_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            txt = str(rec.get("text") or "").strip()
            if len(txt) < 30:
                continue
            ids = tokenizer.encode(txt, add_bos=True, add_eos=True)
            if ids:
                chunks.append(ids)
    return chunks


def _iter_offline_jsonl(path: Path, max_chars_per_doc: int) -> Iterator[str]:
    while True:
        yielded = False
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text") or "").strip()
                if len(txt) >= 30:
                    yielded = True
                    yield txt[:max_chars_per_doc] if max_chars_per_doc > 0 else txt
        if not yielded:
            return


def _extract_row_text(row: Dict[str, Any], text_kind: str) -> str:
    if text_kind == "code":
        return str(row.get("content") or row.get("text") or "").rstrip()
    if text_kind == "reasoning":
        q = str(row.get("query") or row.get("question") or "").strip()
        a = str(row.get("response") or row.get("answer") or "").strip()
        if q and a:
            return f"Pertanyaan / Soal:\n{q}\n\nLangkah penyelesaian:\n{a}"
        return str(row.get("text") or "").strip()
    return str(row.get("text") or "").strip()


def _iter_hf_source(
    repo: str,
    name: Optional[str],
    split: str,
    skip_docs: int,
    max_chars_per_doc: int,
    is_code: bool = False,
    text_kind: str = "text",
) -> Iterator[Tuple[int, str]]:
    from datasets import load_dataset

    kind = "code" if is_code else text_kind
    kwargs: Dict[str, Any] = {"split": split, "streaming": True}
    ds = load_dataset(repo, name, **kwargs) if name else load_dataset(repo, **kwargs)
    if skip_docs > 0 and hasattr(ds, "skip"):
        ds = ds.skip(skip_docs)
        doc_idx = skip_docs
    else:
        doc_idx = 0
    for row in ds:
        txt = _extract_row_text(row, kind)
        doc_idx += 1
        if kind == "code":
            ok = is_clean_code_text(txt)
        elif kind == "reasoning":
            ok = is_clean_reasoning_text(txt)
        else:
            ok = is_clean_indonesian_text(txt)
        if not ok:
            continue
        if max_chars_per_doc > 0 and len(txt) > max_chars_per_doc:
            # Split long clean articles/files into bounded chunks so full text contributes.
            for start in range(0, len(txt), max_chars_per_doc):
                seg = txt[start : start + max_chars_per_doc]
                if kind != "code":
                    seg = seg.strip()
                if len(seg) >= (80 if kind == "code" else 120):
                    yield doc_idx, seg
        else:
            yield doc_idx, txt


def _write_state_atomic(state_path: Path, state: Dict[str, Any]) -> None:
    tmp = state_path.with_suffix(".state.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)


def _batched_encode(
    texts: List[str],
    tokenizer: AllstatsBpeTokenizer,
    pool: Optional[ProcessPoolExecutor],
) -> List[List[int]]:
    if pool is None or len(texts) < 16:
        return [tokenizer.encode(t, add_bos=True, add_eos=True) for t in texts]
    n_workers = getattr(pool, "_max_workers", 2)
    step = max(8, (len(texts) + n_workers - 1) // n_workers)
    slices = [texts[i : i + step] for i in range(0, len(texts), step)]
    out: List[List[int]] = []
    for part in pool.map(_encode_batch_worker, slices):
        out.extend(part)
    return out


def build_streaming_tokens(args: argparse.Namespace) -> None:
    bpe_path = Path(args.tokenizer)
    tokenizer = AllstatsBpeTokenizer(bpe_path)
    typecode = "H" if tokenizer.vocab_size <= 65535 else "I"
    dtype_name = "uint16" if typecode == "H" else "uint32"
    item_bytes = 2 if typecode == "H" else 4

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_tokens.bin"
    val_bin = out_dir / "val_tokens.bin"
    state_path = out_dir / "train_tokens.state.json"

    state: Dict[str, Any] = {
        "vocab_size": int(tokenizer.vocab_size),
        "dtype": dtype_name,
        "target_tokens": int(args.target_tokens),
        "val_target_tokens": int(args.val_tokens),
        "tokens_written": 0,
        "val_tokens_written": 0,
        "source_index": 0,
        "docs_seen_in_source": 0,
        "code_source_index": 0,
        "code_docs_seen": 0,
        "code_tokens_written": 0,
        "edu_source_index": 0,
        "edu_docs_seen": 0,
        "edu_tokens_written": 0,
        "reason_source_index": 0,
        "reason_docs_seen": 0,
        "reason_tokens_written": 0,
        "bps_docs_interleaved": 0,
        "completed": False,
    }

    if state_path.exists() and train_bin.exists():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            loaded.get("vocab_size") == tokenizer.vocab_size
            and loaded.get("dtype") == dtype_name
        ):
            state.update(loaded)
            state["target_tokens"] = int(args.target_tokens)
            state["val_target_tokens"] = int(args.val_tokens)
            expected_train_bytes = int(state["tokens_written"]) * item_bytes
            actual_train_bytes = train_bin.stat().st_size
            if actual_train_bytes != expected_train_bytes:
                # Truncate trailing partial flush back to committed token boundary.
                with train_bin.open("r+b") as tf:
                    tf.truncate(min(actual_train_bytes, expected_train_bytes))
                state["tokens_written"] = train_bin.stat().st_size // item_bytes
            if val_bin.exists():
                expected_val_bytes = int(state["val_tokens_written"]) * item_bytes
                actual_val_bytes = val_bin.stat().st_size
                if actual_val_bytes != expected_val_bytes:
                    with val_bin.open("r+b") as vf:
                        vf.truncate(min(actual_val_bytes, expected_val_bytes))
                    state["val_tokens_written"] = val_bin.stat().st_size // item_bytes
            state["completed"] = (
                int(state["tokens_written"]) >= int(args.target_tokens)
                and int(state["val_tokens_written"]) >= int(args.val_tokens)
            )
            print(
                f"[Resume Token Builder] {int(state['tokens_written']):,}/{int(args.target_tokens):,} "
                f"train tokens, {int(state['val_tokens_written']):,}/{int(args.val_tokens):,} val tokens",
                flush=True,
            )
        else:
            print("[Warn] Tokenizer/dtype berubah, membangun ulang .bin dari awal...", flush=True)
            train_bin.unlink(missing_ok=True)
            val_bin.unlink(missing_ok=True)

    if state["completed"]:
        print(
            f"[Token Builder] Target tercapai! train={int(state['tokens_written']):,} tokens "
            f"({train_bin.stat().st_size / (1024**3):.2f} GB) | val={int(state['val_tokens_written']):,} tokens.",
            flush=True,
        )
        return

    bps_chunks = load_bps_token_chunks(
        Path(args.bps_jsonl) if args.bps_jsonl else None, tokenizer
    )
    bps_val_chunks = load_bps_token_chunks(
        Path(args.bps_val_jsonl) if args.bps_val_jsonl else None, tokenizer
    )
    rng = random.Random(args.seed + int(state["tokens_written"]))
    if bps_chunks:
        print(f"  [BPS Pool] {len(bps_chunks):,} train chunks siap disisipkan (ratio={args.bps_ratio:.2f})", flush=True)

    t_start = time.perf_counter()
    start_tokens = int(state["tokens_written"])
    pass_tokens = 0
    next_save_at = start_tokens + max(1, int(args.save_every_tokens))
    next_log_at = start_tokens + max(1, min(int(args.save_every_tokens), int(args.target_tokens) // 40))

    workers = max(1, int(args.workers))
    pool_ctx: Optional[ProcessPoolExecutor] = (
        ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(bpe_path),))
        if workers > 1
        else None
    )

    train_buf = array.array(typecode)
    val_buf = array.array(typecode)
    bps_idx = int(state.get("bps_docs_interleaved", 0)) % max(1, len(bps_chunks))
    bps_val_idx = 0

    def flush_buffers(tf: Any, vf: Any, force_state: bool = False) -> None:
        nonlocal next_save_at
        if train_buf:
            train_buf.tofile(tf)
            tf.flush()
            state["tokens_written"] = int(state["tokens_written"]) + len(train_buf)
            del train_buf[:]
        if val_buf:
            val_buf.tofile(vf)
            vf.flush()
            state["val_tokens_written"] = int(state["val_tokens_written"]) + len(val_buf)
            del val_buf[:]
        if force_state or int(state["tokens_written"]) >= next_save_at:
            _write_state_atomic(state_path, state)
            next_save_at = int(state["tokens_written"]) + max(1, int(args.save_every_tokens))

    def append_bps_interleave(token_target_budget: int) -> None:
        nonlocal bps_idx
        if not bps_chunks or args.bps_ratio <= 0.0:
            return
        added = 0
        while added < token_target_budget:
            c = bps_chunks[bps_idx % len(bps_chunks)]
            train_buf.extend(c)
            added += len(c)
            bps_idx += 1
            state["bps_docs_interleaved"] = int(state["bps_docs_interleaved"]) + 1

    try:
        with train_bin.open("ab") as tf, val_bin.open("ab") as vf:
            # Ensure initial BPS val coverage so val_tokens reaches target reliably.
            while (
                int(state["val_tokens_written"]) + len(val_buf) < int(args.val_tokens) // 4
                and bps_val_chunks
            ):
                c = bps_val_chunks[bps_val_idx % len(bps_val_chunks)]
                val_buf.extend(c)
                bps_val_idx += 1
                if bps_val_idx >= len(bps_val_chunks):
                    break

            def process_text_batch(
                batch_texts: List[str], src_doc_pos: int, stream_kind: str = "id"
            ) -> bool:
                nonlocal pass_tokens, next_log_at
                state_key_map = {
                    "code": ("code_docs_seen", "code_tokens_written"),
                    "edu": ("edu_docs_seen", "edu_tokens_written"),
                    "reasoning": ("reason_docs_seen", "reason_tokens_written"),
                    "id": ("docs_seen_in_source", None),
                }
                doc_k, tok_k = state_key_map[stream_kind]
                state[doc_k] = src_doc_pos
                encoded_list = _batched_encode(batch_texts, tokenizer, pool_ctx)
                stream_tok_added = 0
                for seq in encoded_list:
                    cur_tr_now = int(state["tokens_written"]) + len(train_buf)
                    cur_va_now = int(state["val_tokens_written"]) + len(val_buf)
                    need_val = cur_va_now < int(args.val_tokens)
                    if need_val and (cur_tr_now >= int(args.target_tokens) or rng.random() < 0.04):
                        val_buf.extend(seq)
                    elif cur_tr_now < int(args.target_tokens):
                        train_buf.extend(seq)
                        stream_tok_added += len(seq)

                if tok_k is not None:
                    state[tok_k] = int(state.get(tok_k, 0)) + stream_tok_added
                elif args.bps_ratio > 0.0 and bps_chunks and stream_tok_added > 0:
                    aux_ratio = (
                        max(0.0, float(args.code_ratio))
                        + max(0.0, float(args.edu_ratio))
                        + max(0.0, float(args.reasoning_ratio))
                    )
                    id_share = max(0.05, 1.0 - float(args.bps_ratio) - aux_ratio)
                    bps_budget = int(stream_tok_added * (float(args.bps_ratio) / id_share))
                    rem_budget = max(0, int(args.target_tokens) - (int(state["tokens_written"]) + len(train_buf)))
                    append_bps_interleave(min(bps_budget, rem_budget))

                cur_train = int(state["tokens_written"]) + len(train_buf)
                pass_tokens = cur_train - start_tokens
                if len(train_buf) >= 262_144 or cur_train >= int(args.target_tokens):
                    flush_buffers(tf, vf, force_state=(cur_train >= next_save_at))

                if cur_train >= next_log_at or cur_train >= int(args.target_tokens):
                    dt = max(time.perf_counter() - t_start, 1e-6)
                    tok_s = pass_tokens / dt
                    rem = max(0, int(args.target_tokens) - cur_train)
                    eta = rem / max(tok_s, 1.0)
                    mb = (cur_train * item_bytes) / (1024 * 1024)
                    pct = (100.0 * min(cur_train, int(args.target_tokens))) / max(1, int(args.target_tokens))
                    code_m = int(state.get("code_tokens_written", 0)) / 1_000_000.0
                    edu_m = int(state.get("edu_tokens_written", 0)) / 1_000_000.0
                    rsn_m = int(state.get("reason_tokens_written", 0)) / 1_000_000.0
                    print(
                        f"  [StreamBin] {fmt_bar(cur_train, int(args.target_tokens))} {pct:5.1f}% "
                        f"({cur_train:,}/{int(args.target_tokens):,} tok, {mb:.1f} MB) | "
                        f"code={code_m:.1f}M edu={edu_m:.1f}M rsn={rsn_m:.1f}M | "
                        f"val={int(state['val_tokens_written']) + len(val_buf):,} | {tok_s:,.0f} tok/s | ETA {eta/60.0:.1f}m",
                        flush=True,
                    )
                    next_log_at = cur_train + max(1, min(int(args.save_every_tokens), int(args.target_tokens) // 40))

                if args.max_pass_tokens > 0 and pass_tokens >= int(args.max_pass_tokens):
                    return True
                if cur_train >= int(args.target_tokens) and (int(state["val_tokens_written"]) + len(val_buf)) >= int(args.val_tokens):
                    return True
                return False

            def _aux_chunk_generator(
                kind: str,
                sources: List[Tuple[str, Optional[str], str]],
                src_idx_key: str,
                docs_key: str,
                offline_path: Optional[Path],
            ) -> Iterator[Tuple[int, str]]:
                if offline_path is not None and offline_path.exists():
                    for idx_c, txt in enumerate(_iter_offline_jsonl(offline_path, args.max_chars_per_doc), 1):
                        yield idx_c, txt
                    return
                for s_idx in range(int(state.get(src_idx_key, 0)), len(sources)):
                    repo, name, split = sources[s_idx]
                    skip_c = int(state.get(docs_key, 0)) if s_idx == int(state.get(src_idx_key, 0)) else 0
                    state[src_idx_key] = s_idx
                    print(f"[Token Builder] Stream {kind} {s_idx + 1}/{len(sources)}: {repo} ({name or 'default'}, skip={skip_c:,})...", flush=True)
                    try:
                        for doc_pos, seg in _iter_hf_source(repo, name, split, skip_c, args.max_chars_per_doc, text_kind=kind):
                            yield doc_pos, seg
                    except Exception as exc:
                        print(f"  [Warn] Sumber {kind} {repo} terhenti ({exc}), lanjut sumber berikutnya...", flush=True)
                    state[docs_key] = 0

            aux_streams: List[Dict[str, Any]] = []
            for kind, ratio, hf_srcs, si_key, di_key, tk_key, off_arg in (
                ("code", args.code_ratio, CODE_HF_SOURCES, "code_source_index", "code_docs_seen", "code_tokens_written", args.offline_code_jsonl),
                ("edu", args.edu_ratio, EDU_HF_SOURCES, "edu_source_index", "edu_docs_seen", "edu_tokens_written", args.offline_edu_jsonl),
                ("reasoning", args.reasoning_ratio, REASON_HF_SOURCES, "reason_source_index", "reason_docs_seen", "reason_tokens_written", args.offline_reasoning_jsonl),
            ):
                if ratio > 0.0:
                    off_p = Path(off_arg) if off_arg else None
                    aux_streams.append(
                        {
                            "kind": kind,
                            "ratio": float(ratio),
                            "docs_key": di_key,
                            "tok_key": tk_key,
                            "iter": _aux_chunk_generator(kind, hf_srcs, si_key, di_key, off_p),
                            "exhausted": False,
                        }
                    )

            def maybe_interleave_aux() -> bool:
                while True:
                    cur_tr = max(1, int(state["tokens_written"]) + len(train_buf))
                    best_cfg = None
                    best_deficit = 0.0
                    for st_cfg in aux_streams:
                        if st_cfg["exhausted"]:
                            continue
                        cur_aux = int(state.get(st_cfg["tok_key"], 0))
                        deficit = st_cfg["ratio"] - (cur_aux / cur_tr)
                        if deficit > best_deficit:
                            best_deficit = deficit
                            best_cfg = st_cfg
                    if best_cfg is None:
                        return False
                    cbatch: List[str] = []
                    c_last = int(state.get(best_cfg["docs_key"], 0))
                    try:
                        for _ in range(args.batch_docs):
                            c_last, c_txt = next(best_cfg["iter"])
                            cbatch.append(c_txt)
                    except StopIteration:
                        best_cfg["exhausted"] = True
                    if cbatch and process_text_batch(cbatch, c_last, stream_kind=best_cfg["kind"]):
                        return True

            if args.no_hf:
                off_path = Path(args.offline_jsonl) if args.offline_jsonl else Path(args.bps_jsonl)
                print(f"[Token Builder] Mode offline lokal dari {off_path}...", flush=True)
                batch: List[str] = []
                for idx_off, txt in enumerate(_iter_offline_jsonl(off_path, args.max_chars_per_doc), 1):
                    batch.append(txt)
                    if len(batch) >= args.batch_docs:
                        stop = process_text_batch(batch, idx_off, stream_kind="id")
                        batch.clear()
                        if stop or maybe_interleave_aux():
                            break
                if batch and not (
                    (args.max_pass_tokens > 0 and pass_tokens >= int(args.max_pass_tokens))
                    or (int(state["tokens_written"]) + len(train_buf) >= int(args.target_tokens))
                ):
                    process_text_batch(batch, int(state["docs_seen_in_source"]) + len(batch), stream_kind="id")
                    maybe_interleave_aux()
            else:
                id_sources = DEFAULT_HF_SOURCES[:1] if args.preset == "midtrain" else DEFAULT_HF_SOURCES
                for src_i in range(int(state["source_index"]), len(id_sources)):
                    repo, name, split = id_sources[src_i]
                    skip_n = int(state["docs_seen_in_source"]) if src_i == int(state["source_index"]) else 0
                    state["source_index"] = src_i
                    print(
                        f"[Token Builder] Streaming sumber {src_i + 1}/{len(id_sources)}: "
                        f"{repo} ({name or 'default'}, skip={skip_n:,})...",
                        flush=True,
                    )
                    batch = []
                    stopped_early = False
                    try:
                        last_pos = skip_n
                        for doc_pos, txt in _iter_hf_source(repo, name, split, skip_n, args.max_chars_per_doc):
                            last_pos = doc_pos
                            batch.append(txt)
                            if len(batch) >= args.batch_docs:
                                stopped_early = process_text_batch(batch, doc_pos, stream_kind="id")
                                batch.clear()
                                if stopped_early or maybe_interleave_aux():
                                    stopped_early = True
                                    break
                        if batch and not stopped_early:
                            stopped_early = process_text_batch(batch, last_pos, stream_kind="id") or maybe_interleave_aux()
                    except Exception as exc:
                        print(f"  [Warn] Sumber {repo} terhenti ({exc}), lanjut sumber berikutnya...", flush=True)
                        if batch:
                            stopped_early = process_text_batch(batch, int(state["docs_seen_in_source"]), stream_kind="id")
                    if stopped_early:
                        break
                    state["docs_seen_in_source"] = 0

                # Top up val buffer if needed and fill remaining target from BPS if all HF streams ended early.
                while (int(state["val_tokens_written"]) + len(val_buf)) < int(args.val_tokens) and bps_val_chunks:
                    val_buf.extend(bps_val_chunks[bps_val_idx % len(bps_val_chunks)])
                    bps_val_idx += 1
                while (int(state["tokens_written"]) + len(train_buf)) < int(args.target_tokens) and bps_chunks:
                    c = bps_chunks[bps_idx % len(bps_chunks)]
                    train_buf.extend(c)
                    bps_idx += 1
                    state["bps_docs_interleaved"] = int(state["bps_docs_interleaved"]) + 1

            flush_buffers(tf, vf, force_state=True)
            state["completed"] = (
                int(state["tokens_written"]) >= int(args.target_tokens)
                and int(state["val_tokens_written"]) >= int(args.val_tokens)
            )
            _write_state_atomic(state_path, state)
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    print(
        f"[Token Builder] Selesai sesi: train={int(state['tokens_written']):,}/{int(args.target_tokens):,} tok "
        f"({train_bin.stat().st_size / (1024 * 1024):.2f} MB), "
        f"val={int(state['val_tokens_written']):,} tok | completed={state['completed']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Allstats Streaming Binary Token Builder (uint16/uint32)")
    parser.add_argument("--preset", choices=["pretrain", "midtrain"], default="pretrain")
    parser.add_argument("--tokenizer", default="checkpoints/bpe_v0.2.json")
    parser.add_argument("--out-dir", default="data/pretrain_tokens")
    parser.add_argument("--target-tokens", type=int, default=0, help="0 uses preset default (2.2B pretrain / 1.2B midtrain)")
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--bps-jsonl", default="data/processed/allstats_v0.2/train.jsonl")
    parser.add_argument("--bps-val-jsonl", default="data/processed/allstats_v0.2/validation.jsonl")
    parser.add_argument("--bps-ratio", type=float, default=-1.0, help="Fraction of BPS tokens (<0 uses preset default)")
    parser.add_argument("--code-ratio", type=float, default=-1.0, help="Fraction of source code tokens (<0 uses preset default)")
    parser.add_argument("--edu-ratio", type=float, default=-1.0, help="Fraction of Cosmopedia/FineWeb-Edu tokens (<0 uses preset default)")
    parser.add_argument("--reasoning-ratio", type=float, default=-1.0, help="Fraction of MetaMathQA CoT tokens (<0 uses preset default)")
    parser.add_argument("--offline-code-jsonl", default="", help="Optional code JSONL path when --no-hf is used")
    parser.add_argument("--offline-edu-jsonl", default="", help="Optional edu JSONL path when --no-hf is used")
    parser.add_argument("--offline-reasoning-jsonl", default="", help="Optional reasoning JSONL path when --no-hf is used")
    parser.add_argument("--save-every-tokens", type=int, default=5_000_000)
    parser.add_argument("--batch-docs", type=int, default=128)
    parser.add_argument("--max-chars-per-doc", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-hf", action="store_true", help="Skip HuggingFace streams and use --offline-jsonl/--bps-jsonl only")
    parser.add_argument("--offline-jsonl", default="", help="Optional JSONL path when --no-hf is used")
    parser.add_argument("--max-pass-tokens", type=int, default=0, help="Optional cap per run for incremental resume tests")
    args = parser.parse_args()
    if args.preset == "midtrain":
        if args.target_tokens <= 0:
            args.target_tokens = 1_200_000_000
        if args.bps_ratio < 0:
            args.bps_ratio = 0.40
        if args.edu_ratio < 0:
            args.edu_ratio = 0.18
        if args.reasoning_ratio < 0:
            args.reasoning_ratio = 0.12
        if args.code_ratio < 0:
            args.code_ratio = 0.15
    else:
        if args.target_tokens <= 0:
            args.target_tokens = 2_200_000_000
        if args.bps_ratio < 0:
            args.bps_ratio = 0.08
        if args.edu_ratio < 0:
            args.edu_ratio = 0.0
        if args.reasoning_ratio < 0:
            args.reasoning_ratio = 0.0
        if args.code_ratio < 0:
            args.code_ratio = 0.0
    build_streaming_tokens(args)


if __name__ == "__main__":
    main()
