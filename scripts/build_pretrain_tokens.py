#!/usr/bin/env python3
"""
Allstats AI — Resume-Safe Streaming Token Builder (`uint16`/`uint32` `.bin`).

Streams large-scale public Indonesian corpora (`wikimedia/wikipedia`,
`HuggingFaceFW/fineweb-2` `ind_Latn`, `allenai/c4` `id`) or local offline JSONL,
interleaves official BPS records (`--bps-jsonl`), encodes with
`AllstatsBpeTokenizer` (`bpe_v0.2.json`), and writes directly to binary
`uint16`/`uint32` `.bin` files ready for zero-copy `np.memmap` pre-training in
`scripts/train_gpu_llm.py --train-bin`.

Default `--target-tokens 2_200_000_000` (Chinchilla 20:1 for `small` ~110M, ~4.4 GB `.bin`).
"""

from __future__ import annotations

import argparse
import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple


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
    ("bigcode/the-stack-smol-xl", None, "train"),
]

EDU_HF_SOURCES: List[Tuple[str, Optional[str], str]] = [
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train"),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train"),
    ("HuggingFaceFW/fineweb-edu", None, "train"),
]

REASON_HF_SOURCES: List[Tuple[str, Optional[str], str]] = [
    ("HuggingFaceTB/finemath", "finemath-4plus", "train"),
    ("open-web-math/open-web-math", None, "train"),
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
_RE_NIK_16 = re.compile(r"(?<!\d)\d{16}(?!\d)")
_RE_PHONE_ID = re.compile(r"(?<!\d)(?:\+62|62|0)8[1-9]\d{7,10}(?!\d)")
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def _redact_non_bps_email(match: re.Match[str]) -> str:
    addr = match.group(0)
    return addr if addr.lower().endswith("bps.go.id") else "[REDACTED_EMAIL]"


def _sanitize_text_pii(text: str) -> str:
    """Scrubs 16-digit IDs, Indonesian mobile numbers, and non-BPS emails before tokenization."""
    if not text:
        return text
    text = _RE_NIK_16.sub("[REDACTED_16DIGIT]", text)
    text = _RE_PHONE_ID.sub("[REDACTED_PHONE]", text)
    if "@" in text:
        text = _RE_EMAIL.sub(_redact_non_bps_email, text)
    return text


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _doc_text_digest(text: str) -> bytes:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=16).digest()


def _doc_id_digest(doc_id: str) -> bytes:
    return hashlib.blake2b(f"id:{doc_id}".encode("utf-8", errors="ignore"), digest_size=16).digest()


def _norm_split(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw).strip().lower()
    if s in ("val", "valid", "validation", "dev"):
        return "validation"
    if s in ("train", "tr"):
        return "train"
    if s == "test":
        return "test"
    return ""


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


def _extract_row_text(row: Dict[str, Any], text_kind: str) -> str:
    if text_kind == "code":
        raw = str(row.get("content") or row.get("text") or "").rstrip()
    elif text_kind == "reasoning":
        q = str(row.get("query") or row.get("question") or "").strip()
        a = str(row.get("response") or row.get("answer") or "").strip()
        raw = f"Pertanyaan / Soal:\n{q}\n\nLangkah penyelesaian:\n{a}" if (q and a) else str(row.get("text") or "").strip()
    else:
        raw = str(row.get("text") or "").strip()
    return _sanitize_text_pii(raw)


def _chunk_text(txt: str, max_chars_per_doc: int, kind: str, min_len: Optional[int] = None) -> List[str]:
    eff_min = min_len if min_len is not None else (30 if kind in ("bps", "offline") else (80 if kind in ("code", "reasoning") else 120))
    if max_chars_per_doc <= 0 or len(txt) <= max_chars_per_doc:
        return [txt] if len(txt) >= eff_min else []
    chunks: List[str] = []
    for start in range(0, len(txt), max_chars_per_doc):
        seg = txt[start : start + max_chars_per_doc]
        if kind != "code":
            seg = seg.strip()
        if len(seg) >= eff_min:
            chunks.append(seg)
    return chunks


def _count_unique_offline_docs(path: Path, cap: int = 2) -> int:
    seen: set[bytes] = set()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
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
            txt = str(rec.get("text") or "").strip()
            if len(txt) < 30:
                continue
            seen.add(_doc_text_digest(txt))
            if len(seen) >= cap:
                return len(seen)
    return len(seen)


def _doc_split_for_local(
    rec: Dict[str, Any],
    txt_digest: bytes,
    has_independent_val: bool,
    allow_auto_split: bool,
    default_split: str = "train",
    val_frac: float = 0.05,
) -> str:
    explicit = _norm_split(rec.get("split"))
    if explicit:
        return explicit
    if has_independent_val or not allow_auto_split:
        return default_split
    fam = str(rec.get("family_id") or rec.get("document_id") or "").strip()
    key_bytes = hashlib.blake2b(fam.encode("utf-8"), digest_size=4).digest() if fam else txt_digest[:4]
    bucket = int.from_bytes(key_bytes, "big") % 10000
    return "validation" if bucket < int(round(val_frac * 10000)) else "train"


class SeenDigestStore:
    """Persistent exact-dedup digest store backed by an append-only 16-byte binary log."""

    def __init__(self, bin_path: Path) -> None:
        self.bin_path = bin_path
        self.digests: set[bytes] = set()
        self.count = 0

    def load_or_truncate(self, expected_count: int) -> None:
        if not self.bin_path.exists():
            self.digests.clear()
            self.count = 0
            return
        expected_bytes = expected_count * 16
        actual_bytes = self.bin_path.stat().st_size
        if actual_bytes != expected_bytes:
            with self.bin_path.open("r+b") as f:
                f.truncate(min(actual_bytes, expected_bytes))
        raw = self.bin_path.read_bytes()
        n = len(raw) // 16
        self.digests = {raw[i * 16 : (i + 1) * 16] for i in range(n)}
        self.count = n

    def add_and_flush(self, new_digests: List[bytes]) -> None:
        if not new_digests:
            return
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        with self.bin_path.open("ab") as f:
            for d in new_digests:
                if len(d) == 16:
                    f.write(d)
                    self.count += 1


def _write_state_atomic(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_name(f".{state_path.name}.tmp")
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


def _encode_rng_state(rng: random.Random) -> List[Any]:
    ver, internal, gauss = rng.getstate()
    return [ver, list(internal), gauss]


def _decode_rng_state(raw: Any) -> Tuple[Any, ...]:
    return (raw[0], tuple(raw[1]), raw[2])


def _iter_local_jsonl_chunks(
    path: Path,
    kind: str,
    target_split: str,
    max_chars_per_doc: int,
    start_wrap: int,
    start_doc_offset: int,
    start_chunk_idx: int,
    allow_wrap: bool,
    has_independent_val: bool,
    allow_auto_split: bool,
    other_split_seen: set[bytes],
    global_seen: Optional[SeenDigestStore],
) -> Iterator[Tuple[int, int, int, int, str, List[bytes]]]:
    """
    Streams chunks from a local JSONL file starting at exact (wrap_round, doc_offset, chunk_idx).
    Document-level deduplication and split filtering happen BEFORE chunking or repeating.
    Yields (source_index=0, wrap_round, doc_offset, chunk_idx, text, new_digests_on_first_chunk).
    """
    wrap = start_wrap
    doc_start = start_doc_offset
    chunk_start = start_chunk_idx

    while True:
        round_seen: set[bytes] = set()
        yielded_this_round = False
        doc_idx = -1
        with path.open("r", encoding="utf-8", errors="ignore") as f:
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
                doc_idx += 1
                txt = _extract_row_text(rec, "code" if kind == "code" else ("reasoning" if kind == "reasoning" else "text"))
                if len(txt) < 30:
                    if doc_idx >= doc_start:
                        chunk_start = 0
                    continue
                if kind == "code" and not is_clean_code_text(txt, min_chars=30):
                    if doc_idx >= doc_start:
                        chunk_start = 0
                    continue
                if kind == "reasoning" and not is_clean_reasoning_text(txt, min_chars=30):
                    if doc_idx >= doc_start:
                        chunk_start = 0
                    continue

                txt_dig = _doc_text_digest(txt)
                doc_id = str(rec.get("document_id") or "").strip()
                id_dig = _doc_id_digest(doc_id) if doc_id else b""

                # Never emit a document that belongs to the opposite split.
                if txt_dig in other_split_seen or (id_dig and id_dig in other_split_seen):
                    if doc_idx >= doc_start:
                        chunk_start = 0
                    continue

                doc_split = _doc_split_for_local(
                    rec,
                    txt_dig,
                    has_independent_val=has_independent_val,
                    allow_auto_split=allow_auto_split,
                    default_split=target_split if has_independent_val else "train",
                )
                if doc_split != target_split:
                    if doc_idx >= doc_start:
                        chunk_start = 0
                    continue

                if txt_dig in round_seen or (id_dig and id_dig in round_seen):
                    if doc_idx >= doc_start:
                        chunk_start = 0
                    continue
                round_seen.add(txt_dig)
                if id_dig:
                    round_seen.add(id_dig)

                if doc_idx < doc_start:
                    continue

                resuming_mid_doc = (wrap == start_wrap and doc_idx == start_doc_offset and chunk_start > 0)
                new_digs: List[bytes] = []
                if wrap == 0 and global_seen is not None and not resuming_mid_doc:
                    if txt_dig in global_seen.digests or (id_dig and id_dig in global_seen.digests):
                        chunk_start = 0
                        continue
                    new_digs.append(txt_dig)
                    if id_dig:
                        new_digs.append(id_dig)

                chunks = _chunk_text(txt, max_chars_per_doc, kind, min_len=30)
                if not chunks:
                    chunk_start = 0
                    continue
                c0 = chunk_start if doc_idx == doc_start else 0
                for c_idx in range(c0, len(chunks)):
                    yielded_this_round = True
                    yield (0, wrap, doc_idx, c_idx, chunks[c_idx], new_digs if c_idx == c0 else [])
                chunk_start = 0

        if not allow_wrap or not yielded_this_round:
            return
        wrap += 1
        doc_start = 0
        chunk_start = 0


def _open_hf_dataset_pruned(load_dataset_fn: Any, repo: str, name: Optional[str], split: str, kind: str) -> Any:
    """Opens HF streaming dataset, pruning unused metadata columns when schema matches."""
    if kind == "reasoning":
        cols: Optional[List[str]] = ["query", "response"] if "metamath" in repo.lower() else ["text"]
    else:
        cols = {"text": ["text"], "edu": ["text"], "code": ["content"]}.get(kind)
    kwargs: Dict[str, Any] = {"split": split, "streaming": True}
    if cols:
        try:
            return load_dataset_fn(repo, name, columns=cols, **kwargs) if name else load_dataset_fn(repo, columns=cols, **kwargs)
        except Exception:
            pass
    return load_dataset_fn(repo, name, **kwargs) if name else load_dataset_fn(repo, **kwargs)


def _seek_hf_parquet_dataset(
    ds: Any,
    s_idx: int,
    skip_n: int,
    shard_rows_cache: Optional[Dict[str, int]],
) -> Tuple[Any, bool]:
    """Jumps directly to target Parquet shard + row group using footer metadata instead of downloading skipped GBs."""
    if skip_n <= 0:
        return ds, True
    if skip_n < 2000:
        return (ds.skip(skip_n) if hasattr(ds, "skip") else ds), False
    ex = getattr(ds, "_ex_iterable", None)
    while ex is not None and hasattr(ex, "ex_iterable"):
        ex = ex.ex_iterable
    kw = getattr(ex, "kwargs", None)
    if not isinstance(kw, dict) or not kw.get("files") or "row_groups_list" not in kw:
        return (ds.skip(skip_n) if hasattr(ds, "skip") else ds), False
    files = list(kw["files"])
    rgl = list(kw["row_groups_list"])
    if len(files) != len(rgl) or not all(isinstance(f, str) and f.endswith(".parquet") for f in files):
        return (ds.skip(skip_n) if hasattr(ds, "skip") else ds), False

    import pyarrow.parquet as pq

    hf_fs = None
    rem = skip_n
    t0 = time.perf_counter()
    for fidx, f_url in enumerate(files):
        ck = f"{s_idx}:{fidx}"
        cached_rows = int(shard_rows_cache[ck]) if (shard_rows_cache is not None and ck in shard_rows_cache) else None
        if cached_rows is not None and rem >= cached_rows:
            rem -= cached_rows
            continue
        if f_url.startswith("hf://"):
            if hf_fs is None:
                from huggingface_hub import HfFileSystem
                hf_fs = HfFileSystem()
            fp_cm = hf_fs.open(f_url[5:], "rb")
        else:
            fp_cm = open(f_url, "rb")
        with fp_cm as fp:
            pf = pq.ParquetFile(fp)
            nrows = int(pf.metadata.num_rows)
            if shard_rows_cache is not None:
                shard_rows_cache[ck] = nrows
            if rem >= nrows:
                rem -= nrows
                continue
            cum = 0
            rg_start = 0
            for rg in range(pf.num_row_groups):
                rgn = int(pf.metadata.row_group(rg).num_rows)
                if cum + rgn > rem:
                    rg_start = rg
                    break
                cum += rgn
            in_rg = rem - cum
            kw["files"] = files[fidx:]
            orig_rgl = rgl[fidx]
            rg_subset = list(range(rg_start, pf.num_row_groups)) if orig_rgl is None else [r for r in orig_rgl if r >= rg_start]
            kw["row_groups_list"] = [rg_subset] + rgl[fidx + 1 :]
            if in_rg > 0 and hasattr(ds, "skip"):
                ds = ds.skip(in_rg)
            print(
                f"  [Fast Seek] shard={fidx}/{len(files)} rg={rg_start}/{pf.num_row_groups} "
                f"in_rg={in_rg:,} (lewati {skip_n:,} rows dalam {time.perf_counter() - t0:.2f}s)",
                flush=True,
            )
            return ds, True
    kw["files"] = []
    kw["row_groups_list"] = []
    return ds, True


def _iter_hf_source_chunks(
    sources: List[Tuple[str, Optional[str], str]],
    kind: str,
    max_chars_per_doc: int,
    start_source_idx: int,
    start_doc_offset: int,
    start_chunk_idx: int,
    global_seen: SeenDigestStore,
    other_split_seen: set[bytes],
    target_split: str = "train",
    val_holdout_frac: float = 0.04,
    shard_rows_cache: Optional[Dict[str, int]] = None,
    source_cursors: Optional[Dict[str, Dict[str, Any]]] = None,
    interleave_batch: int = 24,
) -> Iterator[Tuple[int, int, int, int, str, List[bytes]]]:
    """Interleaves chunks round-robin across HF sources so secondary sources are never starved."""
    from datasets import load_dataset

    def _single_source_iter(s_idx: int, skip_n: int, c0_first: int) -> Iterator[Tuple[int, int, int, int, str, List[bytes]]]:
        repo, name, split = sources[s_idx]
        print(
            f"[Token Builder] Stream {kind} {s_idx + 1}/{len(sources)}: {repo} ({name or 'default'}, skip={skip_n:,})...",
            flush=True,
        )
        try:
            t_conn = time.perf_counter()
            ds = _open_hf_dataset_pruned(load_dataset, repo, name, split, kind)
            n_sh = getattr(ds, "num_shards", "?")
            print(f"  [Token Builder] Metadata {repo} siap dalam {time.perf_counter() - t_conn:.1f}s (shards={n_sh}).", flush=True)
            if skip_n > 0:
                try:
                    ds, _ = _seek_hf_parquet_dataset(ds, s_idx, skip_n, shard_rows_cache)
                except Exception as seek_exc:
                    print(f"  [Warn] Fast Parquet seek gagal ({seek_exc}), fallback ds.skip({skip_n:,})...", flush=True)
                    if hasattr(ds, "skip"):
                        ds = ds.skip(skip_n)
                doc_idx = skip_n - 1 if hasattr(ds, "skip") else -1
            else:
                doc_idx = -1
            first_row_logged = False
            for row in ds:
                if not first_row_logged:
                    print(f"  [Token Builder] Stream {kind} {repo} terhubung (row pertama diterima).", flush=True)
                    first_row_logged = True
                doc_idx += 1
                if doc_idx < skip_n:
                    continue
                txt = _extract_row_text(row, kind)
                if kind == "code":
                    ok = is_clean_code_text(txt)
                elif kind in ("reasoning", "edu"):
                    ok = is_clean_reasoning_text(txt)
                else:
                    ok = is_clean_indonesian_text(txt)
                if not ok:
                    c0_first = 0
                    continue

                txt_dig = _doc_text_digest(txt)
                resuming_mid_doc = (doc_idx == skip_n and c0_first > 0)
                if not resuming_mid_doc and (txt_dig in other_split_seen or txt_dig in global_seen.digests):
                    c0_first = 0
                    continue

                # Assign document split BEFORE chunking so all chunks stay in the same split across all HF kinds.
                bucket = int.from_bytes(txt_dig[:4], "big") % 10000
                doc_split = "validation" if bucket < int(round(val_holdout_frac * 10000)) else "train"
                if doc_split != target_split:
                    c0_first = 0
                    continue

                chunks = _chunk_text(txt, max_chars_per_doc, kind, min_len=30)
                if not chunks:
                    c0_first = 0
                    continue
                c0 = c0_first if doc_idx == skip_n else 0
                for c_idx in range(c0, len(chunks)):
                    yield (s_idx, 0, doc_idx, c_idx, chunks[c_idx], [txt_dig] if (c_idx == c0 and not resuming_mid_doc) else [])
                c0_first = 0
        except Exception as exc:
            print(f"  [Warn] Sumber {kind} {repo} terhenti ({exc}), lanjut sumber lainnya...", flush=True)

    n_src = len(sources)
    if n_src == 0:
        return
    slots: List[Optional[Iterator[Tuple[int, int, int, int, str, List[bytes]]]]] = []
    for s_idx in range(n_src):
        if source_cursors is not None and str(s_idx) in source_cursors:
            cur = source_cursors[str(s_idx)]
            if cur.get("exhausted"):
                slots.append(None)
                continue
            sk = int(cur.get("doc_offset", 0))
            c0 = int(cur.get("chunk_index", 0))
        elif s_idx == start_source_idx:
            sk = start_doc_offset
            c0 = start_chunk_idx
        elif source_cursors is None and s_idx < start_source_idx:
            slots.append(None)
            continue
        else:
            sk = 0
            c0 = 0
        slots.append(_single_source_iter(s_idx, sk, c0))

    rr_idx = start_source_idx % n_src if n_src > 1 else 0
    batch_lim = max(1, interleave_batch)
    while any(s is not None for s in slots):
        for offset in range(n_src):
            cur_idx = (rr_idx + offset) % n_src
            it = slots[cur_idx]
            if it is None:
                continue
            emitted = 0
            while emitted < batch_lim:
                try:
                    yield next(it)
                    emitted += 1
                except StopIteration:
                    slots[cur_idx] = None
                    if source_cursors is not None:
                        source_cursors.setdefault(str(cur_idx), {})["exhausted"] = True
                    break
        rr_idx = (rr_idx + 1) % n_src


def _validate_resume_config(
    state_path: Path,
    bin_path: Path,
    expected_cfg: Dict[str, Any],
    item_bytes: int,
    label: str,
) -> Optional[Dict[str, Any]]:
    if not state_path.exists():
        if bin_path.exists() and bin_path.stat().st_size > 0:
            raise RuntimeError(
                f"Cannot append to existing non-empty {bin_path} without matching {state_path}. "
                f"Remove stale files or use a clean --out-dir."
            )
        return None

    loaded = json.loads(state_path.read_text(encoding="utf-8"))
    check_keys = ("vocab_size", "dtype", "tokenizer_sha256", "preset", "max_chars_per_doc", "no_hf", "ratios", "sources")
    mismatches: List[str] = []
    for k in check_keys:
        if loaded.get(k) != expected_cfg.get(k):
            mismatches.append(f"{k}: saved={loaded.get(k)!r} vs current={expected_cfg.get(k)!r}")
    if mismatches:
        raise ValueError(
            f"Resume mismatch in {label} ({state_path}); refusing to append across incompatible settings:\n  - "
            + "\n  - ".join(mismatches)
        )

    tokens_written = int(loaded.get("tokens_written", 0))
    if tokens_written > 0 and not bin_path.exists():
        raise FileNotFoundError(f"Resume state {state_path} expects {tokens_written} tokens, but {bin_path} is missing.")

    if bin_path.exists():
        expected_bytes = tokens_written * item_bytes
        actual_bytes = bin_path.stat().st_size
        if actual_bytes != expected_bytes:
            with bin_path.open("r+b") as f:
                f.truncate(min(actual_bytes, expected_bytes))
            loaded["tokens_written"] = bin_path.stat().st_size // item_bytes
    cur_written = int(loaded.get("tokens_written", 0))
    streams = loaded.get("streams") or {}
    if isinstance(streams, dict) and streams:
        stream_sum = sum(int(st.get("tokens_written", 0)) for st in streams.values() if isinstance(st, dict))
        if abs(stream_sum - cur_written) > max(1_000_000, int(0.05 * max(1, cur_written))):
            raise ValueError(
                f"Corrupt resume state in {label} ({state_path}): sum(streams.tokens_written)={stream_sum:,} "
                f"diverges from actual tokens_written={cur_written:,}. Use a clean --out-dir."
            )
    return loaded


def _build_sources_manifest(args: argparse.Namespace, off_main: Optional[Path], bps_path: Optional[Path], bps_val_path: Optional[Path]) -> Dict[str, Any]:
    id_sources = DEFAULT_HF_SOURCES[:2] if args.preset in ("midtrain", "stats") else DEFAULT_HF_SOURCES
    return {
        "id": [str(off_main)] if args.no_hf and off_main else [[r, n, s] for r, n, s in id_sources],
        "bps": str(bps_path) if (args.bps_ratio > 0.0 and bps_path) else None,
        "bps_val": str(bps_val_path) if bps_val_path else None,
        "code": str(args.offline_code_jsonl) if (args.code_ratio > 0.0 and args.no_hf) else ([[r, n, s] for r, n, s in CODE_HF_SOURCES] if args.code_ratio > 0.0 else None),
        "edu": str(args.offline_edu_jsonl) if (args.edu_ratio > 0.0 and args.no_hf) else ([[r, n, s] for r, n, s in EDU_HF_SOURCES] if args.edu_ratio > 0.0 else None),
        "reasoning": str(args.offline_reasoning_jsonl) if (args.reasoning_ratio > 0.0 and args.no_hf) else ([[r, n, s] for r, n, s in REASON_HF_SOURCES] if args.reasoning_ratio > 0.0 else None),
    }


def _collect_local_train_seen(paths: List[Optional[Path]]) -> set[bytes]:
    """Collect normalized text & doc_id digests from explicit train JSONLs to guard val split."""
    out: set[bytes] = set()
    for p in paths:
        if p is None or not p.is_file():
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
                if _norm_split(rec.get("split")) == "validation":
                    continue
                txt = _sanitize_text_pii(str(rec.get("text") or "").strip())
                if len(txt) >= 30:
                    out.add(_doc_text_digest(txt))
                did = str(rec.get("document_id") or "").strip()
                if did:
                    out.add(_doc_id_digest(did))
    return out


def build_streaming_tokens(args: argparse.Namespace) -> None:
    bpe_path = Path(args.tokenizer)
    if not bpe_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {bpe_path}")
    tokenizer = AllstatsBpeTokenizer(bpe_path)
    tok_sha256 = sha256_file(bpe_path)
    typecode = "H" if tokenizer.vocab_size <= 65535 else "I"
    dtype_name = "uint16" if typecode == "H" else "uint32"
    item_bytes = 2 if typecode == "H" else 4

    for rname, rval in (
        ("bps_ratio", args.bps_ratio),
        ("code_ratio", args.code_ratio),
        ("edu_ratio", args.edu_ratio),
        ("reasoning_ratio", args.reasoning_ratio),
    ):
        if rval < 0.0:
            raise ValueError(f"--{rname.replace('_', '-')} cannot be negative: {rval}")
    ratio_sum = args.bps_ratio + args.code_ratio + args.edu_ratio + args.reasoning_ratio
    if ratio_sum > 1.0 + 1e-6:
        raise ValueError(f"Sum of auxiliary + BPS ratios ({ratio_sum:.4f}) exceeds 1.0.")
    id_ratio = max(0.0, 1.0 - ratio_sum)

    # Validate required local paths upfront (never call HF when --no-hf is set).
    bps_explicit = args.bps_jsonl is not None
    bps_path: Optional[Path] = Path(args.bps_jsonl) if args.bps_jsonl else Path("data/processed/allstats_v0.2/train.jsonl")
    if args.bps_ratio > 0.0:
        if not bps_path.is_file():
            if args.no_hf or bps_explicit:
                raise FileNotFoundError(f"Required --bps-jsonl input missing (bps_ratio={args.bps_ratio}): {bps_path}")
            bps_path = None
    else:
        if bps_explicit and args.bps_jsonl and not bps_path.is_file():
            raise FileNotFoundError(f"Explicit --bps-jsonl path missing: {bps_path}")
        if not bps_path.is_file():
            bps_path = None

    bps_val_explicit = args.bps_val_jsonl is not None
    bps_val_path: Optional[Path] = Path(args.bps_val_jsonl) if args.bps_val_jsonl else Path("data/processed/allstats_v0.2/validation.jsonl")
    if bps_val_explicit:
        if args.bps_val_jsonl and not bps_val_path.is_file():
            raise FileNotFoundError(f"Explicit --bps-val-jsonl path missing: {bps_val_path}")
        if not args.bps_val_jsonl:
            bps_val_path = None
    elif not bps_val_path.is_file():
        bps_val_path = None

    off_main: Optional[Path] = Path(args.offline_jsonl) if args.offline_jsonl else None
    if off_main is not None and not off_main.is_file():
        raise FileNotFoundError(f"--offline-jsonl input missing: {off_main}")

    if args.no_hf:
        if id_ratio > 0.0:
            if off_main is None:
                if bps_path is not None and bps_path.is_file():
                    off_main = bps_path
                else:
                    raise FileNotFoundError(
                        "In --no-hf mode with non-zero main ID ratio, provide a valid --offline-jsonl or --bps-jsonl."
                    )
        for flag_name, ratio_val, raw_p in (
            ("--offline-code-jsonl", args.code_ratio, args.offline_code_jsonl),
            ("--offline-edu-jsonl", args.edu_ratio, args.offline_edu_jsonl),
            ("--offline-reasoning-jsonl", args.reasoning_ratio, args.offline_reasoning_jsonl),
        ):
            if ratio_val > 0.0:
                if not raw_p or not Path(raw_p).is_file():
                    raise FileNotFoundError(
                        f"In --no-hf mode with ratio > 0 ({ratio_val}), required local path {flag_name} is missing: {raw_p!r}"
                    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_tokens.bin"
    val_bin = out_dir / "val_tokens.bin"
    train_state_path = out_dir / "train_tokens.state.json"
    val_state_path = out_dir / "val_tokens.state.json"
    train_seen_path = out_dir / "train_tokens.seen.bin"
    val_seen_path = out_dir / "val_tokens.seen.bin"

    sources_manifest = _build_sources_manifest(args, off_main, bps_path, bps_val_path)
    ratios_cfg = {
        "bps": round(float(args.bps_ratio), 8),
        "code": round(float(args.code_ratio), 8),
        "edu": round(float(args.edu_ratio), 8),
        "reasoning": round(float(args.reasoning_ratio), 8),
        "id": round(float(id_ratio), 8),
    }
    expected_cfg = {
        "vocab_size": int(tokenizer.vocab_size),
        "dtype": dtype_name,
        "tokenizer_sha256": tok_sha256,
        "preset": args.preset,
        "max_chars_per_doc": int(args.max_chars_per_doc),
        "no_hf": bool(args.no_hf),
        "ratios": ratios_cfg,
        "sources": sources_manifest,
    }

    loaded_train = _validate_resume_config(train_state_path, train_bin, expected_cfg, item_bytes, "train")
    loaded_val = _validate_resume_config(val_state_path, val_bin, expected_cfg, item_bytes, "val")

    def _default_stream_state() -> Dict[str, Any]:
        return {
            "source_index": 0,
            "wrap_round": 0,
            "doc_offset": 0,
            "chunk_index": 0,
            "tokens_written": 0,
            "exhausted": False,
        }

    rng = random.Random(args.seed)

    if loaded_train is not None:
        train_state = loaded_train
        train_state["target_tokens"] = int(args.target_tokens)
        train_state["val_target_tokens"] = int(args.val_tokens)
        if train_state.get("rng_state"):
            rng.setstate(_decode_rng_state(train_state["rng_state"]))
    else:
        train_state = {
            **expected_cfg,
            "target_tokens": int(args.target_tokens),
            "val_target_tokens": int(args.val_tokens),
            "tokens_written": 0,
            "val_tokens_written": 0,
            "seen_hashes_count": 0,
            "streams": {
                "id": _default_stream_state(),
                "bps": _default_stream_state(),
                "code": _default_stream_state(),
                "edu": _default_stream_state(),
                "reasoning": _default_stream_state(),
            },
            "code_tokens_written": 0,
            "edu_tokens_written": 0,
            "reason_tokens_written": 0,
            "bps_tokens_written": 0,
            "id_tokens_written": 0,
            "train_completed": False,
            "val_completed": False,
            "completed": False,
            "rng_state": _encode_rng_state(rng),
        }

    if loaded_val is not None:
        val_state = loaded_val
        val_state["target_tokens"] = int(args.val_tokens)
        val_streams = val_state.setdefault("streams", {})
        val_streams.setdefault("hf_val_code", _default_stream_state())
        val_streams.setdefault("hf_val_edu", _default_stream_state())
        val_streams.setdefault("hf_val_reasoning", _default_stream_state())
    else:
        val_state = {
            **expected_cfg,
            "target_tokens": int(args.val_tokens),
            "tokens_written": 0,
            "seen_hashes_count": 0,
            "streams": {
                "bps_val": _default_stream_state(),
                "offline_val": _default_stream_state(),
                "hf_val_code": _default_stream_state(),
                "hf_val_edu": _default_stream_state(),
                "hf_val_reasoning": _default_stream_state(),
                "hf_val": _default_stream_state(),
            },
            "val_insufficient": False,
            "val_completed": False,
            "completed": False,
            "rng_state": _encode_rng_state(rng),
        }

    train_seen = SeenDigestStore(train_seen_path)
    train_seen.load_or_truncate(int(train_state.get("seen_hashes_count", 0)))
    val_seen = SeenDigestStore(val_seen_path)
    val_seen.load_or_truncate(int(val_state.get("seen_hashes_count", 0)))

    train_target_met = bool(train_state.get("train_completed")) and int(train_state.get("tokens_written", 0)) >= int(args.target_tokens)
    val_target_met = (
        int(args.val_tokens) <= 0
        or (bool(val_state.get("val_completed")) and int(val_state.get("tokens_written", 0)) >= int(args.val_tokens))
        or (bool(val_state.get("val_insufficient")) and bool(args.no_hf))
    )
    if train_target_met and val_target_met:
        print(
            f"[Token Builder] Target tercapai! train={int(train_state['tokens_written']):,}/{int(args.target_tokens):,} tok | "
            f"val={int(val_state['tokens_written']):,}/{int(args.val_tokens):,} tok | "
            f"val_completed={val_state.get('val_completed')}",
            flush=True,
        )
        return

    if loaded_train is not None:
        print(
            f"[Resume Token Builder] {int(train_state['tokens_written']):,}/{int(args.target_tokens):,} "
            f"train tokens, {int(val_state['tokens_written']):,}/{int(args.val_tokens):,} val tokens",
            flush=True,
        )

    # Check if offline main source has >= 2 unique docs before permitting auto-split when no --bps-val-jsonl exists.
    has_independent_val = bps_val_path is not None
    allow_off_auto_split = False
    if args.no_hf and off_main is not None and not has_independent_val:
        allow_off_auto_split = _count_unique_offline_docs(off_main, cap=2) >= 2

    # Build cross-split guard sets for train vs val.
    known_train_digests = set(train_seen.digests)
    if args.no_hf:
        known_train_digests |= _collect_local_train_seen([off_main, bps_path if args.bps_ratio > 0.0 else None])

    workers = max(1, int(args.workers))
    pool_ctx: Optional[ProcessPoolExecutor] = (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(bpe_path),),
        )
        if workers > 1
        else None
    )

    train_buf = array.array(typecode)
    val_buf = array.array(typecode)
    pending_train_digests: List[bytes] = []
    pending_val_digests: List[bytes] = []

    t_start = time.perf_counter()
    start_train_tokens = int(train_state["tokens_written"])
    pass_tokens = 0
    next_save_at = start_train_tokens + max(1, int(args.save_every_tokens))

    def flush_all(tf: Any, vf: Any, force_state: bool = False) -> None:
        nonlocal next_save_at
        if train_buf:
            train_buf.tofile(tf)
            tf.flush()
            train_state["tokens_written"] = int(train_state["tokens_written"]) + len(train_buf)
            del train_buf[:]
        if pending_train_digests:
            train_seen.add_and_flush(pending_train_digests)
            pending_train_digests.clear()
            train_state["seen_hashes_count"] = train_seen.count

        if val_buf:
            val_buf.tofile(vf)
            vf.flush()
            val_state["tokens_written"] = int(val_state["tokens_written"]) + len(val_buf)
            del val_buf[:]
        if pending_val_digests:
            val_seen.add_and_flush(pending_val_digests)
            pending_val_digests.clear()
            val_state["seen_hashes_count"] = val_seen.count

        train_state["val_tokens_written"] = int(val_state["tokens_written"])
        train_state["rng_state"] = _encode_rng_state(rng)
        val_state["rng_state"] = _encode_rng_state(rng)

        if force_state or int(train_state["tokens_written"]) >= next_save_at:
            _write_state_atomic(train_state_path, train_state)
            _write_state_atomic(val_state_path, val_state)
            next_save_at = int(train_state["tokens_written"]) + max(1, int(args.save_every_tokens))

    try:
        with train_bin.open("ab") as tf, val_bin.open("ab") as vf:
            # Phase 1: Validation stream (NEVER wraps, NEVER copies train docs, mixes BPS + HF holdouts up to --val-tokens).
            need_val_build = int(args.val_tokens) > 0 and int(val_state["tokens_written"]) < int(args.val_tokens) and not (bool(val_state.get("val_insufficient")) and bool(args.no_hf))
            if need_val_build:
                val_sources: List[Tuple[str, Iterator[Tuple[int, int, int, int, str, List[bytes]]], int]] = []
                # Cap BPS share in HF validation so repetitive BPS headers don't dominate val_tokens or 16-gram overlap.
                bps_val_cap = (
                    int(args.val_tokens)
                    if args.no_hf
                    else (max(1, int(round(int(args.val_tokens) * max(float(args.bps_ratio), 0.10)))) if float(args.bps_ratio) > 0.0 else 0)
                )
                if bps_val_path is not None and bps_val_cap > 0:
                    vs_bps = val_state["streams"]["bps_val"]
                    if not vs_bps.get("exhausted") and int(vs_bps["tokens_written"]) < bps_val_cap:
                        val_sources.append((
                            "bps_val",
                            _iter_local_jsonl_chunks(
                                bps_val_path, "bps", "validation", args.max_chars_per_doc,
                                int(vs_bps["wrap_round"]), int(vs_bps["doc_offset"]), int(vs_bps["chunk_index"]),
                                allow_wrap=False, has_independent_val=True, allow_auto_split=False,
                                other_split_seen=known_train_digests, global_seen=val_seen,
                            ),
                            bps_val_cap,
                        ))
                if args.no_hf and off_main is not None and allow_off_auto_split:
                    vs_off = val_state["streams"]["offline_val"]
                    if not vs_off.get("exhausted"):
                        val_sources.append((
                            "offline_val",
                            _iter_local_jsonl_chunks(
                                off_main, "offline", "validation", args.max_chars_per_doc,
                                int(vs_off["wrap_round"]), int(vs_off["doc_offset"]), int(vs_off["chunk_index"]),
                                allow_wrap=False, has_independent_val=False, allow_auto_split=True,
                                other_split_seen=known_train_digests, global_seen=val_seen,
                            ),
                            int(args.val_tokens),
                        ))
                if not args.no_hf:
                    for v_key, v_ratio, v_srcs, v_kind in (
                        ("hf_val_code", float(args.code_ratio), CODE_HF_SOURCES, "code"),
                        ("hf_val_edu", float(args.edu_ratio), EDU_HF_SOURCES, "edu"),
                        ("hf_val_reasoning", float(args.reasoning_ratio), REASON_HF_SOURCES, "reasoning"),
                    ):
                        if v_ratio > 0.0:
                            vs_aux = val_state["streams"][v_key]
                            aux_cap = min(350_000, max(1, int(round(int(args.val_tokens) * v_ratio))))
                            if not vs_aux.get("exhausted") and int(vs_aux["tokens_written"]) < aux_cap:
                                val_sources.append((
                                    v_key,
                                    _iter_hf_source_chunks(
                                        v_srcs, v_kind, args.max_chars_per_doc,
                                        int(vs_aux["source_index"]), int(vs_aux["doc_offset"]), int(vs_aux["chunk_index"]),
                                        global_seen=val_seen, other_split_seen=known_train_digests, target_split="validation",
                                        shard_rows_cache=vs_aux.setdefault("shard_rows", {}),
                                        source_cursors=vs_aux.setdefault("source_cursors", {}),
                                        interleave_batch=8,
                                    ),
                                    aux_cap,
                                ))
                    vs_hf = val_state["streams"]["hf_val"]
                    if not vs_hf.get("exhausted"):
                        id_srcs = DEFAULT_HF_SOURCES[:2] if args.preset in ("midtrain", "stats") else DEFAULT_HF_SOURCES
                        val_sources.append((
                            "hf_val",
                            _iter_hf_source_chunks(
                                id_srcs, "text", args.max_chars_per_doc,
                                int(vs_hf["source_index"]), int(vs_hf["doc_offset"]), int(vs_hf["chunk_index"]),
                                global_seen=val_seen, other_split_seen=known_train_digests, target_split="validation",
                                shard_rows_cache=vs_hf.setdefault("shard_rows", {}),
                                source_cursors=vs_hf.setdefault("source_cursors", {}),
                                interleave_batch=12,
                            ),
                            int(args.val_tokens),
                        ))

                t_val_last_log = t_start
                for vkey, v_iter, v_cap in val_sources:
                    vs = val_state["streams"][vkey]
                    while (int(val_state["tokens_written"]) + len(val_buf)) < int(args.val_tokens) and int(vs["tokens_written"]) < v_cap:
                        batch_items: List[Tuple[int, int, int, int, str, List[bytes]]] = []
                        try:
                            for _ in range(args.batch_docs):
                                batch_items.append(next(v_iter))
                        except StopIteration:
                            vs["exhausted"] = True
                        if not batch_items:
                            break
                        encoded = _batched_encode([it[4] for it in batch_items], tokenizer, pool_ctx)
                        for (s_i, wr, d_off, c_i, _, new_digs), seq in zip(batch_items, encoded):
                            if (int(val_state["tokens_written"]) + len(val_buf)) >= int(args.val_tokens) or int(vs["tokens_written"]) >= v_cap:
                                vs["exhausted"] = False
                                break
                            val_buf.extend(seq)
                            for d in new_digs:
                                val_seen.digests.add(d)
                            pending_val_digests.extend(new_digs)
                            vs["source_index"] = s_i
                            vs["wrap_round"] = wr
                            vs["doc_offset"] = d_off
                            vs["chunk_index"] = c_i + 1
                            vs["tokens_written"] = int(vs["tokens_written"]) + len(seq)
                            if "source_cursors" in vs:
                                sc = vs["source_cursors"].setdefault(str(s_i), {})
                                sc["doc_offset"] = d_off
                                sc["chunk_index"] = c_i + 1
                                sc["exhausted"] = False
                        if len(val_buf) >= 65536:
                            flush_all(tf, vf, force_state=True)
                        now_v = time.perf_counter()
                        cur_v_now = int(val_state["tokens_written"]) + len(val_buf)
                        if (now_v - t_val_last_log) >= 15.0 or cur_v_now >= int(args.val_tokens):
                            pct_v = min(100.0, 100.0 * cur_v_now / max(1, int(args.val_tokens)))
                            print(
                                f"  [Val Build] {fmt_bar(cur_v_now, int(args.val_tokens))} {pct_v:5.1f}% "
                                f"({cur_v_now:,}/{int(args.val_tokens):,}) | src={vkey}",
                                flush=True,
                            )
                            t_val_last_log = now_v
                    if int(val_state["tokens_written"]) + len(val_buf) >= int(args.val_tokens):
                        break

                cur_val = int(val_state["tokens_written"]) + len(val_buf)
                if cur_val >= int(args.val_tokens):
                    val_state["val_insufficient"] = False
                    val_state["val_completed"] = True
                    val_state["completed"] = True
                else:
                    val_state["val_insufficient"] = True
                    val_state["val_completed"] = False
                    val_state["completed"] = False
                    print(
                        f"[Warn] Validation docs tidak mencukupi ({cur_val:,}/{int(args.val_tokens):,} tokens); "
                        f"menandai val_completed=false (tidak mengulang/menyalin data train ke val).",
                        flush=True,
                    )
                flush_all(tf, vf, force_state=True)

            # Phase 2: Streaming train with proportional deficit scheduling relative to target_tokens.
            def _make_train_iter(stream_key: str) -> Optional[Iterator[Tuple[int, int, int, int, str, List[bytes]]]]:
                st = train_state["streams"][stream_key]
                if st.get("exhausted"):
                    return None
                s_idx = int(st["source_index"])
                wr = int(st["wrap_round"])
                d_off = int(st["doc_offset"])
                c_idx = int(st["chunk_index"])
                if stream_key == "bps":
                    if args.bps_ratio <= 0.0 or bps_path is None:
                        st["exhausted"] = True
                        return None
                    return _iter_local_jsonl_chunks(
                        bps_path, "bps", "train", args.max_chars_per_doc, wr, d_off, c_idx,
                        allow_wrap=True, has_independent_val=True, allow_auto_split=False,
                        other_split_seen=val_seen.digests, global_seen=train_seen,
                    )
                if args.no_hf:
                    path_map = {
                        "id": (off_main, "offline", allow_off_auto_split),
                        "code": (Path(args.offline_code_jsonl) if args.offline_code_jsonl else None, "code", False),
                        "edu": (Path(args.offline_edu_jsonl) if args.offline_edu_jsonl else None, "edu", False),
                        "reasoning": (Path(args.offline_reasoning_jsonl) if args.offline_reasoning_jsonl else None, "reasoning", False),
                    }
                    p, knd, auto_sp = path_map[stream_key]
                    if p is None or not p.is_file():
                        st["exhausted"] = True
                        return None
                    return _iter_local_jsonl_chunks(
                        p, knd, "train", args.max_chars_per_doc, wr, d_off, c_idx,
                        allow_wrap=True, has_independent_val=has_independent_val, allow_auto_split=auto_sp,
                        other_split_seen=val_seen.digests, global_seen=train_seen,
                    )
                hf_map = {
                    "id": (DEFAULT_HF_SOURCES[:2] if args.preset in ("midtrain", "stats") else DEFAULT_HF_SOURCES, "text"),
                    "code": (CODE_HF_SOURCES, "code"),
                    "edu": (EDU_HF_SOURCES, "edu"),
                    "reasoning": (REASON_HF_SOURCES, "reasoning"),
                }
                srcs, knd = hf_map[stream_key]
                return _iter_hf_source_chunks(
                    srcs, knd, args.max_chars_per_doc, s_idx, d_off, c_idx,
                    global_seen=train_seen, other_split_seen=val_seen.digests, target_split="train",
                    shard_rows_cache=st.setdefault("shard_rows", {}),
                    source_cursors=st.setdefault("source_cursors", {}),
                )

            active_streams: Dict[str, Dict[str, Any]] = {}
            for skey, rval in (
                ("id", id_ratio),
                ("bps", float(args.bps_ratio)),
                ("code", float(args.code_ratio)),
                ("edu", float(args.edu_ratio)),
                ("reasoning", float(args.reasoning_ratio)),
            ):
                if rval > 0.0:
                    it = _make_train_iter(skey)
                    if it is not None:
                        active_streams[skey] = {
                            "ratio": rval,
                            "iter": it,
                            "queue": deque(),  # type: Deque[Tuple[Tuple[int, int, int, int, str, List[bytes]], List[int]]]
                            "exhausted": False,
                        }

            def _refill_stream_queue(skey: str) -> bool:
                scfg = active_streams[skey]
                if scfg["queue"]:
                    return True
                if scfg["exhausted"]:
                    train_state["streams"][skey]["exhausted"] = True
                    return False
                batch_raw: List[Tuple[int, int, int, int, str, List[bytes]]] = []
                try:
                    for _ in range(max(1, min(args.batch_docs, 64))):
                        batch_raw.append(next(scfg["iter"]))
                except StopIteration:
                    scfg["exhausted"] = True
                if not batch_raw:
                    train_state["streams"][skey]["exhausted"] = True
                    return False
                enc_seqs = _batched_encode([item[4] for item in batch_raw], tokenizer, pool_ctx)
                for item, seq in zip(batch_raw, enc_seqs):
                    scfg["queue"].append((item, seq))
                return bool(scfg["queue"])

            stopped_by_pass_cap = False
            t_last_log = t_start
            log_step = max(250_000, min(int(args.save_every_tokens), 1_000_000))
            next_log_at = start_train_tokens + min(log_step, max(1, int(args.target_tokens) // 10))
            while (int(train_state["tokens_written"]) + len(train_buf)) < int(args.target_tokens):
                if args.max_pass_tokens > 0 and pass_tokens >= int(args.max_pass_tokens):
                    stopped_by_pass_cap = True
                    break

                cur_tr_now = int(train_state["tokens_written"]) + len(train_buf)
                best_key: Optional[str] = None
                best_deficit = -1e18
                for skey, scfg in active_streams.items():
                    if not _refill_stream_queue(skey):
                        continue
                    realized = int(train_state["streams"][skey]["tokens_written"])
                    # Deficit relative to target proportions across total tokens so far (+1 lookahead).
                    deficit = scfg["ratio"] * float(cur_tr_now + 1) - float(realized)
                    if deficit > best_deficit:
                        best_deficit = deficit
                        best_key = skey

                if best_key is None:
                    break

                item, seq = active_streams[best_key]["queue"][0]
                if args.max_pass_tokens > 0 and pass_tokens > 0 and (pass_tokens + len(seq)) > int(args.max_pass_tokens):
                    stopped_by_pass_cap = True
                    break

                active_streams[best_key]["queue"].popleft()
                s_i, wr, d_off, c_i, _, new_digs = item
                train_buf.extend(seq)
                for d in new_digs:
                    train_seen.digests.add(d)
                pending_train_digests.extend(new_digs)
                pass_tokens += len(seq)

                st = train_state["streams"][best_key]
                st["source_index"] = s_i
                st["wrap_round"] = wr
                st["doc_offset"] = d_off
                st["chunk_index"] = c_i + 1
                st["tokens_written"] = int(st["tokens_written"]) + len(seq)
                if "source_cursors" in st:
                    sc = st["source_cursors"].setdefault(str(s_i), {})
                    sc["doc_offset"] = d_off
                    sc["chunk_index"] = c_i + 1
                    sc["exhausted"] = False

                # Keep backward-compatible top-level counters in sync.
                top_key_map = {
                    "code": "code_tokens_written",
                    "edu": "edu_tokens_written",
                    "reasoning": "reason_tokens_written",
                    "bps": "bps_tokens_written",
                    "id": "id_tokens_written",
                }
                tk = top_key_map[best_key]
                train_state[tk] = int(train_state["streams"][best_key]["tokens_written"])

                cur_tr_after = int(train_state["tokens_written"]) + len(train_buf)
                if len(train_buf) >= 262_144 or cur_tr_after >= int(args.target_tokens):
                    flush_all(tf, vf, force_state=(cur_tr_after >= next_save_at))

                now_log = time.perf_counter()
                if cur_tr_after >= next_log_at or (now_log - t_last_log) >= 15.0:
                    dt_log = max(now_log - t_start, 1e-6)
                    tok_s = pass_tokens / dt_log
                    pct = min(100.0, 100.0 * cur_tr_after / max(1, int(args.target_tokens)))
                    rem_tok = max(0, int(args.target_tokens) - cur_tr_after)
                    eta_s = rem_tok / max(tok_s, 1.0) if tok_s > 0 else 0.0
                    s_parts = " ".join(
                        f"{k}={int(train_state['streams'][k]['tokens_written'])/1e6:.1f}M"
                        for k in ("id", "bps", "code", "edu", "reasoning")
                        if k in active_streams
                    )
                    print(
                        f"  [Build] {fmt_bar(cur_tr_after, int(args.target_tokens))} {pct:5.1f}% "
                        f"({cur_tr_after:,}/{int(args.target_tokens):,}) | {tok_s:,.0f} tok/s | "
                        f"{s_parts} | ETA {eta_s:.0f}s",
                        flush=True,
                    )
                    t_last_log = now_log
                    next_log_at = cur_tr_after + log_step

            if int(train_state["tokens_written"]) + len(train_buf) == 0 and not stopped_by_pass_cap:
                raise RuntimeError("Zero train tokens produced from configured sources.")

            flush_all(tf, vf, force_state=True)
            for _fh in (tf, vf):
                try:
                    os.fsync(_fh.fileno())
                except OSError:
                    pass
            train_done = int(train_state["tokens_written"]) >= int(args.target_tokens)
            val_done = bool(val_state.get("val_completed"))
            train_state["train_completed"] = train_done
            train_state["val_completed"] = val_done
            train_state["completed"] = train_done and val_done
            _write_state_atomic(train_state_path, train_state)
            _write_state_atomic(val_state_path, val_state)
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    dt = max(time.perf_counter() - t_start, 1e-6)
    tot_tr = max(1, int(train_state["tokens_written"]))
    realized_pcts = {
        k: round(100.0 * int(train_state["streams"][k]["tokens_written"]) / tot_tr, 2)
        for k in ("id", "bps", "code", "edu", "reasoning")
    }
    print(
        f"[Token Builder] Sesi selesai ({dt:.1f}s): train={int(train_state['tokens_written']):,}/{int(args.target_tokens):,} tok "
        f"({train_bin.stat().st_size / (1024 * 1024):.2f} MB), "
        f"val={int(val_state['tokens_written']):,}/{int(args.val_tokens):,} tok | "
        f"realized_pct={realized_pcts} | train_completed={train_state['train_completed']} val_completed={val_state['val_completed']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Allstats Streaming Binary Token Builder (uint16/uint32)")
    parser.add_argument("--preset", choices=["pretrain", "midtrain", "stats"], default="pretrain")
    parser.add_argument("--tokenizer", default="checkpoints/bpe_v0.2.json")
    parser.add_argument("--out-dir", default="data/pretrain_tokens")
    parser.add_argument("--target-tokens", type=int, default=0, help="0 uses preset default (2.2B pretrain / 1.2B midtrain / 350M stats)")
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--bps-jsonl", default=None, help="BPS train JSONL (defaults to data/processed/allstats_v0.2/train.jsonl)")
    parser.add_argument("--bps-val-jsonl", default=None, help="BPS validation JSONL (defaults to data/processed/allstats_v0.2/validation.jsonl if present)")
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
    elif args.preset == "stats":
        if args.target_tokens <= 0:
            args.target_tokens = 350_000_000
        if args.bps_ratio < 0:
            args.bps_ratio = 0.45
        if args.edu_ratio < 0:
            args.edu_ratio = 0.15
        if args.reasoning_ratio < 0:
            args.reasoning_ratio = 0.15
        if args.code_ratio < 0:
            args.code_ratio = 0.05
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
    # Pastikan stdout/stderr ter-flush penuh lalu keluar segera tanpa tersangkut atexit/GC thread streaming HuggingFace.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
