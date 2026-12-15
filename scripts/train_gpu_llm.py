#!/usr/bin/env python3
"""
Allstats AI — GPU LLM Scaling Trainer, BPE Trainer & `.safetensors` Exporter (Phase IX).

Architecture matches `crates/transformer/src/decoder.rs` 1:1 (Pre-RMSNorm,
split-half RoPE, Causal MHA, SwiGLU FFN, untied lm_head) and writes native
`.safetensors` checkpoints directly readable by Pure Rust `TransformerDecoder`
and `QuantizedDecoder` (INT8 + KV-cache).

Zero external pip dependencies beyond `torch` + Python stdlib.

Example (train BPE tokenizer only):
  python scripts/train_gpu_llm.py --train-bpe-out checkpoints/bpe_v0.2.json --bpe-vocab 16384 --steps 0

Example (Colab / GPU pretraining with auto-checkpoint & val_loss):
  python scripts/train_gpu_llm.py --family tiny --mode pretrain --steps 2000 \
    --save-every 250 --eval-every 250 --batch-size 16 --grad-accum 4 --seq-len 512 \
    --output checkpoints/allstats_tiny_pretrain.safetensors
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
import os
from pathlib import Path
import random
import struct
import time
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BPE_PAD_ID = 0
BPE_UNK_ID = 1
BPE_BOS_ID = 2
BPE_EOS_ID = 3
BPE_BYTE_OFFSET = 4
BPE_BASE_VOCAB = 260


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "#" * width + "]"
    frac = max(0.0, min(1.0, done / float(total)))
    filled = int(round(frac * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def count_jsonl_lines(path: Path, limit: int = 0) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
                if limit > 0 and count >= limit:
                    break
    return count

LLM_PRESETS: Dict[str, Dict[str, float | int]] = {
    "micro": {
        "vocab_size": 1024,
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "ffn_dim": 128,
        "max_seq_len": 64,
        "rope_base": 10000.0,
        "rms_eps": 1e-5,
    },
    "tiny": {
        "vocab_size": 24000,
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "ffn_dim": 1408,
        "max_seq_len": 1024,
        "rope_base": 10000.0,
        "rms_eps": 1e-5,
    },
    "small": {
        "vocab_size": 24000,
        "d_model": 768,
        "n_layers": 12,
        "n_heads": 12,
        "ffn_dim": 2048,
        "max_seq_len": 2048,
        "rope_base": 10000.0,
        "rms_eps": 1e-5,
    },
    "base": {
        "vocab_size": 32000,
        "d_model": 1024,
        "n_layers": 22,
        "n_heads": 16,
        "ffn_dim": 2816,
        "max_seq_len": 4096,
        "rope_base": 10000.0,
        "rms_eps": 1e-5,
    },
    "large": {
        "vocab_size": 32000,
        "d_model": 2048,
        "n_layers": 24,
        "n_heads": 16,
        "ffn_dim": 5504,
        "max_seq_len": 4096,
        "rope_base": 10000.0,
        "rms_eps": 1e-5,
    },
}


def pre_tokenize(text: str) -> List[str]:
    """Matches Rust `crates/tokenizer/src/bpe.rs::pre_tokenize` character-for-character."""
    n = len(text)
    out: List[str] = []
    i = 0
    while i < n:
        piece: List[str] = []
        has_leading_space = (
            text[i] == " "
            and i + 1 < n
            and (text[i + 1].isalpha() or (text[i + 1].isascii() and text[i + 1].isdigit()))
        )
        if has_leading_space:
            piece.append(" ")
            i += 1

        if text[i].isalpha():
            while i < n and text[i].isalpha():
                piece.append(text[i])
                i += 1
            out.append("".join(piece))
        elif text[i].isascii() and text[i].isdigit():
            while i < n:
                c = text[i]
                is_num_sep = (
                    c in (".", ",", "-")
                    and i + 1 < n
                    and text[i + 1].isascii()
                    and text[i + 1].isdigit()
                )
                if (c.isascii() and c.isdigit()) or is_num_sep:
                    piece.append(c)
                    i += 1
                else:
                    break
            out.append("".join(piece))
        else:
            piece.append(text[i])
            i += 1
            out.append("".join(piece))
    return out


def train_bpe_to_json(
    jsonl_path: Path,
    target_vocab_size: int,
    out_path: Path,
    min_freq: int = 2,
    max_docs: int = 0,
) -> int:
    """Trains a byte-level BPE tokenizer writing `{\"vocab_size\":...,\"merges\":[[a,b],...]}` for Rust."""
    t0 = time.perf_counter()
    target = max(target_vocab_size, BPE_BASE_VOCAB)
    min_freq_eff = max(1, min_freq)
    max_merges = target - BPE_BASE_VOCAB
    total_docs = count_jsonl_lines(jsonl_path, max_docs)
    print(
        f"[BPE 0/3] Mulai training BPE (docs={total_docs:,}, target_vocab={target:,}, "
        f"max_merges={max_merges:,}, min_freq={min_freq_eff})...",
        flush=True,
    )

    piece_counts: Counter[str] = Counter()
    docs_seen = 0
    log_docs_every = max(1, min(1000, total_docs // 10)) if total_docs > 0 else 1000
    t_pre = time.perf_counter()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if max_docs > 0 and docs_seen >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("text", "")
            docs_seen += 1
            if text:
                piece_counts.update(pre_tokenize(text))
            if docs_seen == 1 or docs_seen % log_docs_every == 0 or docs_seen == total_docs:
                dt = max(time.perf_counter() - t_pre, 1e-6)
                rate = docs_seen / dt
                eta = max(0.0, (total_docs - docs_seen) / max(rate, 1e-6))
                pct = (100.0 * docs_seen) / max(1, total_docs)
                print(
                    f"  [BPE 1/3] {fmt_bar(docs_seen, total_docs)} {pct:5.1f}% "
                    f"({docs_seen:,}/{total_docs:,} docs) | pieces={len(piece_counts):,} | "
                    f"{rate:.0f} docs/s | ETA {eta:.1f}s",
                    flush=True,
                )

    pieces_ids: List[List[int]] = []
    pieces_freq: List[int] = []
    for piece, freq in piece_counts.items():
        ids = [BPE_BYTE_OFFSET + b for b in piece.encode("utf-8")]
        if len(ids) >= 2:
            pieces_ids.append(ids)
            pieces_freq.append(freq)

    pair_counts: Counter[Tuple[int, int]] = Counter()
    pair_to_pieces: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    total_pieces = len(pieces_ids)
    idx_log_every = max(1, total_pieces // 4)
    for pidx, (ids, freq) in enumerate(zip(pieces_ids, pieces_freq)):
        for k in range(len(ids) - 1):
            pair = (ids[k], ids[k + 1])
            pair_counts[pair] += freq
            pair_to_pieces[pair].add(pidx)
        done_p = pidx + 1
        if done_p % idx_log_every == 0 or done_p == total_pieces:
            pct_p = (100.0 * done_p) / max(1, total_pieces)
            print(
                f"  [BPE 2/3] {fmt_bar(done_p, total_pieces)} {pct_p:5.1f}% "
                f"({done_p:,}/{total_pieces:,} pieces) -> {len(pair_counts):,} pairs",
                flush=True,
            )

    heap: List[Tuple[int, int, int]] = [
        (-cnt, p[0], p[1]) for p, cnt in pair_counts.items() if cnt >= min_freq_eff
    ]
    heapq.heapify(heap)
    print(
        f"  [BPE 2/3] heap siap: {len(heap):,} pair aktif >= min_freq ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    merges: List[List[int]] = []
    t_merge = time.perf_counter()
    step_log = min(500, max(1, max_merges // 20))
    last_freq = 0
    while len(merges) < max_merges and heap:
        best_pair: Optional[Tuple[int, int]] = None
        best_count = 0
        while heap:
            neg_cnt, a, b = heapq.heappop(heap)
            cnt = -neg_cnt
            cand = (a, b)
            if pair_counts.get(cand, 0) == cnt:
                best_pair = cand
                best_count = cnt
                break
        if best_pair is None or best_count < min_freq_eff:
            break

        last_freq = best_count
        new_id = BPE_BASE_VOCAB + len(merges)
        merges.append([best_pair[0], best_pair[1]])

        affected = list(pair_to_pieces.pop(best_pair, ()))
        pair_counts.pop(best_pair, None)
        dirty_pairs: Set[Tuple[int, int]] = set()

        for pidx in affected:
            ids = pieces_ids[pidx]
            freq = pieces_freq[pidx]
            for k in range(len(ids) - 1):
                old_p = (ids[k], ids[k + 1])
                if old_p in pair_counts:
                    new_c = pair_counts[old_p] - freq
                    if new_c <= 0:
                        pair_counts.pop(old_p, None)
                        pair_to_pieces.pop(old_p, None)
                    else:
                        pair_counts[old_p] = new_c
                        if old_p in pair_to_pieces:
                            pair_to_pieces[old_p].discard(pidx)
                        dirty_pairs.add(old_p)

            merged: List[int] = []
            j = 0
            n_ids = len(ids)
            while j < n_ids:
                if j + 1 < n_ids and (ids[j], ids[j + 1]) == best_pair:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            pieces_ids[pidx] = merged

            for k in range(len(merged) - 1):
                new_p = (merged[k], merged[k + 1])
                pair_counts[new_p] += freq
                pair_to_pieces[new_p].add(pidx)
                dirty_pairs.add(new_p)

        for dp in dirty_pairs:
            cnt = pair_counts.get(dp, 0)
            if cnt >= min_freq_eff:
                heapq.heappush(heap, (-cnt, dp[0], dp[1]))

        m_done = len(merges)
        if m_done == 1 or m_done % step_log == 0 or m_done == max_merges:
            dt = max(time.perf_counter() - t_merge, 1e-6)
            rate = m_done / dt
            eta = (max_merges - m_done) / max(rate, 1e-6)
            pct = (100.0 * m_done) / max(1, max_merges)
            print(
                f"  [BPE 3/3] {fmt_bar(m_done, max_merges)} {pct:5.1f}% "
                f"({m_done:,}/{max_merges:,}) | top_freq={best_count:,} | "
                f"{rate:.0f} merges/s | ETA {eta:.1f}s",
                flush=True,
            )

    vocab_size = BPE_BASE_VOCAB + len(merges)
    payload = {"vocab_size": vocab_size, "merges": merges}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Trained BPE tokenizer: docs={docs_seen:,} | vocab_size={vocab_size:,} | "
        f"merges={len(merges):,} (last_freq={last_freq:,}) in {elapsed_ms:.1f} ms -> {out_path}",
        flush=True,
    )
    return vocab_size


class AllstatsBpeTokenizer:
    """Pure-Python loader/encoder for `checkpoints/bpe_v0.1.json` / `bpe_v0.2.json`."""

    def __init__(self, json_path: Path) -> None:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        merges_raw = raw["merges"]
        self.vocab_bytes: List[bytes] = [b"<pad>", b"<unk>", b"<bos>", b"<eos>"] + [
            bytes([b]) for b in range(256)
        ]
        self.merge_ranks: Dict[Tuple[int, int], int] = {}
        for rank, pair in enumerate(merges_raw):
            a, b = int(pair[0]), int(pair[1])
            self.vocab_bytes.append(self.vocab_bytes[a] + self.vocab_bytes[b])
            self.merge_ranks[(a, b)] = rank
        self._piece_cache: Dict[str, List[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab_bytes)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        out: List[int] = [BPE_BOS_ID] if add_bos else []
        for piece in pre_tokenize(text):
            cached = self._piece_cache.get(piece)
            if cached is not None:
                out.extend(cached)
                continue
            ids = [BPE_BYTE_OFFSET + b for b in piece.encode("utf-8")]
            while len(ids) >= 2:
                best_rank = None
                best_pair = None
                for k in range(len(ids) - 1):
                    pair = (ids[k], ids[k + 1])
                    rank = self.merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None or best_rank is None:
                    break
                new_id = BPE_BASE_VOCAB + best_rank
                merged: List[int] = []
                idx = 0
                while idx < len(ids):
                    if idx + 1 < len(ids) and (ids[idx], ids[idx + 1]) == best_pair:
                        merged.append(new_id)
                        idx += 2
                    else:
                        merged.append(ids[idx])
                        idx += 1
                ids = merged
            self._piece_cache[piece] = ids
            out.extend(ids)
        if add_eos:
            out.append(BPE_EOS_ID)
        return out

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        for tid in ids:
            if tid in (BPE_PAD_ID, BPE_BOS_ID, BPE_EOS_ID):
                continue
            if tid == BPE_UNK_ID:
                buf.extend("\ufffd".encode("utf-8"))
            elif 0 <= tid < len(self.vocab_bytes):
                buf.extend(self.vocab_bytes[tid])
        return buf.decode("utf-8", errors="replace")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_sq + self.eps) * self.gamma


def precompute_rope(max_seq_len: int, head_dim: int, base: float) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    j = torch.arange(half, dtype=torch.float32)
    inv_freqs = 1.0 / (base ** ((2.0 * j) / float(head_dim)))
    pos = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    angles = pos * inv_freqs.unsqueeze(0)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.size(2)
    half = x.size(3) // 2
    c = cos[:t, :].unsqueeze(0).unsqueeze(0)
    s = sin[:t, :].unsqueeze(0).unsqueeze(0)
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale + mask[:t, :t]
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.wo(ctx)


class SwiGluFfn(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, rms_eps: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, rms_eps)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model, rms_eps)
        self.ffn = SwiGluFfn(d_model, ffn_dim)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        return x + self.ffn(self.norm2(x))


class AllstatsTransformerDecoder(nn.Module):
    def __init__(self, cfg: Dict[str, float | int]) -> None:
        super().__init__()
        self.cfg = cfg
        v = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        l = int(cfg["n_layers"])
        h = int(cfg["n_heads"])
        ffn = int(cfg["ffn_dim"])
        max_seq = int(cfg["max_seq_len"])
        base = float(cfg["rope_base"])
        eps = float(cfg["rms_eps"])

        self.token_emb = nn.Embedding(v, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, h, ffn, eps) for _ in range(l)])
        self.final_norm = RMSNorm(d, eps)
        self.lm_head = nn.Linear(d, v, bias=False)

        cos, sin = precompute_rope(max_seq, d // h, base)
        mask = torch.triu(torch.full((max_seq, max_seq), -1e9, dtype=torch.float32), diagonal=1)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin, self.causal_mask)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def generate(
        self,
        tokenizer: AllstatsBpeTokenizer,
        prompt: str,
        max_new_tokens: int = 40,
        temperature: float = 0.0,
        top_k: Optional[int] = 40,
    ) -> str:
        self.eval()
        device = self.token_emb.weight.device
        ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        max_ctx = int(self.cfg["max_seq_len"])
        if len(ids) >= max_ctx:
            ids = ids[-(max_ctx - 1) :]
        for _ in range(max_new_tokens):
            if len(ids) >= max_ctx:
                break
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = self.float()(x)[0, -1, :]
            if temperature <= 0.0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k is not None and 0 < top_k < logits.numel():
                    v, _ = torch.topk(logits, top_k)
                    logits = torch.where(logits < v[-1], torch.full_like(logits, -float("inf")), logits)
                probs = F.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id == BPE_EOS_ID:
                break
            ids.append(next_id)
        return tokenizer.decode(ids)


def save_allstats_safetensors(
    path: Path, model: AllstatsTransformerDecoder, step: int, seed: int
) -> None:
    """Atomically writes `.safetensors` with `[in, out]` transposed Linear weights matching Rust 1:1."""
    named: Dict[str, torch.Tensor] = {}
    named["token_emb.weight"] = model.token_emb.weight.detach().to(torch.float32).cpu().contiguous()
    for i, blk in enumerate(model.blocks):
        named[f"blocks.{i}.norm1.gamma"] = blk.norm1.gamma.detach().to(torch.float32).cpu().contiguous()
        named[f"blocks.{i}.attn.wq.weight"] = (
            blk.attn.wq.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
        named[f"blocks.{i}.attn.wk.weight"] = (
            blk.attn.wk.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
        named[f"blocks.{i}.attn.wv.weight"] = (
            blk.attn.wv.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
        named[f"blocks.{i}.attn.wo.weight"] = (
            blk.attn.wo.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
        named[f"blocks.{i}.norm2.gamma"] = blk.norm2.gamma.detach().to(torch.float32).cpu().contiguous()
        named[f"blocks.{i}.ffn.w_gate.weight"] = (
            blk.ffn.w_gate.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
        named[f"blocks.{i}.ffn.w_up.weight"] = (
            blk.ffn.w_up.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
        named[f"blocks.{i}.ffn.w_down.weight"] = (
            blk.ffn.w_down.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
        )
    named["final_norm.gamma"] = model.final_norm.gamma.detach().to(torch.float32).cpu().contiguous()
    named["lm_head.weight"] = (
        model.lm_head.weight.detach().to(torch.float32).cpu().transpose(0, 1).contiguous()
    )

    cfg_meta = {
        "vocab_size": int(model.cfg["vocab_size"]),
        "d_model": int(model.cfg["d_model"]),
        "n_layers": int(model.cfg["n_layers"]),
        "n_heads": int(model.cfg["n_heads"]),
        "ffn_dim": int(model.cfg["ffn_dim"]),
        "max_seq_len": int(model.cfg["max_seq_len"]),
        "rope_base": float(model.cfg["rope_base"]),
        "rms_eps": float(model.cfg["rms_eps"]),
    }
    header: Dict[str, object] = {
        "__metadata__": {
            "format": "allstats_safetensors_v1",
            "allstats_config": json.dumps(cfg_meta, separators=(",", ":")),
            "step": str(step),
            "seed": str(seed),
            "trainer": "pytorch_gpu_scaling_bridge",
        }
    }

    chunks: List[bytes] = []
    offset = 0
    for name in sorted(named.keys()):
        raw_bytes = named[name].numpy().astype("<f4", copy=False).tobytes()
        end = offset + len(raw_bytes)
        header[name] = {
            "dtype": "F32",
            "shape": list(named[name].shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp_path, path)


def load_allstats_safetensors_into(
    path: Path, model: AllstatsTransformerDecoder
) -> Dict[str, str]:
    raw = path.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    buf = raw[8 + hlen :]
    meta = hdr.get("__metadata__", {})
    sd = model.state_dict()
    for k, info in hdr.items():
        if k == "__metadata__" or k not in sd:
            continue
        s, e = info["data_offsets"]
        arr = torch.frombuffer(bytearray(buf[s:e]), dtype=torch.float32).view(info["shape"]).clone()
        if k != "token_emb.weight" and k.endswith(".weight"):
            arr = arr.transpose(0, 1).contiguous()
        sd[k] = arr
    model.load_state_dict(sd, strict=False)
    return {str(k): str(v) for k, v in meta.items()}


def load_pretrain_tokens(
    jsonl_path: Path, tokenizer: AllstatsBpeTokenizer, limit: int, label: str = "train"
) -> List[int]:
    total_docs = count_jsonl_lines(jsonl_path, limit)
    log_every = max(1, min(1000, total_docs // 10)) if total_docs > 0 else 1000
    t0 = time.perf_counter()
    tokens: List[int] = []
    seen = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if limit > 0 and seen >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tokens.extend(tokenizer.encode(rec["text"], add_bos=True, add_eos=True))
            seen += 1
            if seen == 1 or seen % log_every == 0 or seen == total_docs:
                dt = max(time.perf_counter() - t0, 1e-6)
                rate = seen / dt
                eta = max(0.0, (total_docs - seen) / max(rate, 1e-6))
                pct = (100.0 * seen) / max(1, total_docs)
                print(
                    f"  [Tokenize {label}] {fmt_bar(seen, total_docs)} {pct:5.1f}% "
                    f"({seen:,}/{total_docs:,} docs) | {len(tokens):,} tokens | "
                    f"{rate:.0f} docs/s | ETA {eta:.1f}s",
                    flush=True,
                )
    return tokens


def _encode_chat_messages(
    messages: List[Dict[str, str]], tokenizer: AllstatsBpeTokenizer, seq_len: int
) -> Optional[Tuple[List[int], List[int]]]:
    ids: List[int] = [BPE_BOS_ID]
    masked: List[bool] = [True]
    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        content = str(msg.get("content", "")).strip()
        tag_toks = tokenizer.encode(f"<|{role}|>\n", add_bos=False, add_eos=False)
        body_toks = tokenizer.encode(f"{content}\n<|end|>\n", add_bos=False, add_eos=False)
        ids.extend(tag_toks)
        masked.extend([True] * len(tag_toks))
        is_asst = role == "assistant"
        ids.extend(body_toks)
        masked.extend([not is_asst] * len(body_toks))
    ids.append(BPE_EOS_ID)
    masked.append(True)

    if len(ids) > seq_len + 1 and all(masked[1 : seq_len + 1]):
        first_unmasked = next((idx for idx, m in enumerate(masked) if not m), None)
        if first_unmasked is not None:
            ctx_keep = max(1, seq_len // 3)
            start = max(0, first_unmasked - ctx_keep)
            full_ids = ids[start : start + seq_len + 1]
            full_mask = masked[start : start + seq_len + 1]
        else:
            full_ids = ids[: seq_len + 1]
            full_mask = masked[: seq_len + 1]
    else:
        full_ids = ids[: seq_len + 1]
        full_mask = masked[: seq_len + 1]
    if len(full_ids) < 4:
        return None
    inp = full_ids[:-1]
    tgt = [BPE_PAD_ID if full_mask[j + 1] else full_ids[j + 1] for j in range(len(inp))]
    if all(t == BPE_PAD_ID for t in tgt):
        return None
    while len(inp) < seq_len:
        inp.append(BPE_PAD_ID)
        tgt.append(BPE_PAD_ID)
    return inp, tgt


def build_sft_pairs(
    jsonl_path: Path,
    tokenizer: AllstatsBpeTokenizer,
    seq_len: int,
    limit: int,
    label: str = "SFT",
) -> List[Tuple[List[int], List[int]]]:
    total_docs = count_jsonl_lines(jsonl_path, limit)
    log_every = max(1, min(1000, total_docs // 10)) if total_docs > 0 else 1000
    t0 = time.perf_counter()
    pairs: List[Tuple[List[int], List[int]]] = []
    seen = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if limit > 0 and seen >= limit:
                break
            line = line.strip()
            if not line:
                continue
            seen += 1
            rec = json.loads(line)
            if isinstance(rec.get("messages"), list):
                encoded = _encode_chat_messages(rec["messages"], tokenizer, seq_len)
                if encoded is not None:
                    pairs.append(encoded)
            else:
                topic = (
                    rec.get("indicator") or rec.get("scheme") or rec.get("topic") or "statistik"
                )
                msgs = [
                    {
                        "role": "system",
                        "content": "Anda adalah Allstats AI, asisten statistik resmi Indonesia.",
                    },
                    {
                        "role": "user",
                        "content": f"Jelaskan definisi atau keterangan mengenai {topic}.",
                    },
                    {
                        "role": "assistant",
                        "content": f"{rec['text'].strip()} [{rec['document_id']}]",
                    },
                ]
                encoded = _encode_chat_messages(msgs, tokenizer, seq_len)
                if encoded is not None:
                    pairs.append(encoded)

            if seen == 1 or seen % log_every == 0 or seen == total_docs:
                dt = max(time.perf_counter() - t0, 1e-6)
                rate = seen / dt
                eta = max(0.0, (total_docs - seen) / max(rate, 1e-6))
                pct = (100.0 * seen) / max(1, total_docs)
                print(
                    f"  [Encode {label}] {fmt_bar(seen, total_docs)} {pct:5.1f}% "
                    f"({seen:,}/{total_docs:,} rows) | valid={len(pairs):,} | "
                    f"{rate:.0f} rows/s | ETA {eta:.1f}s",
                    flush=True,
                )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Allstats AI GPU LLM Scaling Trainer")
    parser.add_argument("--family", choices=list(LLM_PRESETS.keys()), default="micro")
    parser.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    parser.add_argument("--tokenizer", default="checkpoints/bpe_v0.1.json")
    parser.add_argument("--train-jsonl", default="data/processed/allstats_v0.1/train.jsonl")
    parser.add_argument("--val-jsonl", default="data/processed/allstats_v0.1/validation.jsonl")
    parser.add_argument("--sft-jsonl", default="", help="Optional JSONL with {\"messages\":...} for SFT")
    parser.add_argument("--train-bpe-out", default="", help="If set, trains BPE JSON from --train-jsonl")
    parser.add_argument("--bpe-vocab", type=int, default=16384)
    parser.add_argument("--bpe-min-freq", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-docs", type=int, default=0, help="0 = load all docs")
    parser.add_argument("--resume", default="", help="Optional .safetensors checkpoint to resume")
    parser.add_argument("--output", default="checkpoints/gpu_bridge_micro.safetensors")
    parser.add_argument("--export-parity-json", default="")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.train_bpe_out:
        train_bpe_to_json(
            Path(args.train_jsonl),
            args.bpe_vocab,
            Path(args.train_bpe_out),
            min_freq=args.bpe_min_freq,
            max_docs=args.max_docs,
        )
        if args.steps <= 0:
            return
        args.tokenizer = args.train_bpe_out

    if args.steps <= 0:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = AllstatsBpeTokenizer(Path(args.tokenizer))
    cfg = dict(LLM_PRESETS[args.family])
    cfg["vocab_size"] = tokenizer.vocab_size
    seq_len = min(args.seq_len, int(cfg["max_seq_len"])) if args.seq_len > 0 else int(cfg["max_seq_len"])

    model = AllstatsTransformerDecoder(cfg).to(device)
    resumed_step = 0
    if args.resume:
        meta = load_allstats_safetensors_into(Path(args.resume), model)
        resumed_step = int(meta.get("step", "0"))
        print(f"Resumed weights from {args.resume} (previous step={resumed_step})")

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"=== Allstats GPU Scaling Trainer ===\n"
        f"[Stage 1/4] Model siap: family={args.family} | mode={args.mode} | device={device} (amp={use_amp}) | "
        f"params={n_params:,} | vocab={cfg['vocab_size']} | seq_len={seq_len}",
        flush=True,
    )

    doc_limit = args.max_docs if args.max_docs > 0 else (500 if args.steps <= 25 else 0)
    print(f"[Stage 2/4] Memuat & mentokenisasi dataset ({args.mode})...", flush=True)
    t_load = time.perf_counter()
    train_stream: List[int] = []
    val_stream: List[int] = []
    sft_train: List[Tuple[List[int], List[int]]] = []
    sft_val: List[Tuple[List[int], List[int]]] = []

    if args.mode == "pretrain":
        train_stream = load_pretrain_tokens(
            Path(args.train_jsonl), tokenizer, doc_limit, label="train"
        )
        if len(train_stream) < seq_len + 2:
            raise RuntimeError("Not enough training tokens for requested seq_len")
        val_path = Path(args.val_jsonl)
        if args.eval_every > 0 and val_path.exists():
            val_stream = load_pretrain_tokens(val_path, tokenizer, doc_limit, label="val")
        print(
            f"[Stage 2/4] Selesai: {len(train_stream):,} train tokens"
            + (f", {len(val_stream):,} val tokens" if val_stream else "")
            + f" dalam {(time.perf_counter()-t_load):.2f}s",
            flush=True,
        )
    else:
        sft_src = Path(args.sft_jsonl) if args.sft_jsonl else Path(args.train_jsonl)
        all_pairs = build_sft_pairs(sft_src, tokenizer, seq_len, doc_limit, label="SFT")
        if len(all_pairs) < 2:
            raise RuntimeError("Not enough SFT pairs loaded")
        rng_split = random.Random(args.seed)
        rng_split.shuffle(all_pairs)
        val_n = min(128, max(1, len(all_pairs) // 10)) if (args.eval_every > 0 and len(all_pairs) >= 10) else 0
        sft_val = all_pairs[:val_n]
        sft_train = all_pairs[val_n:]
        print(
            f"[Stage 2/4] Selesai: {len(sft_train):,} SFT train pairs"
            + (f", {len(sft_val):,} val pairs" if sft_val else "")
            + f" dalam {(time.perf_counter()-t_load):.2f}s",
            flush=True,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, args.steps // 10)
    rng = random.Random(args.seed)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def sample_batch(from_val: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        if args.mode == "pretrain":
            stream = val_stream if (from_val and len(val_stream) > seq_len + 1) else train_stream
            max_start = len(stream) - seq_len - 1
            for _ in range(args.batch_size):
                st = rng.randint(0, max_start)
                xs.append(stream[st : st + seq_len])
                ys.append(stream[st + 1 : st + 1 + seq_len])
        else:
            pool = sft_val if (from_val and sft_val) else sft_train
            for _ in range(args.batch_size):
                x_seq, y_seq = rng.choice(pool)
                xs.append(x_seq)
                ys.append(y_seq)
        return (
            torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
        )

    @torch.no_grad()
    def eval_val_loss() -> Optional[float]:
        has_val = (args.mode == "pretrain" and len(val_stream) > seq_len + 1) or (
            args.mode == "sft" and len(sft_val) > 0
        )
        if not has_val:
            return None
        model.eval()
        tot = 0.0
        n_b = max(1, args.eval_batches)
        for _ in range(n_b):
            xb, yb = sample_batch(from_val=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(xb)
                    loss = F.cross_entropy(
                        logits.view(-1, int(cfg["vocab_size"])),
                        yb.view(-1),
                        ignore_index=BPE_PAD_ID,
                    )
            else:
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.view(-1, int(cfg["vocab_size"])),
                    yb.view(-1),
                    ignore_index=BPE_PAD_ID,
                )
            tot += float(loss.item())
        model.train()
        return tot / float(n_b)

    out_path = Path(args.output)
    model.train()
    t0 = time.perf_counter()
    log_every = max(1, min(50, args.steps // 20))
    print(
        f"[Stage 3/4] Memulai training {args.steps:,} steps "
        f"(eff_batch={args.batch_size * args.grad_accum}, save_every={args.save_every}, eval_every={args.eval_every})...",
        flush=True,
    )
    for step in range(args.steps):
        lr = lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_batch(from_val=False)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(xb)
                    loss = F.cross_entropy(
                        logits.view(-1, int(cfg["vocab_size"])),
                        yb.view(-1),
                        ignore_index=BPE_PAD_ID,
                    )
            else:
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.view(-1, int(cfg["vocab_size"])),
                    yb.view(-1),
                    ignore_index=BPE_PAD_ID,
                )
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_step = resumed_step + step + 1
        do_eval = args.eval_every > 0 and (step + 1) % args.eval_every == 0
        do_save = args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps
        val_str = ""
        if do_eval:
            print(f"  [Eval] menghitung val_loss ({args.eval_batches} batch)...", flush=True)
            vl = eval_val_loss()
            if vl is not None:
                val_str = f" | val_loss={vl:.4f}"

        if step == 0 or (step + 1) % log_every == 0 or step + 1 == args.steps or do_eval:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            done_steps = step + 1
            toks_s = (done_steps * args.batch_size * args.grad_accum * seq_len) / elapsed
            steps_s = done_steps / elapsed
            eta = max(0.0, (args.steps - done_steps) / max(steps_s, 1e-6))
            pct = (100.0 * done_steps) / max(1, args.steps)
            print(
                f"  [Train] {fmt_bar(done_steps, args.steps)} {pct:5.1f}% "
                f"({done_steps:,}/{args.steps:,}, total={total_step:,}) | "
                f"lr={lr:.6f} | loss={accum_loss:.4f}{val_str} | {toks_s:.0f} tok/s | ETA {eta:.1f}s",
                flush=True,
            )

        if do_save:
            save_allstats_safetensors(out_path, model, total_step, args.seed)
            print(f"  [Save] checkpoint berkala step={total_step} -> {out_path}", flush=True)

    final_step = resumed_step + args.steps
    print(f"[Stage 4/4] Menyimpan checkpoint akhir step={final_step} -> {out_path}...", flush=True)
    save_allstats_safetensors(out_path, model, final_step, args.seed)
    print(
        f"[Stage 4/4] Tersimpan: {out_path} ({out_path.stat().st_size:,} bytes)",
        flush=True,
    )

    if args.export_parity_json:
        print("[Stage 4/4] Mengekspor fixture paritas PyTorch...", flush=True)
        model.eval()
        sample_prompt = "Tingkat Pengangguran Terbuka (TPT) adalah persentase"
        sample_ids = tokenizer.encode(sample_prompt, add_bos=True, add_eos=False)[:seq_len]
        with torch.no_grad():
            x_eval = torch.tensor([sample_ids], dtype=torch.long, device=device)
            logits_fp32 = model.float()(x_eval)[0, -1, :].detach().cpu().tolist()
        parity_payload = {
            "prompt": sample_prompt,
            "input_ids": sample_ids,
            "last_token_logits": logits_fp32,
        }
        parity_path = Path(args.export_parity_json)
        parity_path.parent.mkdir(parents=True, exist_ok=True)
        parity_path.write_text(json.dumps(parity_payload), encoding="utf-8")
        print(f"[Parity] Fixture tersimpan -> {parity_path}", flush=True)


if __name__ == "__main__":
    main()
