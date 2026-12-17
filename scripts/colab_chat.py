#!/usr/bin/env python3
"""
Interactive Chat Runner for Allstats AI in Google Colab or local Python.

Features:
  - Auto-discovers latest checkpoint in Google Drive (`/content/drive/MyDrive/allstats-ai/outputs/`)
    with priority: dpo -> sft -> midtrain -> pretrain, or local `checkpoints/`.
  - Multi-turn chat memory automatically trimmed to model `max_seq_len`.
  - Slash commands: /help, /reset, /temp <val>, /max <tok>, /sys <prompt>, /rag, /exit.
  - Works both directly from a Colab cell (`interactive_chat(...)`) and CLI (`--prompt` or interactive).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_gpu_llm import (  # noqa: E402
    AllstatsBpeTokenizer,
    AllstatsTransformerDecoder,
    load_allstats_safetensors_into,
)

DEFAULT_SYSTEM_PROMPT = (
    "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang membantu analisis data BPS, "
    "penalaran kuantitatif, pemrograman, dan instruksi umum secara akurat serta jujur."
)


def _read_ckpt_full_meta(ckpt_path: Path) -> Dict[str, str]:
    with ckpt_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta = hdr.get("__metadata__", {})
    return {str(k): str(v) for k, v in meta.items()}


def _read_ckpt_meta(ckpt_path: Path) -> Tuple[Dict[str, object], str]:
    meta = _read_ckpt_full_meta(ckpt_path)
    cfg = json.loads(meta["allstats_config"])
    step = str(meta.get("step", "?"))
    return cfg, step


def discover_checkpoint_and_tokenizer(
    ckpt_arg: str = "", tok_arg: str = ""
) -> Tuple[Path, Path]:
    drive_out = Path("/content/drive/MyDrive/allstats-ai/outputs")
    ckpt_candidates = [
        drive_out / "allstats_base_dpo.safetensors",
        drive_out / "allstats_base_sft.safetensors",
        drive_out / "allstats_base_midtrain.safetensors",
        drive_out / "allstats_base_pretrain.safetensors",
        drive_out / "allstats_small_dpo.safetensors",
        drive_out / "allstats_small_sft.safetensors",
        drive_out / "allstats_small_pretrain.safetensors",
        REPO_ROOT / "checkpoints/allstats_base_dpo.safetensors",
        REPO_ROOT / "checkpoints/allstats_base_sft.safetensors",
        REPO_ROOT / "checkpoints/colab_smoke_sft.safetensors",
        REPO_ROOT / "checkpoints/gpu_bridge_micro.safetensors",
    ]
    tok_candidates = [
        drive_out / "bpe_v0.3_48k.json",
        drive_out / "bpe_v0.3_code.json",
        REPO_ROOT / "checkpoints/bpe_v0.3_48k.json",
        REPO_ROOT / "checkpoints/bpe_v0.3_code.json",
        REPO_ROOT / "checkpoints/bpe_v0.2.json",
        REPO_ROOT / "checkpoints/bpe_v0.1.json",
        REPO_ROOT / "checkpoints/colab_smoke_bpe.json",
    ]

    ckpt_path = Path(ckpt_arg) if ckpt_arg else next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            "Checkpoint .safetensors tidak ditemukan. Berikan --checkpoint <path/ke/model.safetensors>."
        )

    tok_path = Path(tok_arg) if tok_arg else None
    if tok_path is None or not tok_path.exists():
        meta = _read_ckpt_full_meta(ckpt_path)
        cfg = json.loads(meta["allstats_config"])
        need_vocab = int(cfg["vocab_size"])
        need_sha = meta.get("tokenizer_sha256", "")
        if need_sha:
            for cand in tok_candidates:
                if cand.exists():
                    t_cand = AllstatsBpeTokenizer(cand)
                    if t_cand.sha256 == need_sha:
                        tok_path = cand
                        break
        if tok_path is None:
            for cand in tok_candidates:
                if cand.exists():
                    t_cand = AllstatsBpeTokenizer(cand)
                    if t_cand.vocab_size == need_vocab:
                        tok_path = cand
                        break
        if tok_path is None:
            tok_path = next((p for p in tok_candidates if p.exists()), None)

    if tok_path is None or not tok_path.exists():
        raise FileNotFoundError(
            "Tokenizer BPE .json tidak ditemukan. Berikan --tokenizer <path/ke/bpe.json>."
        )
    return ckpt_path, tok_path


def _load_bps_snippets(bps_jsonl: Optional[Path], limit: int = 8000) -> List[Tuple[set[str], str, str]]:
    if bps_jsonl is None or not bps_jsonl.exists():
        return []
    docs: List[Tuple[set[str], str, str]] = []
    with bps_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(docs) >= limit:
                break
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            txt = str(rec.get("text") or "").strip()
            if len(txt) < 40:
                continue
            words = set(re.findall(r"[a-z0-9]{3,}", txt.lower()))
            if words:
                docs.append((words, str(rec.get("document_id") or "bps"), txt[:600]))
    return docs


def _retrieve_context(query: str, index: List[Tuple[set[str], str, str]], top_k: int = 2) -> str:
    if not index:
        return ""
    q_words = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    if not q_words:
        return ""
    scored: List[Tuple[int, str, str]] = []
    for d_words, doc_id, snip in index:
        overlap = len(q_words & d_words)
        if overlap > 0:
            scored.append((overlap, doc_id, snip))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return ""
    lines = ["Konteks referensi BPS:"]
    for _, doc_id, snip in scored[:top_k]:
        lines.append(f"- [{doc_id}] {snip}")
    return "\n".join(lines)


def format_chat_prompt(messages: List[Dict[str, str]]) -> str:
    parts: List[str] = []
    for m in messages:
        role = m["role"].strip().lower()
        content = m["content"].strip()
        parts.append(f"<|{role}|>\n{content}\n<|end|>\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def trim_history_to_fit(
    messages: List[Dict[str, str]],
    tokenizer: AllstatsBpeTokenizer,
    max_seq_len: int,
    reserve_new_tokens: int,
) -> List[Dict[str, str]]:
    budget = max(64, max_seq_len - reserve_new_tokens - 16)
    cur = list(messages)
    while len(cur) > 2:
        prompt = format_chat_prompt(cur)
        tok_len = len(tokenizer.encode(prompt, add_bos=True, add_eos=False))
        if tok_len <= budget:
            break
        # Drop oldest user(+assistant) exchange right after system message
        if cur[0]["role"] == "system":
            drop_n = 2 if (len(cur) > 3 and cur[1]["role"] == "user" and cur[2]["role"] == "assistant") else 1
            del cur[1 : 1 + drop_n]
        else:
            cur.pop(0)
    return cur


class AllstatsColabChat:
    """Reusable stateful multi-turn chat session around AllstatsTransformerDecoder."""

    def __init__(
        self,
        checkpoint: Optional[str | Path] = None,
        tokenizer: Optional[str | Path] = None,
        bps_jsonl: Optional[str | Path] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.3,
        top_k: int = 40,
        repetition_penalty: float = 1.15,
        max_new_tokens: int = 192,
        use_rag: bool = False,
    ) -> None:
        ckpt_path, tok_path = discover_checkpoint_and_tokenizer(
            str(checkpoint or ""), str(tokenizer or "")
        )
        cfg, step = _read_ckpt_meta(ckpt_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AllstatsBpeTokenizer(tok_path)
        if int(cfg["vocab_size"]) != self.tok.vocab_size:
            raise ValueError(
                f"Vocab mismatch: checkpoint={cfg['vocab_size']} vs tokenizer={self.tok.vocab_size}"
            )
        self.model = AllstatsTransformerDecoder(cfg).to(self.device)
        load_allstats_safetensors_into(
            ckpt_path, self.model, expected_tokenizer_sha256=self.tok.sha256
        )
        self.model.eval()
        self.ckpt_path = ckpt_path
        self.tok_path = tok_path
        self.step = step
        self.max_seq_len = int(cfg["max_seq_len"])

        self.system_prompt = system_prompt
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.max_new_tokens = int(max_new_tokens)
        self.use_rag = bool(use_rag)
        self.rag_index = _load_bps_snippets(Path(bps_jsonl) if bps_jsonl else None)
        self.history: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]

        n_params = sum(p.numel() for p in self.model.parameters())
        print(
            f"[Allstats Chat Ready] ckpt={ckpt_path.name} (step={step}) | "
            f"params={n_params:,} | vocab={self.tok.vocab_size:,} | ctx={self.max_seq_len} | "
            f"device={self.device} | rag_docs={len(self.rag_index):,}",
            flush=True,
        )

    def reset(self) -> None:
        self.history = [{"role": "system", "content": self.system_prompt}]

    def ask(self, user_text: str) -> Tuple[str, float]:
        content = user_text.strip()
        if self.use_rag and self.rag_index:
            ctx = _retrieve_context(content, self.rag_index)
            if ctx:
                content = f"{ctx}\n\nPertanyaan: {content}"

        turn_msgs = self.history + [{"role": "user", "content": content}]
        turn_msgs = trim_history_to_fit(turn_msgs, self.tok, self.max_seq_len, self.max_new_tokens)
        prompt = format_chat_prompt(turn_msgs)

        t0 = time.perf_counter()
        reply = self.model.generate(
            self.tok,
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            return_only_new=True,
        ).strip()
        dt = time.perf_counter() - t0
        if not reply:
            reply = "(model tidak menghasilkan token baru)"
        # Save clean user query in history so RAG snippets don't bloat later turns
        self.history.append({"role": "user", "content": user_text.strip()})
        self.history.append({"role": "assistant", "content": reply})
        if len(self.history) > 21:
            self.history = [self.history[0]] + self.history[-16:]
        return reply, dt


def interactive_chat(
    checkpoint: Optional[str | Path] = None,
    tokenizer: Optional[str | Path] = None,
    bps_jsonl: Optional[str | Path] = None,
    temperature: float = 0.3,
    top_k: int = 40,
    max_new_tokens: int = 192,
    use_rag: bool = False,
) -> None:
    session = AllstatsColabChat(
        checkpoint=checkpoint,
        tokenizer=tokenizer,
        bps_jsonl=bps_jsonl,
        temperature=temperature,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        use_rag=use_rag,
    )
    print(
        "Ketik pesan lalu tekan Enter. Perintah: /reset, /temp 0.5, /max 256, /rag, /exit\n",
        flush=True,
    )
    while True:
        try:
            user_in = input("Anda > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Sesi chat selesai]", flush=True)
            break
        if not user_in:
            continue
        low = user_in.lower()
        if low in ("exit", "quit", "/exit", "/quit"):
            print("[Sesi chat selesai]", flush=True)
            break
        if low == "/help":
            print(
                "Perintah: /reset | /temp <angka> | /max <token> | /sys <teks> | /rag | /exit",
                flush=True,
            )
            continue
        if low == "/reset":
            session.reset()
            print("[Riwayat percakapan direset]", flush=True)
            continue
        if low == "/rag":
            session.use_rag = not session.use_rag
            print(f"[RAG mode={'ON' if session.use_rag else 'OFF'}]", flush=True)
            continue
        if low.startswith("/temp "):
            try:
                session.temperature = max(0.0, float(user_in.split(maxsplit=1)[1]))
                print(f"[temperature={session.temperature}]", flush=True)
            except ValueError:
                print("[Format salah, contoh: /temp 0.3]", flush=True)
            continue
        if low.startswith("/max "):
            try:
                session.max_new_tokens = max(16, int(user_in.split(maxsplit=1)[1]))
                print(f"[max_new_tokens={session.max_new_tokens}]", flush=True)
            except ValueError:
                print("[Format salah, contoh: /max 192]", flush=True)
            continue
        if low.startswith("/sys "):
            session.system_prompt = user_in.split(maxsplit=1)[1].strip() or DEFAULT_SYSTEM_PROMPT
            session.reset()
            print("[System prompt diperbarui & riwayat direset]", flush=True)
            continue

        reply, dt = session.ask(user_in)
        print(f"\nAllstats AI ({dt:.2f}s) > {reply}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Colab/CLI Chat for Allstats AI")
    parser.add_argument("--checkpoint", default="", help="Path ke .safetensors (opsional, auto-detect Drive/lokal)")
    parser.add_argument("--tokenizer", default="", help="Path ke BPE .json (opsional, auto-detect)")
    parser.add_argument("--bps-jsonl", default="", help="Opsional JSONL korpus BPS untuk mode /rag")
    parser.add_argument("--rag", action="store_true", help="Aktifkan konteks RAG awal")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--prompt", default="", help="Mode 1x tanya tanpa loop interaktif")
    args = parser.parse_args()

    if args.prompt:
        session = AllstatsColabChat(
            checkpoint=args.checkpoint,
            tokenizer=args.tokenizer,
            bps_jsonl=args.bps_jsonl,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            use_rag=args.rag,
        )
        reply, dt = session.ask(args.prompt)
        print(f"Allstats AI ({dt:.2f}s) > {reply}", flush=True)
        return

    interactive_chat(
        checkpoint=args.checkpoint,
        tokenizer=args.tokenizer,
        bps_jsonl=args.bps_jsonl,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        use_rag=args.rag,
    )


if __name__ == "__main__":
    main()
