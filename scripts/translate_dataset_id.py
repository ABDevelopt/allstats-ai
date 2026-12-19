#!/usr/bin/env python3
"""Translate English training JSONL records to Indonesian (EYD V) using open-weight LLMs.

Designed to run cleanly on Google Colab T4 (15 GB usable VRAM, Turing SM 7.5, FP16):
- --backend vllm          : In-process batched GPU inference (auto-uses dtype=float16 on SM < 8.0)
- --backend openai_compat : HTTP /v1/chat/completions client (works with llama.cpp `llama-server`,
                            `vllm serve`, Ollama, or any compatible endpoint)

Safety & fidelity guarantees:
- Protects fenced code, inline code, LaTeX math, <tool_call>/<tool_result>, and URLs with placeholders.
- Verifies exact placeholder survival, numeric token preservation (EN/ID decimal equivalence),
  length ratio, and PII scrubbing via `_acquire_common.sanitize_pii`.
- Resumable per-row JSONL output so Colab disconnects never lose completed work.
- Preserves `family_id` & `split` identically and adds `translated_from="en"` to prevent cross-split leakage.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _acquire_common import atomic_write_json, sanitize_pii

SYSTEM_TRANSLATOR = (
    "Anda adalah penerjemah profesional bahasa Inggris ke bahasa Indonesia baku sesuai EYD V/PUEBI "
    "untuk korpus AI statistik resmi (BPS), sains data, dan pemrograman.\n"
    "Aturan wajib:\n"
    "1. Kembalikan HANYA hasil terjemahan tanpa pengantar, catatan, atau penjelasan tambahan.\n"
    "2. Pertahankan SEMUA token placeholder seperti [[CODE_0]], [[ICODE_0]], [[MATH_0]], [[TOOL_0]], [[URL_0]] "
    "secara persis tanpa diubah atau dihapus.\n"
    "3. Pertahankan seluruh angka secara akurat (desimal titik/koma boleh disesuaikan ke kaidah Indonesia).\n"
    "4. Gunakan glosarium istilah resmi: GDP=PDB, CPI=IHK, standard deviation=simpangan baku, variance=varians, "
    "sample mean=rata-rata sampel, null hypothesis=hipotesis nol, p-value=nilai-p, "
    "confidence interval=selang kepercayaan, unemployment rate=Tingkat Pengangguran Terbuka, "
    "poverty line=garis kemiskinan, regression=regresi, percentage=persentase, analysis=analisis, survey=survei."
)

# Order matters: larger/nested blocks are masked before inline spans.
_PROTECTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CODE", re.compile(r"```[\s\S]*?```")),
    ("TOOL", re.compile(r"<(?:tool_call|tool_result)>[\s\S]*?</(?:tool_call|tool_result)>", re.IGNORECASE)),
    ("MATH", re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)")),
    ("URL", re.compile(r"https?://[^\s<>)\]]+")),
    ("ICODE", re.compile(r"`[^`\n]+`")),
]

_RE_PLACEHOLDER = re.compile(r"\[\[(?:CODE|TOOL|MATH|URL|ICODE)_\d+\]\]")
_RE_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_RE_BAD_PREFIX = re.compile(
    r"^(?:berikut(?: adalah)? terjemahannya|terjemahan(?: bahasa indonesia)?|hasil terjemahan|sure,?\s*here(?:'s| is))\s*:\s*",
    re.IGNORECASE,
)


def mask_protected(text: str) -> tuple[str, dict[str, str]]:
    """Replaces code, tool tags, math blocks, URLs, and inline code with immutable placeholders."""
    placeholders: dict[str, str] = {}
    out = text
    for kind, pat in _PROTECTED_PATTERNS:
        idx = 0

        def _repl(match: re.Match[str], _kind: str = kind) -> str:
            nonlocal idx
            while True:
                token = f"[[{_kind}_{idx}]]"
                idx += 1
                if token not in out and token not in placeholders:
                    break
            placeholders[token] = match.group(0)
            return token

        out = pat.sub(_repl, out)
    return out, placeholders


def unmask_protected(text: str, placeholders: dict[str, str]) -> str:
    """Restores all placeholders back to their exact original spans."""
    out = text
    for token, original in placeholders.items():
        out = out.replace(token, original)
    return out


def _canon_num(raw: str) -> str:
    """Normalizes EN/ID number formatting so 12.5 == 12,5 and 1,200 == 1.200."""
    s = raw.strip()
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
            s = "".join(parts)
        else:
            s = s.replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3 and parts[0] != "0"):
            s = "".join(parts)
    return s.rstrip("0").rstrip(".") if "." in s else (s or "0")


def _extract_numbers_outside_placeholders(text: str) -> Counter[str]:
    stripped = _RE_PLACEHOLDER.sub(" ", text)
    return Counter(_canon_num(m.group(0)) for m in _RE_NUMBER.finditer(stripped))


def _clean_model_output(text: str) -> str:
    out = (text or "").strip()
    out = _RE_BAD_PREFIX.sub("", out).strip()
    if len(out) >= 2 and out[0] == out[-1] and out[0] in ('"', "'"):
        out = out[1:-1].strip()
    return out


def validate_translation(
    masked_src: str,
    raw_translated: str,
    placeholders: dict[str, str],
) -> tuple[bool, str, str]:
    """Validates placeholder integrity, numeric parity, length ratio, and restores blocks."""
    cleaned = _clean_model_output(raw_translated)
    if not cleaned:
        return False, "empty_output", ""

    for token in placeholders:
        cnt_src = masked_src.count(token)
        cnt_dst = cleaned.count(token)
        if cnt_dst != cnt_src:
            return False, f"placeholder_mismatch:{token}:{cnt_dst}!={cnt_src}", ""

    src_nums = _extract_numbers_outside_placeholders(masked_src)
    dst_nums = _extract_numbers_outside_placeholders(cleaned)
    if src_nums != dst_nums:
        missing = src_nums - dst_nums
        extra = dst_nums - src_nums
        if missing or extra:
            return False, f"number_mismatch:miss={len(missing)}:extra={len(extra)}", ""

    src_len = max(1, len(_RE_PLACEHOLDER.sub("", masked_src).strip()))
    dst_len = len(_RE_PLACEHOLDER.sub("", cleaned).strip())
    ratio = dst_len / src_len
    if src_len >= 20 and (ratio < 0.45 or ratio > 2.0):
        return False, f"length_ratio:{ratio:.2f}", ""

    restored = sanitize_pii(unmask_protected(cleaned, placeholders))
    return True, "ok", restored


def _row_key(row: dict[str, Any], idx: int) -> str:
    for k in ("document_id", "section_id", "item_id", "id"):
        v = str(row.get(k) or "").strip()
        if v:
            return f"{k}:{v}"
    raw = json.dumps(row, ensure_ascii=False, sort_keys=True)
    return "sha:" + hashlib.blake2b(raw.encode("utf-8", errors="ignore"), digest_size=12).hexdigest() + f":{idx}"


def _is_english_row(row: dict[str, Any], include_all: bool) -> bool:
    if include_all:
        return True
    lang = str(row.get("language") or row.get("lang") or "").strip().lower()
    if lang:
        return lang == "en"
    return False


def _extract_translatable_fields(row: dict[str, Any], schema: str) -> list[tuple[tuple[str | int, ...], str]]:
    """Returns list of (path_tuple, text) fields to translate for a given row schema."""
    fields: list[tuple[tuple[str | int, ...], str]] = []
    if schema == "paper_facts":
        for k in ("title", "abstract"):
            v = str(row.get(k) or "").strip()
            if len(v) >= 6:
                fields.append(((k,), v))
    elif schema == "tutorial_sections":
        for k in ("chapter", "content"):
            v = str(row.get(k) or "").strip()
            if len(v) >= 6:
                fields.append(((k,), v))
    elif schema == "text":
        v = str(row.get("text") or "").strip()
        if len(v) >= 6:
            fields.append((("text",), v))
    elif schema == "sft":
        msgs = row.get("messages")
        if isinstance(msgs, list):
            for i, m in enumerate(msgs):
                if isinstance(m, dict) and str(m.get("role") or "") in ("user", "assistant"):
                    v = str(m.get("content") or "").strip()
                    if len(v) >= 2:
                        fields.append((("messages", i, "content"), v))
    elif schema == "dpo":
        pmsgs = row.get("prompt_messages")
        if isinstance(pmsgs, list):
            for i, m in enumerate(pmsgs):
                if isinstance(m, dict) and str(m.get("role") or "") in ("user", "assistant"):
                    v = str(m.get("content") or "").strip()
                    if len(v) >= 2:
                        fields.append((("prompt_messages", i, "content"), v))
        for k in ("chosen", "rejected"):
            v = str(row.get(k) or "").strip()
            if len(v) >= 2:
                fields.append(((k,), v))
    return fields


def _detect_schema(row: dict[str, Any], explicit: str) -> str:
    if explicit != "auto":
        return explicit
    if "abstract" in row and "title" in row:
        return "paper_facts"
    if "chapter" in row and "content" in row:
        return "tutorial_sections"
    if "prompt_messages" in row and "chosen" in row and "rejected" in row:
        return "dpo"
    if isinstance(row.get("messages"), list):
        return "sft"
    return "text"


def _set_nested(obj: Any, path: tuple[str | int, ...], val: str) -> None:
    cur = obj
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = val


def _build_user_prompt(masked_text: str) -> str:
    return f"Terjemahkan teks berikut ke bahasa Indonesia baku (EYD V):\n\n{masked_text}"


def _make_vllm_runner(args: argparse.Namespace) -> Callable[[list[str]], list[str]]:
    import torch
    from vllm import LLM, SamplingParams

    sm_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    is_turing_or_older = sm_major > 0 and sm_major < 8
    dtype = args.dtype
    if dtype == "auto":
        dtype = "float16" if is_turing_or_older else "bfloat16"

    quant = args.quantization or None
    if quant is None and "awq" in args.model.lower():
        quant = "awq"

    print(
        f"[vLLM] Loading model={args.model} | dtype={dtype} | quant={quant} | "
        f"max_model_len={args.max_model_len} | gpu_mem={args.gpu_mem_util} | eager={args.enforce_eager}",
        flush=True,
    )
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": dtype,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_mem_util,
        "enforce_eager": args.enforce_eager,
        "trust_remote_code": False,
    }
    if quant:
        llm_kwargs["quantization"] = quant

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
    )

    def _run_batch(masked_texts: list[str]) -> list[str]:
        prompts: list[str] = []
        for mt in masked_texts:
            msgs = [
                {"role": "system", "content": SYSTEM_TRANSLATOR},
                {"role": "user", "content": _build_user_prompt(mt)},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            else:
                prompts.append(f"{SYSTEM_TRANSLATOR}\n\n{_build_user_prompt(mt)}\n\nJawaban:")
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        return [o.outputs[0].text if o.outputs else "" for o in outputs]

    return _run_batch


def _make_openai_compat_runner(args: argparse.Namespace) -> Callable[[list[str]], list[str]]:
    base = args.api_base.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    api_key = (os.environ.get(args.api_key_env) or "local").strip()

    def _call_one(mt: str) -> str:
        payload = json.dumps({
            "model": args.model,
            "temperature": args.temperature,
            "max_tokens": args.max_new_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_TRANSLATOR},
                {"role": "user", "content": _build_user_prompt(mt)},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        last_err: Exception | None = None
        for attempt in range(max(1, args.retries + 1)):
            try:
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    return str(msg.get("content") or choices[0].get("text") or "")
                return ""
            except Exception as exc:
                last_err = exc
                if attempt < args.retries:
                    time.sleep(min(8.0, 1.0 * (2**attempt)))
        raise RuntimeError(f"openai_compat request failed: {last_err}")

    def _run_batch(masked_texts: list[str]) -> list[str]:
        workers = max(1, min(args.concurrency, len(masked_texts)))
        if workers == 1:
            return [_call_one(mt) for mt in masked_texts]
        results = [""] * len(masked_texts)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_call_one, mt): i for i, mt in enumerate(masked_texts)}
            for fut in as_completed(fut_map):
                results[fut_map[fut]] = fut.result()
        return results

    return _run_batch


def _load_completed_keys(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.is_file():
        return done
    with out_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            rk = str(obj.get("_src_key") or "").strip()
            if rk:
                done.add(rk)
    return done


def _process_dataset(args: argparse.Namespace) -> dict[str, Any]:
    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    done_keys = _load_completed_keys(out_path) if args.resume else set()
    if not args.resume and out_path.exists():
        out_path.unlink()

    pending: list[tuple[str, dict[str, Any], str]] = []
    skipped_done = 0
    passthrough_non_en = 0
    for idx, row in enumerate(rows):
        rk = _row_key(row, idx)
        if rk in done_keys:
            skipped_done += 1
            continue
        if not _is_english_row(row, args.include_all):
            if args.keep_non_en:
                pending.append((rk, row, "passthrough"))
            else:
                passthrough_non_en += 1
            continue
        pending.append((rk, row, "translate"))

    if args.limit > 0:
        tr_kept = 0
        limited: list[tuple[str, dict[str, Any], str]] = []
        for item in pending:
            if item[2] == "translate":
                if tr_kept >= args.limit:
                    continue
                tr_kept += 1
            limited.append(item)
        pending = limited

    tr_count = sum(1 for _, _, m in pending if m == "translate")
    print(
        f"[Translate] input={in_path.name} ({len(rows):,} rows) | already_done={skipped_done:,} | "
        f"to_translate={tr_count:,} | backend={args.backend} | dry_run={args.dry_run}",
        flush=True,
    )

    runner: Callable[[list[str]], list[str]] | None = None
    if not args.dry_run and tr_count > 0:
        runner = _make_vllm_runner(args) if args.backend == "vllm" else _make_openai_compat_runner(args)

    translated_ok = 0
    validation_failed = 0
    fail_reasons: Counter[str] = Counter()
    written = 0
    t0 = time.perf_counter()

    batch_size = max(1, args.batch_size)
    tr_items = [(rk, row) for rk, row, mode in pending if mode == "translate"]
    pt_items = [(rk, row) for rk, row, mode in pending if mode == "passthrough"]

    with out_path.open("a", encoding="utf-8", newline="\n") as out_f:
        for rk, row in pt_items:
            rec = dict(row)
            rec["_src_key"] = rk
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

        for b_start in range(0, len(tr_items), batch_size):
            batch = tr_items[b_start : b_start + batch_size]
            # Flatten all translatable fields across the batch for high vLLM GPU utilization.
            jobs: list[tuple[int, tuple[str | int, ...], str, dict[str, str]]] = []
            row_copies: list[dict[str, Any]] = []
            row_schemas: list[str] = []
            for r_i, (rk, row) in enumerate(batch):
                copy_r = json.loads(json.dumps(row, ensure_ascii=False))
                copy_r["_src_key"] = rk
                schema = _detect_schema(copy_r, args.schema)
                row_copies.append(copy_r)
                row_schemas.append(schema)
                for path, txt in _extract_translatable_fields(copy_r, schema):
                    masked, ph = mask_protected(txt)
                    jobs.append((r_i, path, masked, ph))

            if args.dry_run:
                outputs = [j[2] for j in jobs]
            else:
                assert runner is not None
                outputs = runner([j[2] for j in jobs])

            row_ok = [True] * len(batch)
            row_err: list[str] = [""] * len(batch)
            for (r_i, path, masked, ph), raw_out in zip(jobs, outputs):
                ok, reason, restored = validate_translation(masked, raw_out, ph)
                if ok:
                    _set_nested(row_copies[r_i], path, restored)
                else:
                    row_ok[r_i] = False
                    row_err[r_i] = reason
                    fail_reasons[reason.split(":")[0]] += 1

            for r_i, (rk, orig_row) in enumerate(batch):
                if row_ok[r_i]:
                    rec = row_copies[r_i]
                    if "language" in rec or row_schemas[r_i] in ("paper_facts", "tutorial_sections", "text"):
                        rec["language"] = "id"
                    if "lang" in rec or row_schemas[r_i] in ("sft", "dpo"):
                        rec["lang"] = "id"
                    rec["translated_from"] = "en"
                    rec["translator"] = "dry_run" if args.dry_run else args.model
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    translated_ok += 1
                    written += 1
                else:
                    validation_failed += 1
                    if args.keep_original_on_fail:
                        rec = dict(orig_row)
                        rec["_src_key"] = rk
                        rec["translate_status"] = f"fallback_en:{row_err[r_i]}"
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        written += 1

            out_f.flush()
            done_n = b_start + len(batch)
            elapsed = max(0.01, time.perf_counter() - t0)
            rate = done_n / elapsed
            print(
                f"  [Progress] {done_n:,}/{len(tr_items):,} | ok={translated_ok:,} | "
                f"fail={validation_failed:,} | {rate:.2f} rows/s",
                flush=True,
            )

    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "backend": args.backend,
        "model": args.model,
        "dry_run": args.dry_run,
        "total_input_rows": len(rows),
        "skipped_already_done": skipped_done,
        "skipped_non_en": passthrough_non_en,
        "translated_ok": translated_ok,
        "validation_failed": validation_failed,
        "fail_reasons": dict(fail_reasons),
        "rows_written_this_run": written,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if args.stats_json:
        atomic_write_json(Path(args.stats_json), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate English JSONL datasets to Indonesian (Colab T4 ready)")
    parser.add_argument("--input", required=True, help="Source JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path (resumable)")
    parser.add_argument("--schema", default="auto", choices=["auto", "paper_facts", "tutorial_sections", "text", "sft", "dpo"])
    parser.add_argument("--backend", default="vllm", choices=["vllm", "openai_compat"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ", help="HF model ID or served model name")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16"])
    parser.add_argument("--quantization", default="", help="Optional vLLM quantization (e.g. awq)")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--enforce-eager", action="store_true", help="Recommended on Colab T4 15GB to avoid CUDA graph OOM")
    parser.add_argument("--api-base", default="http://127.0.0.1:8080/v1", help="Base URL for openai_compat (llama-server / vllm serve)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Translate at most N English rows (0 = all)")
    parser.add_argument("--include-all", action="store_true", help="Translate rows even without language=='en'")
    parser.add_argument("--keep-non-en", action="store_true", help="Copy non-English rows through to output")
    parser.add_argument("--keep-original-on-fail", action="store_true", help="Write original EN row if validation fails")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite output instead of resuming")
    parser.add_argument("--stats-json", default="", help="Optional path for summary stats JSON")
    parser.add_argument("--dry-run", action="store_true", help="Verify masking/validation/schema without loading model")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    _process_dataset(args)


if __name__ == "__main__":
    main()
