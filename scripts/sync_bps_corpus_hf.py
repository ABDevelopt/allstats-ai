#!/usr/bin/env python3
"""
Allstats AI — Sync processed BPS corpus (allstats_v0.3) to a Private HuggingFace Dataset repo.

Enables zero-manual-upload runs on Google Colab via `HF_CORPUS_REPO` + `HF_TOKEN`.
Reads `HF_TOKEN` from environment or `.env` (never prints or stores secrets).
"""

from __future__ import annotations

import argparse
import tempfile
import os
from pathlib import Path
import sys
from typing import List


if __package__:
    from .corpus_splits import CORPUS_FILES as DEFAULT_FILES, MANIFEST, digest, export_manifest, verify_files
else:
    from corpus_splits import CORPUS_FILES as DEFAULT_FILES, MANIFEST, digest, export_manifest, verify_files


def _load_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    env_path = Path(".env")
    if env_path.is_file():
        for raw_ln in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if ln and not ln.startswith("#") and ln.startswith("HF_TOKEN="):
                val = ln.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def collect_corpus_files(corpus_dir: Path, corpus_version: str, include_test: bool) -> List[tuple[Path, str]]:
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    for req in ("train.jsonl", "validation.jsonl"):
        if not (corpus_dir / req).is_file():
            raise FileNotFoundError(f"Required split missing: {corpus_dir / req}")

    names = list(DEFAULT_FILES)
    if include_test:
        names.append("test.jsonl")

    pairs: List[tuple[Path, str]] = []
    for name in names:
        p = corpus_dir / name
        if p.is_file():
            pairs.append((p, f"{corpus_version}/{name}"))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload processed BPS corpus to a Private HuggingFace Dataset repo")
    parser.add_argument("--repo-id", required=True, help="Target HF dataset repo, e.g. username/allstats-bps-corpus")
    parser.add_argument("--corpus-version", default="allstats_v0.3", help="Subdirectory under data/processed/ and remote prefix")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Explicit processed corpus directory")
    parser.add_argument("--public", action="store_true", help="Create public repo (default is private=True)")
    parser.add_argument("--include-test", action="store_true", help="Also upload test.jsonl (omitted by default)")
    parser.add_argument("--dry-run", action="store_true", help="Validate files and print upload plan without contacting HF")
    args = parser.parse_args()

    if "/" not in args.repo_id or len(args.repo_id.split("/")) != 2:
        raise ValueError(f"Invalid --repo-id (expected namespace/name): {args.repo_id}")

    corpus_dir = args.corpus_dir if args.corpus_dir is not None else Path(f"data/processed/{args.corpus_version}")
    def print_plan(pairs):
        print(f"Sync plan -> hf://datasets/{args.repo_id} (private={not args.public}, corpus={args.corpus_version})")
        for local_p, remote_p in pairs:
            mb = local_p.stat().st_size / (1024 * 1024)
            print(f"  - {remote_p:<46} | {mb:>6.2f} MB | sha256={digest(local_p)[:16]}...")

    pairs = collect_corpus_files(corpus_dir, args.corpus_version, include_test=args.include_test)
    if (corpus_dir / "test.jsonl").is_file():
        pairs = [(p, r) for p, r in pairs if p.name != MANIFEST]
        remote_manifest = f"{args.corpus_version}/{MANIFEST}"
        if args.dry_run:
            with tempfile.TemporaryDirectory() as temp:
                manifest = Path(temp) / MANIFEST
                export_manifest(corpus_dir, manifest)
                print_plan(pairs + [(manifest, remote_manifest)])
            print("Dry-run complete (no network upload performed).")
            return
        export_manifest(corpus_dir, corpus_dir / MANIFEST)
        pairs.append((corpus_dir / MANIFEST, remote_manifest))
    elif not verify_files(corpus_dir):
        raise ValueError("Source needs test.jsonl or a verified split_manifest.json")
    print_plan(pairs)
    if args.dry_run:
        print("Dry-run complete (no network upload performed).")
        return

    token = _load_hf_token()
    if not token:
        print("Error: HF_TOKEN tidak ditemukan di environment atau .env.", file=sys.stderr)
        sys.exit(1)

    try:
        from huggingface_hub import HfApi, CommitOperationAdd
    except ImportError as exc:
        raise ImportError("Paket `huggingface_hub` belum terpasang. Jalankan: pip install -U huggingface_hub") from exc

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=(not args.public), exist_ok=True)
    operations = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local))
                  for local, remote in pairs]
    api.create_commit(repo_id=args.repo_id, repo_type="dataset", operations=operations,
                      commit_message=f"Sync verified corpus {args.corpus_version}")
    print(f"Done! Set di Colab Tahap 2: HF_CORPUS_REPO = \"{args.repo_id}\"")


if __name__ == "__main__":
    main()
