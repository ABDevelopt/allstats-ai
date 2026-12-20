#!/usr/bin/env python3
"""Pull latest code in Colab or push selected code changes to the Git repo."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

DEFAULT_REPO_URL = "https://github.com/ABDevelopt/allstats-ai.git"
DEFAULT_BRANCH = "main"
BLOCKED_NAMES = {".env", "cookie.txt"}
BLOCKED_SUFFIXES = (".safetensors", ".bin", ".pt", ".sqlite", ".db", ".csv", ".xlsx", ".pem", ".key")


def _git(repo_dir: Path | None, *args: str, capture: bool = False) -> str:
    cmd = ["git"]
    if repo_dir is not None:
        cmd.extend(["-C", str(repo_dir)])
    cmd.extend(args)
    res = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return res.stdout.strip() if capture else ""


def _default_repo_dir(action: str) -> Path:
    if action == "pull" and Path("/content").is_dir():
        return Path("/content/allstats-intelligent")
    return Path(".")


def _assert_safe_paths(paths: list[str]) -> None:
    for raw in paths:
        p = Path(raw)
        parts = {part.lower() for part in p.parts}
        name = p.name.lower()
        if (
            name in BLOCKED_NAMES
            or name.startswith(".env.")
            or "sessions" in parts
            or name.endswith(BLOCKED_SUFFIXES)
        ):
            raise ValueError(f"Menolak staging file sensitif/artefak: {raw}")


def pull_repo(repo_dir: Path, repo_url: str, branch: str) -> str:
    if not (repo_dir / ".git").exists():
        if repo_dir.exists() and any(repo_dir.iterdir()):
            raise RuntimeError(f"Direktori target bukan repo git dan tidak kosong: {repo_dir}")
        if repo_dir.exists():
            repo_dir.rmdir()
        _git(None, "clone", "--branch", branch, repo_url, str(repo_dir))
    else:
        dirty = _git(repo_dir, "status", "--porcelain", "--untracked-files=no", capture=True)
        if dirty:
            raise RuntimeError(
                f"Ada perubahan lokal yang belum di-commit di {repo_dir}:\n{dirty}"
            )
        _git(repo_dir, "fetch", "origin", branch)
        _git(repo_dir, "checkout", branch)
        _git(repo_dir, "pull", "--ff-only", "origin", branch)
    return _git(repo_dir, "log", "-1", "--oneline", capture=True)


def push_repo(repo_dir: Path, branch: str, message: str, files: list[str]) -> str:
    if not (repo_dir / ".git").exists():
        raise RuntimeError(f"Bukan repo git: {repo_dir}")
    _assert_safe_paths(files)
    if files:
        if not message.strip():
            raise ValueError("Commit message (-m) wajib diisi saat memakai --files.")
        _git(repo_dir, "add", "--", *files)
    staged = _git(repo_dir, "diff", "--cached", "--name-only", capture=True)
    if staged:
        _assert_safe_paths(staged.splitlines())
        if not message.strip():
            raise ValueError("Commit message (-m) wajib diisi saat ada file yang di-stage.")
        _git(repo_dir, "commit", "-m", message.strip())
    ahead = int(_git(repo_dir, "rev-list", "--count", f"origin/{branch}..HEAD", capture=True))
    if ahead == 0:
        return "Tidak ada commit baru untuk di-push."
    _git(repo_dir, "push", "origin", branch)
    return _git(repo_dir, "log", "-1", "--oneline", capture=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull kode di Colab atau push kode ke repo Git")
    parser.add_argument("--action", choices=("pull", "push"), required=True)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("-m", "--message", default="", help="Pesan commit (untuk --action push)")
    parser.add_argument("--files", nargs="*", default=[], help="Daftar file eksplisit untuk di-stage")
    args = parser.parse_args()

    repo_dir = args.repo_dir if args.repo_dir is not None else _default_repo_dir(args.action)
    if args.action == "pull":
        info = pull_repo(repo_dir, args.repo_url, args.branch)
        print(f"[Pull OK] {repo_dir} -> {info}", flush=True)
    else:
        if not args.files:
            # Allow pushing existing local commits without staging new files.
            ahead = int(_git(repo_dir, "rev-list", "--count", f"origin/{args.branch}..HEAD", capture=True))
            if ahead == 0:
                print("Sebutkan file dengan --files (atau commit dulu) sebelum push.", file=sys.stderr)
                sys.exit(2)
        info = push_repo(repo_dir, args.branch, args.message, args.files)
        print(f"[Push OK] origin/{args.branch} -> {info}", flush=True)


if __name__ == "__main__":
    main()
