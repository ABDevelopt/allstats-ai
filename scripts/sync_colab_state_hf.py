#!/usr/bin/env python3
"""
Allstats AI — Cross-account state sync (BPE + checkpoints + metadata) via Private HF Repo.

Allows continuing training seamlessly across different Google Colab accounts:
  - `pull`: downloads missing files or newer checkpoints (`step` > local step) into Google Drive `outputs/`.
  - `push`: uploads `bpe_v0.3_*.json/.meta.json` and `outputs/{EXPERIMENT_ID}/*` checkpoints/reports to a private repo.
Reads `HF_TOKEN` from environment or `.env` (never prints secrets).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import re
if __package__:
    from .checkpoint_state import sha256, verified_state, metadata
else:
    from checkpoint_state import sha256, verified_state, metadata
import sys
from typing import Dict, List


ALLOWED_EXP_SUFFIXES = (
    ".safetensors",
    ".train_state.pt",
    ".done.json",
    ".history.jsonl",
    ".audit.json",
    ".benchmarks.json",
    ".parity.json",
    ".png",
)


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


def _safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid artifact name: {name}")
    return name


def phase_of(name: str) -> str:
    for suffix in (".safetensors.train_state.pt", *ALLOWED_EXP_SUFFIXES):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    raise ValueError(f"Unknown artifact: {name}")


def collect_push_files(drive_out: Path, experiment_id: str) -> List[tuple[Path, str]]:
    pairs: List[tuple[Path, str]] = []
    if not drive_out.is_dir():
        return pairs
    for p in sorted(drive_out.glob("bpe_v0.3_*.json")):
        if p.is_file():
            pairs.append((p, f"outputs/{p.name}"))
    exp_dir = drive_out / experiment_id
    if exp_dir.is_dir():
        for p in sorted(exp_dir.iterdir()):
            if p.is_file() and any(p.name.endswith(sfx) for sfx in ALLOWED_EXP_SUFFIXES):
                pairs.append((p, f"outputs/{experiment_id}/{p.name}"))
    return pairs


def _activate(staged, backup):
    # Replace only verified files. Roll back earlier replacements on I/O errors.
    saved, installed = [], []
    try:
        for src, dst in staged:
            if dst.exists():
                old = backup / dst.name
                os.replace(dst, old)
                saved.append((old, dst))
            if src is not None:
                os.replace(src, dst)
                installed.append(dst)
    except BaseException:
        for dst in reversed(installed):
            dst.unlink(missing_ok=True)
        for old, dst in reversed(saved):
            os.replace(old, dst)
        raise


def pull_state(api, hf_hub_download, repo_id: str, drive_out: Path, experiment_id: str, revision: str) -> Dict[str, object]:
    exp_dir = drive_out / _safe_name(experiment_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    token = _load_hf_token() or None
    prefix = f"outputs/{experiment_id}/"
    manifest = prefix + "sync_manifest.json"
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model", revision=revision)
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 404:
            return {"pulled": [], "skipped": [], "note": "Repo belum tersedia"}
        raise
    if not info.sha:
        raise ValueError("Missing HF commit SHA")
    if manifest not in {item.rfilename for item in info.siblings}:
        return {"pulled": [], "skipped": [], "note": "No published experiment"}

    def download(remote):
        return Path(hf_hub_download(repo_id=repo_id, filename=remote, repo_type="model",
                                    revision=info.sha, token=token))

    mf = json.loads(download(manifest).read_text(encoding="utf8"))
    if mf.get("experiment_id") != experiment_id or mf.get("format") != 2:
        raise ValueError("Missing or incompatible verified sync manifest")
    selected, skipped, staged = set(), [], []
    for stem, step in mf["phase_steps"].items():
        ckpt = exp_dir / f"{_safe_name(stem)}.safetensors"
        local_step = int(metadata(ckpt)["step"]) if ckpt.exists() else -1
        if local_step < int(step):
            selected.add(stem)
        elif local_step == int(step):
            # Repair interrupted installations of the same revision, never
            # silently overwrite a different branch at the same step.
            if sha256(ckpt) != mf["files"][prefix + ckpt.name]:
                raise ValueError(f"Divergent checkpoint at step {step}: {stem}")
            try:
                verified_state(ckpt)
            except (ValueError, FileNotFoundError):
                selected.add(stem)
    with tempfile.TemporaryDirectory(dir=drive_out) as tmp:
        temp = Path(tmp)
        backup = temp / "previous"
        backup.mkdir()
        tokenizers = set()
        for remote, checksum in mf["files"].items():
            if remote.startswith(prefix):
                name = _safe_name(remote[len(prefix):])
                if phase_of(name) not in selected:
                    skipped.append(remote)
                    continue
                dst = exp_dir / name
            elif remote.startswith("outputs/bpe_v0.3_") and remote.endswith(".json"):
                name = _safe_name(remote[len("outputs/"):])
                dst = drive_out / name
                if not name.endswith(".meta.json"):
                    tokenizers.add(checksum)
                if dst.exists():
                    if sha256(dst) != checksum:
                        raise ValueError(f"Different local tokenizer artifact: {name}")
                    skipped.append(remote)
                    continue
            else:
                raise ValueError(f"Unexpected manifest path {remote}")
            src = temp / name
            shutil.copyfile(download(remote), src)
            if sha256(src) != checksum:
                raise ValueError(f"Checksum mismatch: {name}")
            staged.append((src, dst))
        for stem in selected:
            ckpt = temp / f"{stem}.safetensors"
            state = verified_state(ckpt)
            if state["scheduler_step"] != mf["phase_steps"][stem] or state["tokenizer_sha256"] not in tokenizers:
                raise ValueError(f"Invalid checkpoint package: {stem}")
            del state  # Release the memory map before moving staged files on Windows.
            for suffix in ALLOWED_EXP_SUFFIXES + (".safetensors.train_state.pt",):
                name = stem + suffix
                if (exp_dir / name).exists() and not (temp / name).exists():
                    staged.append((None, exp_dir / name))
        _activate(staged, backup)
    return {"pulled": [str(dst.relative_to(drive_out)) for src, dst in staged if src], "skipped": skipped}


def _write_sync_metadata(drive_out: Path, experiment_id: str, repo_id: str, pairs) -> None:
    exp_dir = drive_out / _safe_name(experiment_id)
    exp_dir.mkdir(exist_ok=True, parents=True)
    steps = {}
    hashes = {remote: sha256(local) for local, remote in pairs}
    for ckpt in exp_dir.glob("*.safetensors"):
        state = verified_state(ckpt)
        if state["tokenizer_sha256"] not in {hashes[r] for _, r in pairs if r.startswith("outputs/bpe_v0.3_")}:
            raise ValueError(f"Missing matching tokenizer for {ckpt}")
        steps[ckpt.stem] = state["scheduler_step"]
    manifest = {"format": 2, "experiment_id": experiment_id, "phase_steps": steps, "files": hashes}
    m_path = exp_dir / "sync_manifest.json"
    tmp = m_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    os.replace(tmp, m_path)

    readme_p = drive_out / "README.md"
    readme_txt = (
        f"# Allstats AI ({experiment_id})\n\n"
        "Model & checkpoint kompatibel **Pure Rust (`QuantizedDecoder` INT8 + KV-Cache)** serta **PyTorch**.\n\n"
        "## Isi Repositori\n"
        f"- `outputs/bpe_v0.3_*.json` — Tokenizer Byte-Level BPE\n"
        f"- `outputs/{experiment_id}/*.safetensors` — Bobot model per fase (`stage1a`, `cur_4_stats`, `stage2_sft`, `stage3_dpo`)\n"
        f"- `outputs/{experiment_id}/*.train_state.pt` & `*.done.json` — State & penanda lanjut pelatihan lintas akun Colab\n"
        f"- `outputs/{experiment_id}/*.benchmarks.json`, `*.audit.json`, `*.parity.json` — Laporan uji & paritas Rust\n\n"
        "## Lanjutkan Pelatihan di Google Colab\n"
        f"Set `HF_MODEL_REPO = \"{repo_id}\"` di Tahap 2 `notebooks/allstats_colab_train.ipynb` dengan Secret `HF_TOKEN` aktif.\n"
    )
    tmp_r = readme_p.with_name(f"{readme_p.name}.tmp")
    tmp_r.write_text(readme_txt, encoding="utf-8")
    os.replace(tmp_r, readme_p)


def push_state(api, repo_id: str, drive_out: Path, experiment_id: str, public: bool = False, revision: str = "main") -> Dict[str, object]:
    pairs = collect_push_files(drive_out, _safe_name(experiment_id))
    if not pairs:
        return {"pushed": []}
    _write_sync_metadata(drive_out, experiment_id, repo_id, pairs)
    exp_dir = drive_out / experiment_id
    manifest_p = exp_dir / "sync_manifest.json"
    if manifest_p.is_file():
        pairs.append((manifest_p, f"outputs/{experiment_id}/sync_manifest.json"))
    readme_p = drive_out / "README.md"
    if readme_p.is_file():
        pairs.append((readme_p, "README.md"))
    api.create_repo(repo_id=repo_id, repo_type="model", private=(not public), exist_ok=True)
    from huggingface_hub import CommitOperationAdd, hf_hub_download
    info = api.repo_info(repo_id=repo_id, repo_type="model", revision=revision)
    remote_manifest = f"outputs/{experiment_id}/sync_manifest.json"
    if remote_manifest in {item.rfilename for item in info.siblings}:
        source = hf_hub_download(repo_id=repo_id, repo_type="model", filename=remote_manifest,
                                 revision=info.sha, token=_load_hf_token() or None)
        remote = json.loads(Path(source).read_text(encoding="utf8"))
        local = json.loads(manifest_p.read_text(encoding="utf8"))
        for phase, step in remote["phase_steps"].items():
            current = local["phase_steps"].get(phase, -1)
            key = f"outputs/{experiment_id}/{phase}.safetensors"
            if current < step or (current == step and remote.get("files", {}).get(key) != local["files"][key]):
                raise ValueError(f"Remote phase {phase} is newer or divergent. Pull before pushing.")
    operations = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)) for local, remote in pairs]
    api.create_commit(repo_id=repo_id, repo_type="model", operations=operations,
                      parent_commit=info.sha, revision=revision,
                      commit_message=f"Sync verified experiment {experiment_id}")
    pushed = [remote for _, remote in pairs]
    return {"pushed": pushed, "public": public, "repo_url": f"https://huggingface.co/{repo_id}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync & share Allstats AI BPE & checkpoints via HuggingFace Repo")
    parser.add_argument("--action", choices=("pull", "push"), required=True)
    parser.add_argument("--repo-id", required=True, help="HF model repo, e.g. username/allstats-state")
    parser.add_argument("--drive-out", type=Path, required=True, help="Path to Google Drive outputs/ directory")
    parser.add_argument("--experiment-id", required=True, help="Experiment directory name, e.g. base_allstats_v0.3_48k")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--public", action="store_true", help="Make/share HF model repo publicly (default private)")
    args = parser.parse_args()

    token = _load_hf_token()
    if not token:
        print("Error: HF_TOKEN tidak ditemukan di environment atau .env.", file=sys.stderr)
        sys.exit(1)

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError("Paket `huggingface_hub` belum terpasang.") from exc

    api = HfApi(token=token)
    if args.action == "pull":
        res = pull_state(api, hf_hub_download, args.repo_id, args.drive_out, args.experiment_id, args.revision)
    else:
        res = push_state(api, args.repo_id, args.drive_out, args.experiment_id, public=args.public, revision=args.revision)
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
