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
import struct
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


def _local_safetensors_step(path: Path) -> int:
    if not path.is_file():
        return -1
    try:
        with path.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        return int(hdr.get("__metadata__", {}).get("step", "0"))
    except Exception:
        return -1


def _local_phase_step(exp_dir: Path, phase_stem: str) -> int:
    done_p = exp_dir / f"{phase_stem}.done.json"
    ckpt_p = exp_dir / f"{phase_stem}.safetensors"
    st = _local_safetensors_step(ckpt_p)
    if done_p.is_file():
        try:
            dj = json.loads(done_p.read_text(encoding="utf-8"))
            st = max(st, int(dj.get("step", -1)))
        except Exception:
            pass
    return st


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


def pull_state(api, hf_hub_download, repo_id: str, drive_out: Path, experiment_id: str, revision: str) -> Dict[str, object]:
    drive_out.mkdir(parents=True, exist_ok=True)
    exp_dir = drive_out / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    token = _load_hf_token() or None

    try:
        repo_files = set(api.list_repo_files(repo_id=repo_id, repo_type="model", revision=revision))
    except Exception as exc:
        return {"pulled": [], "skipped": [], "note": f"repo tidak tersedia/kosong ({exc})"}

    exp_prefix = f"outputs/{experiment_id}/"
    remote_steps: Dict[str, int] = {}
    manifest_rf = f"{exp_prefix}sync_manifest.json"
    if manifest_rf in repo_files:
        try:
            dl_m = Path(hf_hub_download(repo_id=repo_id, filename=manifest_rf, repo_type="model", revision=revision, token=token))
            mf = json.loads(dl_m.read_text(encoding="utf-8"))
            for stem, st_val in (mf.get("phase_steps") or {}).items():
                remote_steps[str(stem)] = max(remote_steps.get(str(stem), -1), int(st_val))
        except Exception:
            pass
    done_files = [rf for rf in repo_files if rf.startswith(exp_prefix) and rf.endswith(".done.json")]
    for rf in done_files:
        try:
            dl = Path(hf_hub_download(repo_id=repo_id, filename=rf, repo_type="model", revision=revision, token=token))
            dj = json.loads(dl.read_text(encoding="utf-8"))
            stem = Path(rf).name[: -len(".done.json")]
            remote_steps[stem] = max(remote_steps.get(stem, -1), int(dj.get("step", 0)))
        except Exception:
            pass

    pulled: List[str] = []
    skipped: List[str] = []
    targets = sorted(
        rf
        for rf in repo_files
        if (rf.startswith("outputs/bpe_v0.3_") and rf.endswith(".json"))
        or (rf.startswith(exp_prefix) and any(rf.endswith(sfx) for sfx in ALLOWED_EXP_SUFFIXES))
    )
    for rf in targets:
        rel = rf[len("outputs/") :]
        dst = drive_out / rel
        if rf.startswith(exp_prefix):
            fname = Path(rf).name
            stem = next((fname[: -len(sfx)] for sfx in ALLOWED_EXP_SUFFIXES if fname.endswith(sfx)), "")
            l_step = _local_phase_step(exp_dir, stem) if stem else -1
            if l_step >= 0:
                r_step = remote_steps.get(stem, -1)
                if r_step <= l_step and (dst.is_file() or fname.endswith(".train_state.pt")):
                    skipped.append(rel)
                    continue
        elif dst.is_file():
            skipped.append(rel)
            continue
        dl = Path(hf_hub_download(repo_id=repo_id, filename=rf, repo_type="model", revision=revision, token=token))
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp")
        shutil.copy2(dl, tmp)
        os.replace(tmp, dst)
        pulled.append(rel)

    return {"pulled": pulled, "skipped": skipped}


def _write_sync_metadata(drive_out: Path, experiment_id: str, repo_id: str) -> None:
    exp_dir = drive_out / experiment_id
    if exp_dir.is_dir():
        phase_steps: Dict[str, int] = {}
        for ckpt in sorted(exp_dir.glob("*.safetensors")):
            stem = ckpt.stem
            phase_steps[stem] = _local_phase_step(exp_dir, stem)
        m_path = exp_dir / "sync_manifest.json"
        tmp_m = m_path.with_name(f"{m_path.name}.tmp")
        tmp_m.write_text(
            json.dumps({"experiment_id": experiment_id, "phase_steps": phase_steps}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_m, m_path)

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


def push_state(api, repo_id: str, drive_out: Path, experiment_id: str, public: bool = False) -> Dict[str, object]:
    _write_sync_metadata(drive_out, experiment_id, repo_id)
    pairs = collect_push_files(drive_out, experiment_id)
    exp_dir = drive_out / experiment_id
    manifest_p = exp_dir / "sync_manifest.json"
    if manifest_p.is_file():
        pairs.append((manifest_p, f"outputs/{experiment_id}/sync_manifest.json"))
    readme_p = drive_out / "README.md"
    if readme_p.is_file():
        pairs.append((readme_p, "README.md"))
    if not pairs:
        return {"pushed": [], "repo_url": f"https://huggingface.co/{repo_id}"}
    api.create_repo(repo_id=repo_id, repo_type="model", private=(not public), exist_ok=True)
    pushed: List[str] = []
    for local_p, remote_p in pairs:
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_p,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Sync {remote_p}",
        )
        pushed.append(remote_p)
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
        res = push_state(api, args.repo_id, args.drive_out, args.experiment_id, public=args.public)
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
