"""Shared verification for trainer, Colab and state sync."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata(path: Path) -> dict:
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < size <= min(path.stat().st_size - 8, 100_000_000):
            raise ValueError(f"Invalid checkpoint header: {path}")
        return json.loads(stream.read(size))["__metadata__"]


def sidecar_for(path: Path) -> Path:
    primary = Path(f"{path}.train_state.pt")
    alternate = path.with_suffix(".train_state.pt")
    if primary.exists() and alternate.exists():
        raise ValueError(f"Ambiguous optimizer state for {path}")
    return alternate if alternate.exists() else primary


def verified_state(path: Path, *, tokenizer_sha=None, family=None, seq_len=None, mode=None) -> dict:
    import numpy as np
    import torch

    meta = metadata(path)
    step = int(meta["step"])
    tok = meta["tokenizer_sha256"]
    if step < 0 or not tok or (tokenizer_sha is not None and tok != tokenizer_sha):
        raise ValueError(f"Invalid tokenizer or step for {path}")
    checksum = sha256(path)
    done = path.with_suffix(".done.json")
    if done.is_file():
        marker = json.loads(done.read_text(encoding="utf8"))
        if (int(marker["step"]) != step or marker.get("ckpt_sha256") != checksum
                or marker.get("tokenizer_sha256", tok) != tok):
            raise ValueError(f"Stale completion marker for {path}")
    # Allowlist only legacy NumPy MT19937 RNG state globals; keep weights_only=True.
    with torch.serialization.safe_globals([
        np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType
    ]):
        state = torch.load(sidecar_for(path), map_location="cpu", weights_only=True, mmap=True)
    np_state = state.get("np_global_rng_state")
    legacy_pre_sha = (
        "checkpoint_sha256" not in state
        and isinstance(np_state, tuple)
        and len(np_state) == 5
        and isinstance(np_state[1], np.ndarray)
        and np_state[1].dtype == np.uint32
    )
    expected = {"scheduler_step": step, "tokenizer_sha256": tok,
                "checkpoint_sha256": None if legacy_pre_sha else checksum,
                "stage_mode": meta["stage_mode"], "family": family, "seq_len": seq_len,
                "vocab_size": json.loads(meta["allstats_config"])["vocab_size"]}
    for key, value in expected.items():
        if value is not None and state.get(key) != value:
            raise ValueError(f"Inconsistent {key} for {path}")
    if mode is not None and state["stage_mode"] != mode:
        raise ValueError(f"Inconsistent stage for {path}")
    if not isinstance(state.get("optimizer_state_dict"), dict):
        raise ValueError(f"Missing optimizer state for {path}")
    return state
