"""Canonical split membership for local and distributed corpora. No test text is exported."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

MANIFEST = "split_manifest.json"
CORPUS_FILES = (
    "train.jsonl", "validation.jsonl", MANIFEST,
    "bps_reasoning_ifeval_sft.jsonl", "bps_reasoning_ifeval_sft_val.jsonl",
    "structured_facts.jsonl", "structured_facts_val.jsonl",
    "paper_facts.jsonl", "simpus_facts.jsonl", "puebi_structured.jsonl",
    "tutorial_sections.jsonl", "corpus_stats.json", "processed_manifest.json",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def export_manifest(root: Path, destination: Path) -> None:
    members = {}
    families = {}
    for split in ("train", "validation", "test"):
        with (root / f"{split}.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                did, family = row["document_id"], row["family_id"]
                if not did or not family or members.get(did, [split, family]) != [split, family]:
                    raise ValueError(f"Invalid/duplicate document {did}")
                if families.setdefault(family, split) != split:
                    raise ValueError(f"Cross-split family {family}")
                members[did] = [split, family]
    hashes = {n: digest(root / n) for n in CORPUS_FILES if n != MANIFEST and (root / n).is_file()}
    tmp = destination.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"files": hashes, "documents": members}, sort_keys=True), encoding="utf8")
    tmp.replace(destination)


def verify_files(root: Path) -> dict:
    manifest = root / MANIFEST
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text(encoding="utf8"))
    for name in set(CORPUS_FILES) - {MANIFEST}:
        path = root / name
        expected = data["files"].get(name)
        if expected or path.exists():
            if not expected or not path.is_file() or digest(path) != expected:
                raise ValueError(f"Corpus does not match {MANIFEST}: {name}")
    return data["documents"]


class SplitIndex:
    def __init__(self, splits, manifest):
        self.docs = {}
        self.families = {}
        self.blocked = 0
        for split, rows in splits:
            for row in rows:
                self.add(row.get("document_id") or row.get("source_document_id"), row.get("family_id"), split)
        if manifest:
            for did, (split, family) in manifest.items():
                if split != "test" and self.docs.get(did) != (split, family):
                    raise ValueError(f"Corpus split mismatch: {did}")
                self.add(did, family, split)
            if self.docs.keys() != manifest.keys():
                raise ValueError("Incomplete split manifest")

    def add(self, did, family, split):
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split {split}")
        if did and self.docs.setdefault(did, (split, family)) != (split, family):
            raise ValueError(f"Cross-split document {did}")
        if family and self.families.setdefault(family, split) != split:
            raise ValueError(f"Cross-split family {family}")

    def resolve(self, row):
        """Allow only known sources. An explicit label cannot override canonical membership."""
        did = row.get("source_document_id") or row.get("document_id") or row.get("section_id") or row.get("item_id")
        family = row.get("family_id")
        ids = set(row.get("source_document_ids") or [])
        if row.get("source") == "bps_cross_compare_cot":
            for msg in row.get("messages", []):
                ids.update(re.findall(r"\[(bps_[^\]\s]+)\]", msg.get("content", "")))
            if len(ids) < 2:
                return None
            row["source_document_ids"] = sorted(ids)
        memberships = {self.docs.get(x, (None,))[0] for x in ids}
        if did in self.docs:
            split, canonical = self.docs[did]
            memberships.add(split)
            if canonical and not family:
                row["family_id"] = canonical
        if family in self.families:
            memberships.add(self.families[family])
        if len(memberships) != 1:
            return None
        split = memberships.pop()
        label = str(row.get("split") or "").lower()
        if label in ("val", "valid", "dev"):
            label = "validation"
        if split not in ("train", "validation") or (label and split != label):
            return None
        return split

    def route(self, rows, *, validation_only=False):
        valid = []
        for row in rows:
            split = self.resolve(row)
            if split and (not validation_only or split == "validation"):
                row["split"] = split
                valid.append(row)
            else:
                self.blocked += 1
        return valid

    def audit(self, rows, split):
        for row in rows:
            if any(row.get(k) for k in ("source_document_id", "source_document_ids", "document_id", "family_id")):
                if self.resolve(row) != split:
                    raise ValueError(f"Unverified {split} source: {row.get('source_document_id')}")
