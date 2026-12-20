"""Offline regression tests. All model artifacts are synthetic and temporary."""
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import torch
from checkpoint_state import verified_state, sha256, sidecar_for
from corpus_splits import SplitIndex
import sync_colab_state_hf as sync


class SplitTests(unittest.TestCase):
    def test_fail_closed(self):
        row = {"document_id": "bps_a", "family_id": "fa"}
        index = SplitIndex([("train", [row])], {"bps_a": ["train", "fa"], "bps_b": ["test", "fb"]})
        self.assertEqual(index.route([row.copy()]), [dict(row, split="train")])
        for invalid in [
            {"document_id": "bps_b", "split": "train"},
            {"document_id": "missing"},
            {"document_id": "bps_a", "family_id": "fb"},
            {"source_document_ids": ["bps_a", "bps_b"]},
            {"source": "bps_cross_compare_cot", "source_document_id": "bps_a",
             "messages": [{"content": "[bps_a] [bps_b]"}]},
        ]:
            self.assertFalse(index.route([invalid]))
            with self.assertRaises(ValueError):
                index.audit([invalid], "train")
        self.assertFalse(SplitIndex([("train", [row])], {}).route([{"document_id": "bps_b"}]))


    def test_manifest_transfer_and_mix_limits(self):
        import io
        import contextlib
        from collections import Counter
        import build_sft_dpo_mix as builder
        from corpus_splits import MANIFEST, CORPUS_FILES, export_manifest, verify_files
        from sync_bps_corpus_hf import collect_corpus_files
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "source"
            dest = root / "download"
            src.mkdir()
            dest.mkdir()
            for split in ("train", "validation", "test"):
                row = {"document_id": "bps_" + split, "family_id": split,
                       "text": "Contoh data tentang kegiatan statistik di wilayah " + split + "."}
                (src / (split + ".jsonl")).write_text(json.dumps(row))
            (src / "structured_facts.jsonl").write_text(json.dumps(
                {"document_id": "bps_test", "indicator": "forbidden", "points": [["2020", 3], ["2021", 4]]}))
            for name in ("paper_facts.jsonl", "simpus_facts.jsonl", "puebi_structured.jsonl", "tutorial_sections.jsonl"):
                (src / name).write_text("{}")
            export_manifest(src, src / MANIFEST)
            for path, _ in collect_corpus_files(src, "demo", include_test=False):
                self.assertIn(path.name, CORPUS_FILES)
                shutil.copyfile(path, dest / path.name)
            self.assertFalse((dest / "test.jsonl").exists())
            self.assertEqual(verify_files(dest)["bps_test"], ["test", "test"])
            args = ["mix", "--bps-jsonl", str(dest / "train.jsonl"), "--no-hf", "--target-sft", "400",
                    "--target-dpo", "120", "--out-sft", str(root / "sft.jsonl"), "--out-dpo",
                    str(root / "dpo.jsonl"), "--max-copies", "2"]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()) as log:
                builder.main()
            summary = json.loads(log.getvalue())
            self.assertFalse(summary["ready_for_training"])
            self.assertTrue(summary["missing_by_category"])
            for kind in ("sft", "dpo"):
                text = (root / (kind + ".jsonl")).read_text(encoding="utf8")
                self.assertNotIn("forbidden", text)
                counts = Counter(text.splitlines())
                self.assertLessEqual(max(counts.values()), 2)
                self.assertEqual(len(counts), summary[kind + "_written_unique"])
            (dest / "train.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "match"):
                verify_files(dest)


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.local = Path(tmp.name) / "local"
        self.remote = Path(tmp.name) / "remote/outputs"
        self.make(self.remote, 20)
        pairs = sync.collect_push_files(self.remote, "exp")
        sync._write_sync_metadata(self.remote, "exp", "demo", pairs)
        self.api = SimpleNamespace(repo_info=lambda **kw: SimpleNamespace(
            sha="fixed", siblings=[SimpleNamespace(rfilename="outputs/exp/sync_manifest.json")]))

    def make(self, root, step):
        folder = root / "exp"
        folder.mkdir(parents=True, exist_ok=True)
        bpe = root / "bpe_v0.3_test.json"
        bpe.write_text("{}")
        ckpt = folder / "stage.safetensors"
        meta = {"step": str(step), "tokenizer_sha256": sha256(bpe), "stage_mode": "pretrain",
                "allstats_config": '{"vocab_size":300}'}
        header = json.dumps({"__metadata__": meta}).encode()
        ckpt.write_bytes(struct.pack("<Q", len(header)) + header)
        torch.save({"scheduler_step": step, "checkpoint_sha256": sha256(ckpt),
                    "tokenizer_sha256": sha256(bpe), "stage_mode": "pretrain",
                    "vocab_size": 300, "optimizer_state_dict": {}}, sidecar_for(ckpt))
        ckpt.with_suffix(".done.json").write_text(json.dumps({"step": step, "ckpt_sha256": sha256(ckpt)}))
        return ckpt

    def download(self, filename, revision, **kwargs):
        self.assertEqual(revision, "fixed")
        return self.remote.parent / filename

    def pull(self, download=None):
        with patch.object(sync, "_load_hf_token", return_value=""):
            sync.pull_state(self.api, download or self.download, "demo", self.local, "exp", "main")

    def test_package_selection(self):
        for initial in [None, 10, 30]:
            if initial:
                self.make(self.local, initial)
            self.pull()
            checkpoint = self.local / "exp/stage.safetensors"
            self.assertEqual(verified_state(checkpoint)["scheduler_step"], max(initial or 0, 20))

    def test_incomplete_or_tampered_pull(self):
        ckpt = self.make(self.local, 10)
        def fail(filename, **kwargs):
            if filename.endswith(".train_state.pt"):
                raise OSError("interrupted")
            return self.download(filename, **kwargs)
        with self.assertRaises(OSError):
            self.pull(fail)
        self.assertEqual(verified_state(ckpt)["scheduler_step"], 10)
        (self.remote / "exp/stage.done.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            self.pull()
        self.assertEqual(verified_state(ckpt)["scheduler_step"], 10)

    def test_push_cannot_overwrite_newer_remote(self):
        from unittest.mock import Mock
        self.make(self.local, 10)
        api = Mock()
        api.repo_info = self.api.repo_info
        hub = SimpleNamespace(CommitOperationAdd=lambda **kw: kw, hf_hub_download=self.download)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(sync, "_load_hf_token", return_value=""):
            with self.assertRaisesRegex(ValueError, "newer"):
                sync.push_state(api, "demo", self.local, "exp")
            api.create_commit.assert_not_called()
            self.make(self.local, 30)
            sync.push_state(api, "demo", self.local, "exp")
            api.create_commit.assert_called_once()
            commit = api.create_commit.call_args.kwargs
            self.assertEqual(commit["parent_commit"], "fixed")
            self.assertTrue(any(op["path_in_repo"].endswith("sync_manifest.json") for op in commit["operations"]))

    def test_resume_rejects_mismatch(self):
        ckpt = self.make(self.local, 10)
        state = verified_state(ckpt)
        state["scheduler_step"] = 20
        torch.save(state, sidecar_for(ckpt))
        with self.assertRaisesRegex(ValueError, "scheduler_step"):
            verified_state(ckpt)
        self.make(self.local, 10)
        shutil.copyfile(self.remote / "exp/stage.done.json", ckpt.with_suffix(".done.json"))
        with self.assertRaisesRegex(ValueError, "Stale"):
            verified_state(ckpt)

    def test_legacy_numpy_rng_state_loads_safely(self):
        import numpy as np
        import pickle

        ckpt = self.make(self.local, 10)
        state = verified_state(ckpt)
        # Pre-903b260 sidecars store ndarray MT19937 keys and omit checkpoint_sha256.
        state["np_global_rng_state"] = np.random.get_state()
        del state["checkpoint_sha256"]
        torch.save(state, sidecar_for(ckpt))
        loaded = verified_state(ckpt)
        self.assertEqual(loaded["np_global_rng_state"][1].dtype, np.uint32)

        # Stripping checkpoint_sha256 from a new-format sidecar must still fail.
        name, keys, pos, has_gauss, cached = loaded["np_global_rng_state"]
        state["np_global_rng_state"] = (name, keys.tolist(), pos, has_gauss, cached)
        torch.save(state, sidecar_for(ckpt))
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            verified_state(ckpt)

        # Present but mismatched checkpoint_sha256 on a legacy sidecar must still fail.
        state["np_global_rng_state"] = np.random.get_state()
        state["checkpoint_sha256"] = "0" * 64
        torch.save(state, sidecar_for(ckpt))
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            verified_state(ckpt)

        class _Disallowed:
            def __reduce__(self):
                return (eval, ("1+1",))

        state["bad"] = _Disallowed()
        torch.save(state, sidecar_for(ckpt))
        with self.assertRaises(pickle.UnpicklingError):
            verified_state(ckpt)


class NotebookTests(unittest.TestCase):
    def test_tokenizer_before_mix_and_train_only_cache(self):
        import contextlib
        import io

        root = Path(__file__).resolve().parents[1]
        nb = json.loads((root / "notebooks/allstats_colab_train.ipynb").read_text(encoding="utf8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
        stage = "".join(nb["cells"][4]["source"])
        self.assertNotIn("sft_sig =", "".join(nb["cells"][3]["source"]))
        with tempfile.TemporaryDirectory() as d:
            t = Path(d)
            train = t / "train.jsonl"
            train.write_text('{"scheme":"demo"}')
            paths = {k: t / k for k in ["BPE_PATH", "BPE_META_PATH", "SFT_150K_MIX", "SFT_150K_VAL",
                                          "DPO_15K_MIX", "DPO_15K_VAL", "SFT_DPO_MANIFEST"]}
            calls = []

            def run(cmd, capture=False):
                if "--train-bpe-out" in cmd:
                    calls.append("bpe")
                    Path(cmd[cmd.index("--train-bpe-out") + 1]).write_text('{"vocab_size":260,"merges":[]}')
                else:
                    self.assertTrue(paths["BPE_PATH"].exists())
                    self.assertIn("--tokenizer", cmd)
                    calls.append("mix")
                    for opt in ("--out-sft", "--out-sft-val", "--out-dpo", "--out-dpo-val"):
                        Path(cmd[cmd.index(opt) + 1]).write_text("{}")
                    return '{"sft_count":1,"ready_for_training":true}'

            env = dict(paths, WORK_ROOT=root, BPS_CORPUS_DIR=t, TRAIN_MIX=train, BPS_TRAIN_PATH=train,
                       BPS_VAL_PATH=train, BPE_VOCAB=260, BPE_MIN_FREQ=2, SEED=42, CORPUS_VERSION="demo",
                       CONCRETE_PHASES=(), EXECUTION_MODE="data_only", ACTIVE_DATA_PHASES=("stage2_sft",),
                       USE_MULTI_SKILL_SFT=True, HF_CORPUS_REPO="", REQUIRE_BPS_REASONING_SFT=False,
                       bps_train_sha="a", bps_val_sha="b", SEQ_LEN=64, TARGET_SFT_150K=1, TARGET_DPO_15K=1,
                       MANIFEST="split_manifest.json", MIX_MAX_COPIES=4, MIX_CATEGORY_TOLERANCE=0.05,
                       sha256_file=sha256, REBUILD_DATA_ON_CONFIG_CHANGE=True, run_live=run,
                       atomic_write_json=lambda path, obj: path.write_text(json.dumps(obj)))
            with patch.dict(sys.modules, {"datasets": SimpleNamespace()}), contextlib.redirect_stdout(io.StringIO()):
                exec(stage, env)
                env["EXECUTION_MODE"] = "train_only"
                exec(stage, env)
                self.assertEqual(calls, ["bpe", "mix"])
                paths["BPE_PATH"].write_text('{"vocab_size":260,"merges":[]} ')
                with self.assertRaises(FileNotFoundError):
                    exec(stage, env)

    def test_hf_streaming_memory_limits(self):
        import contextlib
        import io
        import build_sft_dpo_mix as builder

        seen = []

        class _FakeDS:
            def __init__(self, repo):
                self.repo = repo

            def shuffle(self, seed, buffer_size):
                seen.append((self.repo, "shuffle", buffer_size))
                return self

            def __iter__(self):
                if self.repo == "nvidia/OpenMathInstruct-2":
                    yield {"problem": "2+2?", "generated_solution": "4"}
                    yield {"problem": "big", "generated_solution": "x" * 2000}

        def fake_load(repo, cfg=None, split=None, streaming=False):
            seen.append((repo, split, streaming))
            return _FakeDS(repo)

        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=fake_load)}), \
                patch.object(builder, "_release_memory") as rel, \
                contextlib.redirect_stdout(io.StringIO()):
            reason, instr, code = builder._load_hf_sft_sources(3000, 3000, 3000, 42, seq_len=32)
            dpo = builder._load_hf_dpo_sources(2000, 42)
        self.assertIn(("nvidia/OpenMathInstruct-2", "train_1M", True), seen)
        self.assertEqual(len(reason), 1)
        self.assertEqual(dpo, [])
        sft_bufs = [b for r, kind, b in seen if kind == "shuffle" and r != "HuggingFaceH4/ultrafeedback_binarized" and r != "argilla/distilabel-capybara-dpo-7k-binarized"]
        self.assertTrue(all(b <= 256 for b in sft_bufs))
        dpo_bufs = [b for r, kind, b in seen if kind == "shuffle" and r in ("HuggingFaceH4/ultrafeedback_binarized", "argilla/distilabel-capybara-dpo-7k-binarized")]
        self.assertEqual(dpo_bufs, [500, 500])
        self.assertGreaterEqual(rel.call_count, 10)

    def test_hf_gdrive_cache_reuse_and_partial_guard(self):
        import contextlib
        import io
        import build_sft_dpo_mix as builder

        with tempfile.TemporaryDirectory() as d:
            cache_dir = Path(d) / "hf_cache"

            class _FakeDS:
                def __init__(self, repo):
                    self.repo = repo

                def shuffle(self, seed, buffer_size):
                    return self

                def __iter__(self):
                    if self.repo == "hanifabdlh/LaMini-Instruction-Indonesian-Google-Translated":
                        yield {"instruction": "Tulis fungsi python", "response": "```python\nprint(1)\n```"}
                        yield {"instruction": "Hitung persentase 10 dari 50", "response": "Hasilnya 20%."}
                        yield {"instruction": "Apa ibu kota Indonesia?", "response": "Jakarta."}
                    elif self.repo == "nvidia/OpenMathInstruct-2":
                        yield {"problem": "1+1?", "generated_solution": "2"}
                        raise ConnectionError("network drop")
                    elif self.repo == "HuggingFaceH4/ultrafeedback_binarized":
                        yield {"prompt": "Halo", "chosen": "Hai!", "rejected": "Tidak"}

            def fake_load(repo, cfg=None, split=None, streaming=False):
                return _FakeDS(repo)

            # First run populates cache and refuses partial OpenMathInstruct-2 cache.
            with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=fake_load)}), \
                    patch.object(builder, "_release_memory"), \
                    contextlib.redirect_stdout(io.StringIO()):
                r1, i1, c1 = builder._load_hf_sft_sources(3000, 3000, 3000, 42, seq_len=64, cache_dir=cache_dir)
                d1 = builder._load_hf_dpo_sources(1000, 42, cache_dir=cache_dir)
            self.assertEqual((len(r1), len(i1), len(c1), len(d1)), (2, 1, 1, 1))
            sft_files = list((cache_dir / "sft").glob("*.jsonl"))
            dpo_files = list((cache_dir / "dpo").glob("*.jsonl"))
            self.assertEqual(len(sft_files), 1)
            self.assertIn("LaMini", sft_files[0].name)
            self.assertEqual(len(dpo_files), 1)
            self.assertEqual(list(cache_dir.rglob("*.tmp")), [])

            # Second run must reuse LaMini & DPO from disk without calling load_dataset for them.
            called = []

            def fail_if_cached(repo, cfg=None, split=None, streaming=False):
                called.append(repo)
                raise AssertionError(f"unexpected download: {repo}") if "LaMini" in repo or "ultrafeedback" in repo else ConnectionError("offline")

            with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=fail_if_cached)}), \
                    patch.object(builder, "_release_memory"), \
                    contextlib.redirect_stdout(io.StringIO()):
                r2, i2, c2 = builder._load_hf_sft_sources(3000, 3000, 3000, 42, seq_len=64, cache_dir=cache_dir)
                d2 = builder._load_hf_dpo_sources(1000, 42, cache_dir=cache_dir)
            self.assertEqual((len(r2), len(i2), len(c2), len(d2)), (1, 1, 1, 1))
            self.assertNotIn("hanifabdlh/LaMini-Instruction-Indonesian-Google-Translated", called)
            self.assertNotIn("HuggingFaceH4/ultrafeedback_binarized", called)

    def test_en_ratio_cap_holds_on_category_shortfall(self):
        import argparse
        import contextlib
        import io
        import build_sft_dpo_mix as builder

        with tempfile.TemporaryDirectory() as d:
            t = Path(d)
            train = t / "train.jsonl"
            rows = [{"document_id": f"bps_{i}", "family_id": f"f{i}",
                     "text": f"Penjelasan statistik resmi wilayah nomor {i} untuk pengujian."} for i in range(40)]
            train.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
            en_code = [builder._make_sft(f"Write function {i}", f"def f{i}(): return {i}", "src", "code", lang="en", split="train") for i in range(900)]
            args = argparse.Namespace(
                bps_jsonl=str(train), bps_val_jsonl="", bps_reasoning_sft=None, bps_val_reasoning_sft="",
                facts_jsonl=None, facts_val_jsonl="", paper_facts_jsonl=None, simpus_facts_jsonl=None,
                puebi_jsonl=None, tutorial_jsonl=None, out_sft=str(t / "sft.jsonl"), out_sft_val="",
                out_dpo=str(t / "dpo.jsonl"), out_dpo_val="", max_copies=1, category_tolerance=0.05,
                target_sft=3000, target_dpo=10, val_ratio=0.05, seq_len=256, tokenizer="",
                seed=42, hf_cache_dir="", no_hf_cache=True, no_hf=False,
            )
            with patch.object(builder, "_load_hf_sft_sources", return_value=([], [], en_code)), \
                    patch.object(builder, "_load_hf_dpo_sources", return_value=[]), \
                    contextlib.redirect_stdout(io.StringIO()):
                summary = builder.build_mixes(args)
            self.assertLess(summary["sft_count"], 3000)
            self.assertLessEqual(summary["sft_by_lang"].get("en", 0), builder.EN_RATIO_CAP * summary["sft_count"])


class TrainingTests(unittest.TestCase):
    def test_cpu_resume_parity_and_bad_tokenizer(self):
        import contextlib
        import io
        import subprocess
        import train_gpu_llm as trainer

        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            t = Path(d)
            train, tok = t / "train.jsonl", t / "bpe.json"
            train.write_text(json.dumps({"text": "data statistik " * 50}))
            tok.write_text('{"vocab_size":260, "merges":[]}')
            ckpt, parity = t / "run.safetensors", t / "parity.json"
            args = ["train", "--steps", "1", "--batch-size", "1", "--train-jsonl", str(train),
                    "--tokenizer", str(tok), "--output", str(ckpt), "--export-parity-json", str(parity)]
            with patch.object(trainer.torch.cuda, "is_available", return_value=False):
                for step, extra in enumerate([[], ["--resume", str(ckpt)]], start=1):
                    with patch.object(sys, "argv", args + extra):
                        trainer.main()
                    self.assertEqual(verified_state(ckpt)["scheduler_step"], step)
            cmd = ["cargo", "run", "--quiet", "--offline", "--example", "verify_scaling_bridge",
                   "--", str(ckpt), str(parity), str(tok)]
            def verify():
                return subprocess.run(cmd, capture_output=True, text=True, encoding="utf8")
            result = verify()
            self.assertEqual(result.returncode, 0, result.stderr)
            original = tok.read_bytes()
            tok.write_bytes(original + b" ")
            self.assertIn("BPE SHA-256", verify().stderr)
            tok.write_bytes(original)
            bad = json.loads(parity.read_text())
            bad["last_token_logits"].pop()
            parity.write_text(json.dumps(bad))
            self.assertIn("Invalid parity dimensions", verify().stderr)
