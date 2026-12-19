"""Offline regressions for supervised chat, loss, checkpoint and evaluation."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
import torch.nn.functional as F
import audit_training_data as audit
import build_sft_dpo_mix as mix
import colab_chat
import eval_llm_benchmarks as bench
import train_gpu_llm as tr


def dialog(*texts):
    return [{"role": ("user", "assistant")[i % 2], "content": text}
            for i, text in enumerate(texts)]


class SFTTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bpe = self.root / "bpe.json"
        self.bpe.write_text(json.dumps({"vocab_size": 260, "merges": []}))
        self.tok = tr.AllstatsBpeTokenizer(self.bpe)
        torch.manual_seed(31)

    def test_invalid_tokenizer(self):
        for merges in [[[4, 260]], [[4, 5], [4, 5]], [[3, 5]]]:
            self.bpe.write_text(json.dumps({"vocab_size": 260+len(merges), "merges": merges}))
            with self.assertRaises(ValueError):
                tr.AllstatsBpeTokenizer(self.bpe)

    def test_all_targets_and_boundaries(self):
        msgs = dialog("A", "7", "B", "12")
        x, y = tr._encode_chat_messages(msgs, self.tok, 256, pad_to_seq_len=False)
        self.assertEqual(x[0], 2)
        self.assertEqual(y[-1], 3)
        self.assertEqual(self.tok.decode(y), "7\n<|end|>\n12\n<|end|>\n")
        self.assertTrue(all(a == b or b == 0 for a, b in zip(x[1:], y)))
        self.assertEqual(self.tok.decode(x), colab_chat.format_chat_prompt(msgs[:-1]) + "12\n<|end|>\n")
        self.assertIsNone(tr._encode_chat_messages(msgs, self.tok, len(x)-1))
        self.assertEqual(tr._encode_chat_messages(msgs, self.tok, len(x)), (x, y))
        _, last = tr._encode_chat_messages(msgs, self.tok, 256, last_assistant_only=True)
        self.assertEqual(self.tok.decode(last), "12\n<|end|>\n")

    def test_schema(self):
        for msgs in [dialog("a",""), dialog("a","ok","b"), dialog("a","<|end|>"),
                     dialog("a","b")[::-1], dialog("a","b") + [None]]:
            self.assertIsNone(tr._encode_chat_messages(msgs, self.tok, 256))
            self.assertFalse(mix._is_clean_sft_messages(msgs))
        with self.assertRaises(ValueError):
            tr._sft_record_to_pair({"text":"raw"}, self.tok, 256)
        for a in ["0", "Ya", "42"]:
            self.assertTrue(mix._is_clean_sft_messages(dialog("contoh", a)))

    def test_prefix_leakage(self):
        rows = [{"messages": dialog("awal", a, b, "akhir")} for a,b in [("1","x"),("2","y")]]
        with self.assertRaisesRegex(ValueError, "leakage"):
            tr._verify_zero_record_overlap(rows[:1], rows[1:], "SFT")
        rows = mix._build_local_instruction_pool()
        tr._verify_zero_record_overlap(*[[r for r in rows if r["split"] == split]
                                         for split in ["train", "validation"]], "SFT")

    def test_prompt(self):
        self.assertEqual(mix.SYSTEM_BPS, colab_chat.DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(bench.format_chat_prompt("abc"), colab_chat.format_chat_prompt(
            [{"role":"system","content":mix.SYSTEM_BPS}, *dialog("abc")]))

    def test_audit_rejects_partial_and_leaked_turns(self):
        path = self.root / "sample.jsonl"
        path.write_text(json.dumps({"messages": dialog("Q", "7", "next", "8")}))
        full = audit._scan_sft_file(path, self.tok, 256, 10, 42)
        self.assertEqual(len(full["_seen_prompts"]), 2)
        self.assertEqual(full["eos_lost_rows"], 0)
        short = audit._scan_sft_file(path, self.tok, 64, 10, 42)
        self.assertEqual(short["eos_lost_rows"], 1)

    def test_accumulated_update_matches_combined_batch(self):
        path = self.root / "train.jsonl"
        path.write_text("\n".join(json.dumps({"messages": dialog(q, a)})
                                  for q, a in [("A", "0"), ("B", "tujuh belas")]))
        models = []
        for batch, accum in [(1, 2), (2, 1)]:
            out = self.root / f"batch{batch}.safetensors"
            args = ["train", "--mode", "sft", "--tokenizer", str(self.bpe), "--sft-jsonl", str(path),
                    "--steps", "1", "--batch-size", str(batch), "--grad-accum", str(accum),
                    "--output", str(out), "--no-sft-packing"]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(torch.cuda, "is_available", return_value=False):
                tr.main()
            model = tr.AllstatsTransformerDecoder(dict(tr.LLM_PRESETS["micro"], vocab_size=260))
            meta = tr.load_allstats_safetensors_into(out, model, self.tok.sha256)
            self.assertEqual(json.loads(meta["sft_provenance"])["train"], tr.sha256(path))
            models.append(model)
        for a,b in zip(*[m.parameters() for m in models]):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)

    def test_fraction(self):
        for s, value in [("adalah (1/2).", .5), ("#### 3 / 4", .75), ("1/0", None),
                         ("Hasil: -3/2", -1.5), ("12,5%", 12.5), ("1.000", 1000)]:
            self.assertEqual(bench.extract_last_number(s), value)

    def test_packing_and_loss(self):
        model = tr.AllstatsTransformerDecoder(dict(tr.LLM_PRESETS["micro"], vocab_size=260,
                                                  max_seq_len=128))
        pairs = [tr._encode_chat_messages(dialog(q,a), self.tok, 128, pad_to_seq_len=False)
                 for q,a in [("A","2"),("B","panjang")]]
        x,y,doc,pos,_ = tr.pack_sft_pairs(pairs, 128)
        self.assertEqual(x.shape[0], 1)
        logits = model(x, doc, pos)
        for idx in [1,2]:
            xx = x[doc==idx].unsqueeze(0)
            torch.testing.assert_close(logits[doc==idx], model(xx)[0], atol=2e-6, rtol=1e-5)
        full = F.cross_entropy(logits.flatten(0,1), y.flatten(), ignore_index=0)
        model.grad_checkpoint = True
        hidden = model(x,doc,pos,return_hidden=True)
        chunk = tr.chunked_cross_entropy(hidden,model.lm_head,y,chunk_size=16)
        torch.testing.assert_close(chunk, full)
        chunk.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_trainer_and_resume(self):
        train = self.root / "train.jsonl"
        val = self.root / "val.jsonl"
        out = self.root / "tiny.safetensors"
        train.write_text("\n".join(json.dumps({"messages":dialog(q,a)}) for q,a in [("A","B"),("C","DEF")]))
        val.write_text(json.dumps({"messages":dialog("X","Z")}))
        args = ["train", "--mode", "sft", "--tokenizer", str(self.bpe), "--sft-jsonl", str(train),
                "--sft-val-jsonl", str(val), "--steps", "2", "--batch-size", "1", "--grad-accum", "2",
                "--output", str(out), "--eval-every", "10", "--eval-batches", "1", "--cosine-total-steps","4"]
        def run(argv):
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(torch.cuda, "is_available", return_value=False):
                tr.main()
        run(args)
        model = tr.AllstatsTransformerDecoder(dict(tr.LLM_PRESETS["micro"],vocab_size=260))
        meta = tr.load_allstats_safetensors_into(out, model, self.tok.sha256)
        self.assertEqual(meta["stage_mode"],"sft")
        self.assertEqual(meta["step"],"2")
        with self.assertRaises(ValueError):
            tr.load_allstats_safetensors_into(out, model, "bad")
        run(args+["--resume",str(out)])
        self.assertEqual(tr.load_allstats_safetensors_into(out,model)["step"],"4")
        train.write_text(json.dumps({"messages":dialog("A","C")}))
        with self.assertRaisesRegex(ValueError, "dataset"):
            run(args+["--resume",str(out)])
