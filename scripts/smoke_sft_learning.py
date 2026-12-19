"""Offline positive control. Fits two synthetic examples, not a generalization test."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
import train_gpu_llm as tr


def main():
    torch.set_num_threads(1)
    examples = {"A": "7", "B": "9"}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        bpe, train, out = root / "bpe.json", root / "train.jsonl", root / "model.safetensors"
        bpe.write_text(json.dumps({"vocab_size": 260, "merges": []}))
        rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
                for q, a in examples.items()]
        train.write_text("\n".join(json.dumps(r) for r in rows))
        tok = tr.AllstatsBpeTokenizer(bpe)
        model = tr.AllstatsTransformerDecoder(dict(tr.LLM_PRESETS["micro"], vocab_size=tok.vocab_size))
        torch.manual_seed(42)
        parent = tr.AllstatsTransformerDecoder(model.cfg)
        init = root / "init.safetensors"
        tr.save_allstats_safetensors(init, parent, 0, 42, tok.sha256, "pretrain")

        def predict(m):
            return {q: m.generate(tok, f"<|user|>\n{q}\n<|end|>\n<|assistant|>\n",
                                  max_new_tokens=12, temperature=0, repetition_penalty=1,
                                  return_only_new=True) for q in examples}

        before = predict(parent)
        args = ["train", "--family", "micro", "--mode", "sft", "--steps", "120", "--lr", "0.005",
                "--batch-size", "2", "--grad-accum", "2", "--tokenizer", str(bpe), "--init-from", str(init),
                "--sft-jsonl", str(train), "--output", str(out)]
        with patch.object(sys, "argv", args), patch.object(torch.cuda, "is_available", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            tr.main()
        meta = tr.load_allstats_safetensors_into(out, model, tok.sha256)
        after = predict(model)
        history = [json.loads(s) for s in out.with_suffix(".history.jsonl").read_text().splitlines()]
        first, last = history[0]["train_loss"], history[-1]["train_loss"]
        print(json.dumps(dict(family="micro", steps=meta["step"], expected=examples,
                              before=before, after=after, first_loss=first, last_loss=last), indent=2))
        if after != examples or last >= first or json.loads(meta["sft_provenance"])["parent_sha256"] != tr.sha256(init):
            raise RuntimeError("Failed SFT learning control")


if __name__ == "__main__":
    main()
