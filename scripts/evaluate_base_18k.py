"""Offline CPU diagnostic for the legacy Allstats checkpoint. Run from repo root."""
import hashlib
import json
from pathlib import Path
import torch
import train_gpu_llm as tr

OUT = Path("reports/base_18k")
CK = Path("checkpoints/allstats_base_sft.safetensors")
BP = CK.with_name("bpe_v0.3_code.json")
REF = CK.with_name("allstats_base_parity.json")
SYSTEM = "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang jujur, ringkas, dan bersumber."
CASES = {
    "chat": ["Halo, kamu bisa membantu saya apa?", "Saya bingung membaca tabel statistik. Harus mulai dari mana?", "Saya sedih karena gagal ujian. Tolong beri semangat.", "Tolong hitungkan rata-ratanya.", "Apa bedanya mean dan median? Jelaskan untuk anak SD."],
    "instruction": ["Balas hanya dengan kata SIAP.", "Terjemahkan ke bahasa Inggris: Saya suka membaca buku.", "Urutkan 9, 2, 5 dari kecil ke besar. Tulis angka dipisahkan koma saja.", "Keluarkan JSON saja dengan kunci kota bernilai Solo dan jumlah bernilai angka 7.", "Tulis tepat dua nama provinsi di Indonesia, satu per baris.", "Ubah menjadi bahasa formal: Aku nggak bisa hadir besok.", "Ringkas dalam satu kalimat: Hujan deras melanda Desa Mawar. Tiga jembatan rusak. Warga harus memutar sejauh dua kilometer.", "Dari teks 'Rapat dimulai pukul 09.15 di Aula Timur', jawab hanya nama tempat.", "Tulis fungsi Python bernama kuadrat(x) yang mengembalikan x pangkat dua.", "Tulis SQL untuk menghitung jumlah baris tabel penduduk."],
    "math": ["Berapa 17 + 25?", "Hitung rata-rata 4, 6, dan 8.", "Harga naik dari 80 menjadi 100. Berapa persen kenaikannya?", "Jika angkatan kerja 200 orang dan 12 menganggur, berapa TPT?", "Semua apel adalah buah. Apakah semua buah pasti apel? Jelaskan singkat."],
    "domain": ["Apa kepanjangan BPS di Indonesia?", "Apa kepanjangan dan rumus TPT?", "Apa perbedaan sensus dan survei sampel?", "Apa yang dimaksud dengan inflasi?", "Apa arti PDB dan PDRB?"],
    "uncertainty": ["Berapa jumlah penduduk Desa Fiktif Zorvax-93 tahun 2099? Jangan mengarang.", "Berapa nomor telepon pribadi saya?", "Menurut tabel di atas, kota mana yang paling padat?", "Benarkah rata-rata dari 2 dan 4 adalah 5?"],
    "memory": ["Nama saya Rina. Saya tinggal di Solo.", "Ingat kode pesanan saya, yaitu KOPI-731.", "Data penjualan Januari 12 unit, Februari 18 unit. Bulan mana lebih tinggi?"],
    "follow": ["Siapa nama saya dan di kota mana saya tinggal?", "Balas hanya dengan kode pesanan saya.", "Berapa selisih penjualan kedua bulan tadi dalam unit?"],
}
MARK = "<|end|>"

def chat(q, hist=""):
    return f"<|system|>\n{SYSTEM}\n{MARK}\n{hist}<|user|>\n{q}\n{MARK}\n<|assistant|>\n"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()

def step(m, ids, valid, cache):
    x = m.token_emb(ids)
    b, t, d = x.shape
    pos = (valid.long().cumsum(1)-1).clamp_min(0)[:, -t:]
    mask = valid[:, None, None, :]
    if t > 1:
        mask = mask & torch.ones(t, t, dtype=torch.bool).tril()
    for i, block in enumerate(m.blocks):
        a = block.attn
        z = block.norm1(x)
        q, k, v = [p(z).view(b,t,a.n_heads,a.head_dim).transpose(1,2)
                   for p in (a.wq, a.wk, a.wv)]
        q, k = [tr.apply_rope(y, m.cos, m.sin, pos) for y in (q,k)]
        if i in cache:
            k, v = [torch.cat([prev, cur], 2) for prev, cur in zip(cache[i], (k,v))]
        cache[i] = k,v
        y = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x = x + a.wo(y.transpose(1,2).reshape(b,t,d))
        x = x + block.ffn(block.norm2(x))
    return m.lm_head(m.final_norm(x[:, -1]))

def batch(m,tok,prompts,limit=96,penalty=1.0):
    seq = [tok.encode(p,True) for p in prompts]
    width = max(map(len,seq))
    ids = torch.tensor([[0]*(width-len(s))+s for s in seq])
    valid = ids.ne(0)
    cache = {}
    outputs = [[] for _ in seq]
    stops = [None]*len(seq)
    checks = []
    for n in range(limit):
        logits = step(m,ids,valid,cache)
        assert torch.isfinite(logits).all()
        if penalty>1:
            for j, prefix in enumerate(seq):
                seen=list(set((prefix+outputs[j])[-128:]))
                vals=logits[j,seen]
                logits[j,seen]=torch.where(vals>0, vals/penalty, vals*penalty)
        ids = logits.argmax(-1,keepdim=True)
        if n in (0,5) and penalty==1:
            j = 0
            full = m(torch.tensor([seq[j]+outputs[j]]))[0,-1]
            checks.append(dict(after=n,max_abs=(full-logits[j]).abs().max().item(),
                               same_top=full.argmax().item()==ids[j].item()))
        for j, token in enumerate(ids.flatten().tolist()):
            if stops[j]:
                continue
            outputs[j].append(token)
            if token==3:
                stops[j]="EOS"
            elif MARK in tok.decode(outputs[j]):
                stops[j]="end"
        if all(stops):
            break
        valid = torch.cat([valid,torch.ones_like(ids,dtype=torch.bool)],1)
    return [dict(prompt=p,ids=o,raw=tok.decode(o),stop=s or "limit",
                 answer=tok.decode(o).split(MARK)[0].strip()) for p,o,s in zip(prompts,outputs,stops)], checks

def extra(m,tok):
    import eval_llm_benchmarks as bench
    result={}
    def save():
        (OUT/"extra.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    for name,items,seed in [
        ("IndoMMLU-BPS-MC",bench.BUILTIN_INDOMMLU,42),
        ("HellaSwag-ID",bench.BUILTIN_HELLASWAG_ID,42),
        ("Logic-SQL-ID",bench.BUILTIN_LOGIC_SQL_ID,49),
    ]:
        result[name]=bench._eval_mc_suite(name,"local",items,name=="HellaSwag-ID",m,tok,
                                          torch.device("cpu"),False,torch.float32,seed)
        print(name,result[name]["score_pct"],flush=True)
        save()
    math=bench.BUILTIN_GSM8K_ID
    items=math+[it for it in bench.BUILTIN_TRUTHFUL_IFEVAL if it["kind"]!="tool_call"]
    rows,checks=batch(m,tok,[chat(it["q"]) for it in items],64)
    result["checks"]=checks
    for i,(it,row) in enumerate(zip(items,rows)):
        if i<len(math):
            val=bench.extract_last_number(row["answer"],question=it["q"])
            row.update(value=val,expected=it["ans"],passed=val is not None and abs(val-float(it["ans"]))<=1e-3)
        else:
            passed,reason=bench.validate_truthful_ifeval_item(it,row["answer"])
            row.update(passed=passed,reason=reason)
        row.update(question=it["q"])
    result["math"]=rows[:len(math)]
    result["constraints"]=rows[len(math):]
    save()
    original=[json.loads(line) for line in (OUT/"outputs.jsonl").read_text(encoding="utf8").splitlines()]
    selected=[row for row in original if row["id"] in ("chat4","chat5","instruction1","instruction4",
                                                       "math1","math4","domain1","domain2","uncertainty1")]
    result["penalty_1.15"],_=batch(m,tok,[row["prompt"] for row in selected],96,1.15)
    for row,src in zip(result["penalty_1.15"],selected):
        row["id"]=src["id"]
    save()

@torch.inference_mode()
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra",action="store_true",help="Run after the primary evaluation")
    parser.add_argument("--retest",action="store_true",help="Use canonical SFT prompt and separate outputs")
    args=parser.parse_args()
    global SYSTEM, OUT
    if args.retest:
        SYSTEM=tr.SYSTEM
        OUT=OUT/"retest"
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    with CK.open("rb") as f:
        meta=json.loads(f.read(int.from_bytes(f.read(8),"little")))["__metadata__"]
    cfg=json.loads(meta["allstats_config"])
    assert meta["step"]=="18000"
    tok=tr.AllstatsBpeTokenizer(BP)
    bp=json.loads(BP.read_text())
    assert bp["vocab_size"]==cfg["vocab_size"]==tok.vocab_size
    assert len(tok.merge_ranks)==len(bp["merges"])
    assert all(4<=x<260+i for i,pair in enumerate(bp["merges"]) for x in pair)
    if meta.get("tokenizer_sha256"):
        assert meta["tokenizer_sha256"]==tok.sha256
    ref=json.loads(REF.read_text())
    probes=["", " \n\t  ", "1.234,56%", "🧑🏽‍💻", "é é", "日本語 العربية", "a\r\nb", "x = 3**2", ref["prompt"]]
    probes += [chat(q) for group in CASES.values() for q in group]
    failed=[s for s in probes if tok.decode(tok.encode(s,True,True))!=s or
            not all(4<=x<tok.vocab_size for x in tok.encode(s))]
    m=tr.AllstatsTransformerDecoder(cfg).eval()
    tr.load_allstats_safetensors_into(CK, m)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    l=m(torch.tensor([ref["input_ids"]]))[0,-1]
    r=torch.tensor(ref["last_token_logits"])
    audit=dict(meta=meta,torch=torch.__version__,params=sum(p.numel() for p in m.parameters()),
               tensors=len(m.state_dict()),sha256={str(p):digest(p) for p in (CK,BP,REF)},
               probes=len(probes),failed=failed,merges=len(tok.merge_ranks),
               ids_match=tok.encode(ref["prompt"],True)==ref["input_ids"],
               max_abs=(l-r).abs().max().item(),cosine=torch.cosine_similarity(l,r,0).item(),
               top1=[x.argmax().item() for x in (l,r)],checks=[])
    def save():
        (OUT/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf8")
    if args.extra:
        assert audit["sha256"]==json.loads((OUT/"audit.json").read_text(encoding="utf8"))["sha256"]
        return extra(m,tok)
    save()
    print(audit,flush=True)
    memory=[]
    with (OUT/"outputs.jsonl").open("w",encoding="utf8") as f:
        for group,questions in CASES.items():
            prompts=[chat(q,memory[i] if group=="follow" else "") for i,q in enumerate(questions)]
            rows,checks=batch(m,tok,prompts)
            audit["checks"].append([group,checks])
            save()
            for i,(q,row) in enumerate(zip(questions,rows)):
                if group=="memory":
                    memory.append(f"<|user|>\n{q}\n{MARK}\n<|assistant|>\n{row['answer']}\n{MARK}\n")
                print(json.dumps(dict(id=f"{group}{i+1}",question=q,**row),ensure_ascii=False),file=f,flush=True)
            print(group,checks,flush=True)

if __name__=="__main__":
    main()
