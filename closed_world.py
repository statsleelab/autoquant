"""Exhaustive, fixed-budget oracle for the Qwen quantization search comparison."""
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from assets import MODEL, MODEL_REV, DATA_REV, paths
from quant_trial import PROJECTIONS,verify_model

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"studies"/"closed-world-01"
CODES=sorted({"".join(p) for p in itertools.permutations("446688")})
SEED=81421
N=20
K=10


def read(p):
    return json.loads(p.read_text())


def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def expected(code):
    return {"model.embed_tokens":8,**{f"model.layers.{i}.{key}":int(code[i//4]) if i<24 else 8
              for i in range(28) for key in PROJECTIONS}}


def prepare():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.convert import convert
    from mlx_lm.generate import generate_step
    from mlx.utils import tree_flatten
    from safetensors import safe_open
    import struct
    src=paths()[0]
    checks={}
    for bits in (4,6,8):
        dst=OUT/"components"/str(bits)
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                stage=Path(tmp)/"weights"
                convert(str(src),str(stage),quantize=True,q_bits=bits,q_group_size=64,dtype="bfloat16")
                stage.rename(dst)
        model,tok=load(str(dst),lazy=False)
        verify_model(model,{k:bits for k in expected(CODES[0])})
        prompt=mx.array(tok.encode("The color of the sky is",add_special_tokens=False))
        outputs=[[int(t) for t,_ in generate_step(prompt,model,max_tokens=4)] for _ in range(2)]
        assert outputs[0]==outputs[1] and len(outputs[0])==4
        tensor_bytes={}
        for file in dst.glob("*.safetensors"):
            with file.open("rb") as h:
                size=struct.unpack("<Q",h.read(8))[0]; header=json.loads(h.read(size))
            tensor_bytes.update({k:v["data_offsets"][1]-v["data_offsets"][0] for k,v in header.items() if k!="__metadata__"})
        assert tensor_bytes=={k:v.nbytes for k,v in tree_flatten(model.parameters())}
        checks[str(bits)]=dict(greedy=outputs[0],tensor_bytes=tensor_bytes)
        del model
    save(OUT/"components.json",checks)


def corpus(split,count):
    from confirmation import wiki_docs
    from mlx_lm.utils import load_tokenizer
    tok=load_tokenizer(paths()[0])
    excluded=set()
    for oldsplit, label in [("validation","dev"),("test","test")]:
        docs=wiki_docs(oldsplit)
        old=read(ROOT/"studies"/"confirmation-01"/(label+".json"))
        excluded.update(r["sha256"] for r in old)
        for file in (ROOT/"results").glob("*.json"):
            d=read(file)
            if d.get("status")=="success" and (d["data"].get("split") or "validation")==oldsplit:
                for r in d["quality"]["passages"]:
                    excluded.add(hashlib.sha256(docs[r["row"]][2].encode()).hexdigest())
    if split=="test":
        excluded.update(r["hash"] for r in read(OUT/"dev.json"))
    by_article={}
    for i,title,text in wiki_docs(split):
        sig=hashlib.sha256(text.encode()).hexdigest()
        if not title or sig in excluded: continue
        ids=tok.encode(text,add_special_tokens=False)
        if len(ids)<64: continue
        excluded.add(sig)
        by_article.setdefault(title,[]).append(dict(row=i,article=title,hash=sig,ids=ids[:128]))
    rng=random.Random(SEED+int(split=="test"))
    articles=list(by_article);rng.shuffle(articles)
    for arr in by_article.values(): rng.shuffle(arr)
    rows=[]
    while len(rows)<count:
        nonempty=[key for key in articles if by_article[key]]
        if not nonempty:raise ValueError("Too few unused passages")
        for key in nonempty:
            rows.append(by_article[key].pop())
            if len(rows)==count: break
    return rows


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seed=SEED,repetitions=N,budget=K,common_starts=2,space=CODES,
        fixed="six consecutive groups of four blocks, 0..23. Last four blocks and tied embedding at 8. Group size 64 affine.",
        score="minimum token-weighted mean NLL on fixed 48 new development passages, at identical measured packed tensor bytes and warm decode speed >=90% of same-session BF16; prior 5% BF16 PPL gate reported as a quality diagnostic",
        methods=["random","heuristic","batch","sequential"],common_prior="prior round's six 8-to-4-bit one-group development log-PPL deltas, not oracle results. Eight single-group runs and one q8 reference previously funded; first six group measurements used.",
        heuristic="sort additive predicted loss given precision: multiples of the prior delta 1 at 4, 0.2 at 6, 0 at 8; break ties by layout string",
        proposer="local qwen3.5:9b, structured proposals, separate empty Pi sessions and stateless inference. Both Pi arms receive identical task, prior and two initial observations. Batch locks remaining eight choices before any more feedback.",
        outcomes="best feasible NLL regret after 10 (primary); rank, top5, top10, exact, near-optimal (relative PPL within 0.25%), best-so-far 1..10. Equal initial random pair per repetition included in budget. No repeating a layout in an arm.",
        decision="Paired bootstrap over 20 starting conditions. Evidence for a meaningful sequential advantage requires lower mean NLL regret against each control with upper Bonferroni-adjusted 1-sided 95% bounds below minus log(1.0025), and mean held-out selected PPL improved by >=0.25% vs each control. Otherwise report inconclusive or weaker. Conditional on this single landscape.",
        final="After all traces are frozen, 128 unused test passages for every distinct returned winner, oracle winner, BF16 and q8; additional 128 unused ARC-Challenge questions for the most frequently returned winner per arm (ties lexicographic), oracle winner, BF16 and q8. Never select using test results.",
        model=MODEL,revision=MODEL_REV,dataset_revision=DATA_REV)
    p=OUT/"protocol.json"
    if p.exists() and read(p)!=protocol: raise ValueError("Protocol changed")
    save(p,protocol)
    prior=read(ROOT/"studies/sensitivity-01/screen.json")["singles"]
    starts=[random.Random(SEED+31*r).sample(CODES,2) for r in range(N)]
    save(OUT/"public.json",dict(codes=CODES,prior=[v["log_ppl_delta"] for v in prior[:6]],starts=starts,seed=SEED,repetitions=N))
    if not (OUT/"dev.json").exists():save(OUT/"dev.json",corpus("validation",48))


class Bank:
    def __init__(self):
        from mlx_lm import load
        if any(not (OUT/"components"/str(b)/"model.safetensors").is_file() for b in (4,6,8)):
            prepare()
        self.bank={b:load(str(OUT/"components"/str(b)),lazy=False)[0] for b in [4,6,8]}
        self.layers={b:list(m.model.layers) for b,m in self.bank.items()}
        self.model,self.tok=load(str(OUT/"components"/"8"),lazy=False)
        self.checks=read(OUT/"components.json")
        self.bf=None

    def get(self,code):
        from mlx_lm import load
        from mlx.utils import tree_flatten
        if code=="bf16":
            if self.bf is None:self.bf=load(str(paths()[0]),lazy=False)[0]
            return self.bf,sum(v.nbytes for _,v in tree_flatten(self.bf.parameters()))
        mapping=expected(code)
        self.model.model.layers=[self.layers[int(code[i//4]) if i<24 else 8][i] for i in range(28)]
        verify_model(self.model,mapping)
        stored=self.checks
        total=0
        for k,v in tree_flatten(self.model.parameters()):
            module=k.rsplit(".",1)[0]
            parts=k.split(".")
            block=int(parts[2]) if parts[:2]==["model","layers"] else 28
            depth=int(code[block//4]) if block<24 else 8
            n=stored[str(depth)]["tensor_bytes"][k]
            assert v.nbytes==n
            total+=n
        return self.model,total


def score(model,rows):
    import mlx.core as mx
    import mlx.nn as nn
    # Right padding is causally invisible to all real positions.
    sums=[]
    for start in range(0,len(rows),4):
        seq=[r["ids"] for r in rows[start:start+4]]
        length=max(map(len,seq))
        ids=mx.array([s+[0]*(length-len(s)) for s in seq])
        logits=model(ids[:,:-1]).astype(mx.float32)
        losses=nn.losses.cross_entropy(logits,ids[:,1:],reduction="none")
        mask=mx.arange(length-1)[None,:] < mx.array([len(s)-1 for s in seq])[:,None]
        sums.extend(mx.sum(losses*mask,axis=1).tolist())
    n=sum(len(r["ids"])-1 for r in rows)
    return dict(nll=sum(sums)/n,ppl=math.exp(sum(sums)/n),passage_nll=sums,predictions=n)


def oracle():
    import mlx.core as mx
    from benchmark import generation,PROMPT
    setup()
    if (OUT/"sealed.json").exists():
        sealed=read(OUT/"sealed.json")
        assert set(sealed["hashes"])==set(CODES)
        for code,digest in sealed["hashes"].items():
            if hashlib.sha256((OUT/"oracle"/(code+".json")).read_bytes()).hexdigest()!=digest:
                raise ValueError("Sealed oracle has changed")
        return
    if not (OUT/"components.json").exists():prepare()
    bank=Bank()
    rows=read(OUT/"dev.json")
    codes=CODES.copy();random.Random(SEED).shuffle(codes)
    for i,code in enumerate(["bf16","888888"]+codes):
        f=OUT/"oracle"/(code+".json")
        if f.exists():continue
        t=time.monotonic()
        model,total=bank.get(code)
        prompt=mx.array(bank.tok.encode(PROMPT,add_special_tokens=False))
        g=generation(model,prompt)
        trials=[generation(model,prompt) for _ in range(2)]
        assert all(x["token_ids"]==g["token_ids"] for x in trials)
        q=score(model,rows)
        d=dict(code=code,weight_bytes=total,**q,speed=statistics.median(v["decode_tokens_s"] for v in trials),
            ttft_ms=statistics.median(v["ttft_ms"] for v in trials),seconds=time.monotonic()-t)
        save(f,d)
        if i<3 or i%10==1:print("oracle measured",i+1,flush=True)
    sizes={read(OUT/"oracle"/(c+".json"))["weight_bytes"] for c in CODES}
    if len(sizes)!=1:raise ValueError("Different weight budgets")
    save(OUT/"sealed.json",dict(count=len(CODES),weight_bytes=sizes.pop(),
         hashes={c:hashlib.sha256((OUT/"oracle"/(c+".json")).read_bytes()).hexdigest() for c in CODES}))


if __name__=="__main__":
    oracle()
