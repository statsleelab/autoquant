"""Bounded boundary refinement with a frozen, paired confirmation study."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from assets import DATASET, DATA_REV, DEV_FILE, MODEL, MODEL_REV, paths
from quant_trial import PROJECTIONS, verify_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "studies" / "confirmation-01"
ARC = "allenai/ai2_arc"
ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
ARC_FILE = "ARC-Challenge/test-00000-of-00001.parquet"
SEED = 1543
FIXED = [(2,1),(3,2),(2,3),(3,3),(4,3)]
PROTOCOL = dict(seed=SEED, development_passages=128, test_passages=256, arc_questions=256,
    shared=["bf16","q8","b11","b22"], fixed=[f"b{l}{r}" for l,r in FIXED], trials_per_arm=5,
    space="Leave tied embedding at 8 bits. Lower central blocks 8..19 plus L pairs to the left and R pairs to the right; each side is 0..4.",
    adaptive="Greedy measured neighbor search. Rank untested neighbors of eligible measured layouts by predicted feasibility, then size and predicted loss. Update least-squares marginal log-PPL slopes after each trial.",
    selection="Minimize measured generation peak among passing configurations, then perplexity. Ties share measurements. Each arm receives only its own history and the common seeds.",
    gates="PPL <= 1.05x BF16; median decode speed >= 0.90x BF16. Final gates applied to both prompt lengths.",
    final="Independently resample test articles, excluding previously scored articles and passage text. Seeded round-robin across articles. Two fresh processes in reversed layout order for 16- and 2048-token prompts. ARC scored once.",
    inference="Passage PPL uses up to 128 tokens. Quality confidence uses paired article-cluster bootstrap, 4000 draws. Uniform 8-bit remains default unless preregistered adaptive candidate passes both point gates, upper one-sided 95% PPL loss <=5%, has lower peak than q8 on both profiles, and ARC accuracy drop <=3 percentage points vs BF16.",
    arc=dict(repo=ARC,revision=ARC_REV,file=ARC_FILE,method="256 seeded four-option questions. Zero-shot next-token scores of space-prefixed letters A-D. Ties break in original choice order."),
    model=MODEL,model_revision=MODEL_REV,dataset=DATASET,data_revision=DATA_REV)


def read(p):
    return json.loads(p.read_text())


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def bits(name):
    from quant_trial import specification
    if name in ("bf16","q4","q8"):
        return specification(name)
    if not re.fullmatch(r"b[0-4][0-4]",name):
        raise ValueError(name)
    left,right=map(int,name[1:])
    low=range(8-2*left,20+2*right)
    return {"model.embed_tokens":8, **{f"model.layers.{i}.{proj}":4 if i in low else 8
            for i in range(28) for proj in PROJECTIONS}}


def build(name,dest):
    from mlx_lm.convert import convert
    spec=bits(name)
    convert(str(paths()[0]),str(dest),quantize=True,q_bits=8,q_group_size=64,dtype="bfloat16",
            quant_predicate=lambda path,module:dict(bits=spec[path],group_size=64,mode="affine"))


def dataset_file(split):
    from huggingface_hub import hf_hub_download
    filename=DEV_FILE.replace("validation-",split+"-")
    return hf_hub_download(DATASET,filename,revision=DATA_REV,repo_type="dataset",local_files_only=True)


def wiki_docs(split):
    import pyarrow.parquet as pq
    articles=[]
    article=None
    for i,raw in enumerate(pq.read_table(dataset_file(split),columns=["text"])["text"].to_pylist()):
        text=raw.strip()
        if re.fullmatch(r"= [^=].*? [=]",text) and not text.endswith("= ="):
            article=text
        articles.append((i,article,text))
    return articles


def manifest(split,count):
    from mlx_lm.utils import load_tokenizer
    if split=="test" and not (OUT/"frozen.json").exists():
        raise RuntimeError("Freeze before final sampling")
    tokenizer=load_tokenizer(paths()[0])
    docs=wiki_docs(split)
    old_rows=set()
    old_text=set()
    for p in (ROOT/"results").glob("*.json"):
        d=read(p)
        old_split=d.get("data",{}).get("split") or "validation"
        if d.get("status")=="success" and old_split==split:
            old_rows.update(r["row"] for r in d["quality"]["passages"])
    old_articles={docs[i][1] for i in old_rows}
    for other in (["validation"] if split=="test" else []):
        other_docs=wiki_docs(other)
        dev=read(OUT/"dev.json")
        old_text.update(other_docs[r["row"]][2] for r in dev)
    used={docs[i][2] for i in old_rows}|old_text
    groups=defaultdict(list)
    for i,article,text in docs:
        if not article or article in old_articles or not text or text in used:
            continue
        ids=tokenizer.encode(text,add_special_tokens=False)
        if len(ids)>=64:
            used.add(text)
            groups[article].append(dict(row=i,article=article,tokens=ids[:128],
                                       sha256=hashlib.sha256(text.encode()).hexdigest()))
    rng=random.Random(SEED + (split=="test"))
    names=sorted(groups)
    rng.shuffle(names)
    for group in groups.values():
        rng.shuffle(group)
    rows=[]
    while len(rows)<count:
        available=[name for name in names if groups[name]]
        if not available:
            raise ValueError("Insufficient independent articles/passages")
        for name in available:
            rows.append(groups[name].pop())
            if len(rows)==count:
                break
    return rows


def arc_manifest():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    file=hf_hub_download(ARC,ARC_FILE,revision=ARC_REV,repo_type="dataset")
    eligible=[r for r in pq.read_table(file).to_pylist() if len(r["choices"]["text"])==4 and r["answerKey"] in r["choices"]["label"]]
    return random.Random(SEED).sample(eligible,256)


def evaluate(name,phase,rep):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    from benchmark import generation, PROMPT
    from time import perf_counter
    from mlx.utils import tree_flatten
    start=perf_counter()
    mx.set_default_device(mx.gpu)
    mx.random.seed(17)
    rows=read(OUT/("dev.json" if phase=="dev" else "test.json"))
    spec=bits(name)
    with tempfile.TemporaryDirectory(prefix="autoquant-confirm-") as tmp:
        modelpath=paths()[0]
        if spec:
            modelpath=Path(tmp)/"model"
            subprocess.run([sys.executable,__file__,"build",name,str(modelpath)],check=True,stdout=subprocess.DEVNULL)
        model,tok=load(str(modelpath),lazy=False)
        if spec:
            verify_model(model,spec)
        elif {v.dtype for _,v in tree_flatten(model.parameters())}!={mx.bfloat16}:
            raise ValueError("Wrong BF16 checkpoint")
        profiles={}
        short=tok.encode(PROMPT,add_special_tokens=False)
        prompts=[short]
        if phase=="final":
            natural=read(OUT/"dev.json")
            prompts.append([t for r in natural for t in r["tokens"]][:2048])
        if phase=="final" and rep==2:
            prompts.reverse()
        for tokens in prompts:
            prompt=mx.array(tokens)
            mx.eval(prompt)
            mx.clear_cache()
            mx.reset_peak_memory()
            warm=generation(model,prompt)
            trials=[generation(model,prompt) for _ in range(3)]
            assert all(t["token_ids"]==warm["token_ids"] for t in trials)
            profiles[str(len(tokens))]=dict(peak=mx.get_peak_memory(),speed=statistics.median(t["decode_tokens_s"] for t in trials),
                ttft=statistics.median(t["ttft_ms"] for t in trials),trials=[{k:v for k,v in t.items() if k!="token_ids"} for t in trials],
                output_ids=warm["token_ids"])
        losses=[]
        for row in rows:
            ids=mx.array(row["tokens"])[None,:]
            logits=model(ids[:,:-1]).astype(mx.float32)
            loss=nn.losses.cross_entropy(logits,ids[:,1:],reduction="sum").item()
            losses.append(loss)
        ppl=math.exp(sum(losses)/sum(len(r["tokens"])-1 for r in rows))
        answers=[]
        if phase=="final" and rep==1:
            letters="ABCD"
            ids=[tok.encode(" "+c,add_special_tokens=False) for c in letters]
            if any(len(v)!=1 for v in ids):
                raise RuntimeError("Choice letters must be single tokens")
            label_ids=mx.array([v[0] for v in ids])
            for r in read(OUT/"arc.json"):
                choices=r["choices"]
                prompt="Question: "+r["question"]+"\n"+"\n".join(f"{c}. {s}" for c,s in zip(letters,choices["text"]))+"\nAnswer:"
                text_ids=tok.encode(prompt,add_special_tokens=False)
                if any(tok.encode(prompt+" "+c,add_special_tokens=False)!=text_ids+v for c,v in zip(letters,ids)):
                    raise ValueError("Answer token boundary changed")
                scores=model(mx.array(text_ids)[None,:])[0,-1,label_ids].astype(mx.float32).tolist()
                idx=max(range(4),key=scores.__getitem__)
                answers.append(dict(id=r["id"],guess=idx,gold=choices["label"].index(r["answerKey"]),scores=scores))
    save(runfile(name,phase,rep), dict(name=name,phase=phase,rep=rep,ppl=ppl,nll=losses,profiles=profiles,arc=answers,
         verified_modules=len(spec),elapsed_s=perf_counter()-start,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(phase,rep,name,round(ppl,4),flush=True)


def runfile(name,phase,rep):
    return OUT/"runs"/f"{phase}-{rep}-{name}.json"


def measure(name,phase="dev",rep=1):
    target=runfile(name,phase,rep)
    if not target.exists():
        subprocess.run([sys.executable,__file__,"measure",name,phase,str(rep)],check=True)
    d=read(target)
    return dict(name=name,ppl=d["ppl"],**{k:d["profiles"]["16"][k] for k in ["peak","speed","ttft"]})


def best(rows,base):
    ok=[r for r in rows if r["ppl"]<=1.05*base["ppl"] and r["speed"]>=.9*base["speed"]]
    return min(ok,key=lambda r:(r["peak"],r["ppl"]))


def adaptive(history,base):
    import numpy as np
    neighbors=set()
    seen={r["name"] for r in history}
    points=[r for r in history if re.fullmatch(r"b[0-4][0-4]", r["name"])]
    for point in points:
        if point["ppl"]>1.05*base["ppl"] or point["speed"]<.9*base["speed"]:
            continue
        l,r=map(int,point["name"][1:])
        for dl,dr in [(1,0),(0,1),(-1,0),(0,-1),(1,-1),(-1,1)]:
            a,b=l+dl,r+dr
            if 0<=a<=4 and 0<=b<=4:
                neighbors.add(f"b{a}{b}")
    if not neighbors-seen:
        neighbors={f"b{a}{b}" for a in range(5) for b in range(5)}
    X=np.array([[1,*map(int,p["name"][1:])] for p in points],dtype=float)
    y=np.log([p["ppl"] for p in points])
    slope=np.linalg.lstsq(X,y,rcond=None)[0]
    candidates=[]
    for name in sorted(neighbors-seen):
        a,b=map(int,name[1:])
        predicted=math.exp(float(np.dot([1,a,b],slope)))
        candidates.append((name,a+b,predicted))
    predicted_ok=[v for v in candidates if v[2]<=1.05*base["ppl"]]
    chosen=min(predicted_ok,key=lambda v:(-v[1],v[2],v[0])) if predicted_ok else min(candidates,key=lambda v:(v[2],-v[1],v[0]))
    return dict(name=chosen[0],predicted_ppl=chosen[2],seen=sorted(seen),slopes=slope.tolist())


def study():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/"protocol.json").exists() and read(OUT/"protocol.json")!=PROTOCOL:
        raise RuntimeError("Protocol differs from existing study")
    save(OUT/"protocol.json",PROTOCOL)
    if not (OUT/"dev.json").exists():
        save(OUT/"dev.json",manifest("validation",128))
    common=[measure(n) for n in PROTOCOL["shared"]]
    base=common[0]
    arms={}
    trace=[]
    for arm in ["fixed","adaptive"]:
        hist=list(common)
        for i in range(PROTOCOL["trials_per_arm"]):
            if arm=="fixed":
                name=PROTOCOL["fixed"][i]
            else:
                proposal=adaptive(hist,base)
                trace.append(proposal)
                save(OUT/"adaptive.json",trace)
                name=proposal["name"]
            hist.append(measure(name))
        arms[arm]=dict(trials=hist[len(common):],chosen=best(hist,base))
    frozen=dict(common=common,arms=arms,roles={"BF16":"bf16","Uniform 8":"q8","Uniform 4":"q4",
        "Prior winner":"b22","Fixed":arms["fixed"]["chosen"]["name"],"Adaptive":arms["adaptive"]["chosen"]["name"]})
    if (OUT/"frozen.json").exists() and read(OUT/"frozen.json")!=frozen:
        raise RuntimeError("Frozen finalists changed")
    save(OUT/"frozen.json",frozen)
    print("FROZEN",frozen["roles"],flush=True)
    if not (OUT/"test.json").exists():
        save(OUT/"test.json",manifest("test",256))
    if not (OUT/"arc.json").exists():
        save(OUT/"arc.json",arc_manifest())
    names=list(dict.fromkeys(frozen["roles"].values()))
    for rep,order in [(1,names),(2,names[::-1])]:
        for name in order:
            measure(name,"final",rep)


if __name__=="__main__":
    action,*args=sys.argv[1:]
    if action=="study": study()
    elif action=="build": build(args[0],Path(args[1]))
    elif action=="measure": evaluate(args[0],args[1],int(args[2]))
    else: raise ValueError(action)
