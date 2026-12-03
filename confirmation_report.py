"""Paired estimates, portable checkpoint and regeneration instructions for the study."""
import hashlib
import importlib.metadata
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from confirmation import ARC, ARC_REV, OUT, ROOT, SEED, bits, read, runfile, save
from quant_trial import verify_model


def interval(values, point):
    return dict(estimate=float(point),low95=float(np.quantile(values,.025)),
                high95=float(np.quantile(values,.975)),upper_one_sided95=float(np.quantile(values,.95)))


def build_checkpoint(name, reference):
    import mlx.core as mx
    from mlx_lm import load
    from benchmark import generation,PROMPT
    work=OUT/"checkpoint"
    if not work.exists():
        with tempfile.TemporaryDirectory(dir=OUT,prefix=".checkpoint-") as t:
            stage=Path(t)/"weights"
            subprocess.run([sys.executable,str(ROOT/"confirmation.py"),"build",name,str(stage)],check=True)
            stage.rename(work)
    model,tok=load(str(work),lazy=False)
    verify_model(model,bits(name))
    ids=tok.encode(PROMPT,add_special_tokens=False)
    got=generation(model,mx.array(ids))["token_ids"]
    assert got==reference["profiles"]["16"]["output_ids"]
    files={}
    for p in sorted(work.iterdir()):
        if p.is_file():
            with p.open("rb") as handle:
                files[p.name]=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(handle,"sha256").hexdigest())
    return dict(directory=str(work),files=files,bytes=sum(v["bytes"] for v in files.values()),
                reproducible_greedy_tokens=len(got))


def run():
    f=read(OUT/"frozen.json")
    rows=read(OUT/"test.json")
    dev=read(OUT/"dev.json")
    assert len(set(r["sha256"] for r in rows))==len(rows)==256
    assert not {r["sha256"] for r in rows}.intersection(r["sha256"] for r in dev)
    questions=read(OUT/"arc.json")
    assert len({r["id"] for r in questions})==len(questions)==256
    article_names=sorted({r["article"] for r in rows})
    group=np.array([article_names.index(r["article"]) for r in rows])
    counts=np.array([len(r["tokens"])-1 for r in rows])
    totals=np.bincount(group,weights=counts)
    rng=np.random.default_rng(SEED)
    indices=rng.integers(len(totals),size=(4000,len(totals)))
    qindices=rng.integers(len(questions),size=(4000,len(questions)))
    names=list(dict.fromkeys(f["roles"].values()))
    first={n:read(runfile(n,"final",1)) for n in names}
    baseline=first["bf16"]
    truth=np.array([v["gold"] for v in baseline["arc"]])
    correct_base=np.array([v["guess"] for v in baseline["arc"]])==truth
    table={}
    for name in names:
        a=first[name]; b=read(runfile(name,"final",2))
        assert a["nll"]==b["nll"] and len(a["nll"])==len(rows)
        assert a["verified_modules"]==(0 if name=="bf16" else 197)
        assert [x["id"] for x in a["arc"]]==[x["id"] for x in questions]
        assert np.array_equal(truth,[v["gold"] for v in a["arc"]])
        diff=np.array(a["nll"])-np.array(baseline["nll"])
        clustered=np.bincount(group,weights=diff)
        replicates=100*np.expm1(clustered[indices].sum(axis=1)/totals[indices].sum(axis=1))
        ci=interval(replicates,100*(a["ppl"]/baseline["ppl"]-1))
        cor=np.array([v["guess"] for v in a["arc"]])==truth
        delta=cor.astype(int)-correct_base.astype(int)
        arc_ci=interval(100*delta[qindices].mean(axis=1),100*delta.mean())
        timing={}
        for prof in ["16","2048"]:
            pa,pb=a["profiles"][prof],b["profiles"][prof]
            assert pa["output_ids"]==pb["output_ids"]
            timing[prof]=dict(peak=max(pa["peak"],pb["peak"]),
                speed=statistics.median([pa["speed"],pb["speed"]]),ttft=statistics.median([pa["ttft"],pb["ttft"]]),
                speeds=[pa["speed"],pb["speed"]],peaks=[pa["peak"],pb["peak"]])
        table[name]=dict(ppl=a["ppl"],ppl_change_pct=ci,accuracy_pct=100*float(cor.mean()),
            correct=int(cor.sum()),arc_vs_bf16_pp=arc_ci,profiles=timing)
    for v in table.values():
        v["point_pass"]=v["ppl_change_pct"]["estimate"]<=5 and all(
            data["speed"]>=.9*table["bf16"]["profiles"][profile]["speed"] for profile,data in v["profiles"].items())
    candidate=f["roles"]["Adaptive"]
    r=table[candidate]
    gates=dict(point=r["point_pass"],upper_ppl=r["ppl_change_pct"]["upper_one_sided95"]<=5,
        arc=r["arc_vs_bf16_pp"]["estimate"]>=-3,
        memory=all(r["profiles"][p]["peak"]<table["q8"]["profiles"][p]["peak"] for p in ["16","2048"]))
    winner=candidate if all(gates.values()) else "q8"
    out=dict(roles=f["roles"],articles=len(totals),dev_articles=len({x["article"] for x in dev}),scored_tokens=int(counts.sum()),
        results=table,adaptive_gates=gates,recommended=winner,
        environment=dict(macos=platform.mac_ver()[0],arch=platform.machine(),python=platform.python_version(),
            packages={p:importlib.metadata.version(p) for p in ["mlx","mlx-lm","huggingface-hub","numpy","pyarrow"]}))
    save(OUT/"summary.json",out)
    checkpoint=build_checkpoint(winner,first[winner])
    save(OUT/"checkpoint-manifest.json",dict(layout=winner,**checkpoint))
    render_report(out,f)


def render_report(out,f):
    winner=out["recommended"]
    table=out["results"]
    lines=["# Mixed-precision confirmation", "",
        f"The frozen decision rules selected **{winner}** for deployment. The exported MLX checkpoint reproduced all module bit widths and the 64 generated token IDs after reload.",
        "", "## Held-out evaluation", "",
        f"We evaluated 256 passages from {out['articles']} previously unused WikiText-2 articles and scored {out['scored_tokens']:,} next tokens. Parentheses give article-paired bootstrap 95% intervals for the relative change in perplexity from BF16. Memory is peak active MLX allocation during generation.",
        "", "| Role | Layout | PPL change % (95% interval) | One-sided 95% upper % | ARC correct / 256 | 16-token GiB / tokens/s | 2048-token GiB / tokens/s | Point gates |",
        "|---|---|---:|---:|---:|---:|---:|---|"]
    for role,name in f["roles"].items():
        v=table[name]; ci=v["ppl_change_pct"]; short=v["profiles"]["16"]; long=v["profiles"]["2048"]
        lines.append(f"| {role} | {name} | {ci['estimate']:+.2f} ({ci['low95']:+.2f}, {ci['high95']:+.2f}) | {ci['upper_one_sided95']:+.2f} | {v['correct']} | {short['peak']/2**30:.3f} / {short['speed']:.1f} | {long['peak']/2**30:.3f} / {long['speed']:.1f} | {'Pass' if v['point_pass'] else 'Fail'} |")
    lines += ["","## Development search", "",
        "Layout bLR uses 4-bit blocks 8–19 plus L adjacent block pairs to the left and R pairs to the right. All remaining blocks and the tied embedding use 8 bits with group size 64. The previous winner was b22.",
        "", "| Method | Trial | Layout | Development PPL | Peak generation GiB |", "|---|---:|---|---:|---:|"]
    for arm,details in f["arms"].items():
        for i,v in enumerate(details["trials"],1):
            lines.append(f"| {arm} | {i} | {v['name']} | {v['ppl']:.3f} | {v['peak']/2**30:.3f} |")
    lines += ["","Both methods received four common references and five additional trials. Duplicate layouts reused the same measurement. Development results fixed the winners. The adaptive rule updated a linear estimate from measured boundaries and log perplexity. This confirmation used an algorithmic proposer.",
        "", "## Reproduction and interpretation", "",
        "Run these commands from the project root.",
        "", "```sh", ".venv/bin/python confirmation.py study", ".venv/bin/python confirmation_report.py", "```",
        "", "See protocol.json for frozen rules, frozen.json for both histories, runs/ for measurements, summary.json for device and interval data, and checkpoint-manifest.json for exported file sizes and hashes.",
        "", "The 2048-token speed probe concatenated actual development passages. Perplexity scoring used up to 128 tokens per passage. The zero-shot science evaluation scored answer letters on 256 fixed four-option ARC-Challenge test questions. The sample and scoring method limit the interpretation of small accuracy differences.",
        "", f"[Pinned ARC data](https://huggingface.co/datasets/{ARC}/tree/{ARC_REV})"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    run()
