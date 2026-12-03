"""Compare blind searches, freeze their outputs, and score them on untouched text."""
import csv
import hashlib
import math
import random
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
import numpy as np

from closed_world import Bank,CODES,K,N,OUT,ROOT,SEED,corpus,read,save,score

ARMS=["random","heuristic","batch","sequential"]
NAMES={"random":"Random","heuristic":"Sensitivity rule","batch":"Batch Pi","sequential":"Sequential Pi"}


def controls():
    info=read(OUT/"public.json")
    costs={4:1.,6:.2,8:0.}
    heuristic=sorted(CODES,key=lambda c:(sum(d*costs[int(b)] for d,b in zip(info["prior"],c)),c))
    plans={}
    for rep,starts in enumerate(info["starts"]):
        remaining=[c for c in CODES if c not in starts]
        rand=random.Random(SEED+991*(rep+1)).sample(remaining,K-len(starts))
        plans[str(rep)]={"random":starts+rand,"heuristic":starts+[c for c in heuristic if c not in starts][:K-len(starts)]}
    save(OUT/"control-plans.json",plans)


def freeze():
    public=read(OUT/"public.json");seal=read(OUT/"sealed.json");plans=read(OUT/"control-plans.json")
    oracle={}
    for c in CODES:
        p=OUT/"oracle"/(c+".json")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==seal["hashes"][c]
        oracle[c]=read(p)
    assert len({r["weight_bytes"] for r in oracle.values()})==1
    floor=.9*read(OUT/"oracle/bf16.json")["speed"]
    ranked=sorted((c for c in CODES if oracle[c]["speed"]>=floor),key=lambda c:(oracle[c]["nll"],c))
    if not ranked: raise RuntimeError("No feasible configuration")
    optimal=ranked[0]
    ranks={c:1+sum(oracle[x]["nll"]<oracle[c]["nll"] for x in ranked) for c in ranked}
    traces={a:[] for a in ARMS}
    for rep in range(N):
        starts=public["starts"][rep]
        for arm in ARMS:
            if arm in ["random","heuristic"]:
                codes=plans[str(rep)][arm]
            else:
                trial=read(OUT/"search"/f"{arm}-{rep:02}.json")
                obs=trial["history"]
                codes=[x["code"] for x in obs]
                assert all(x["nll"]==oracle[x["code"]]["nll"] and x["feasible"]==(x["code"] in ranks) for x in obs)
                plan_dir=OUT/"search"/f"{arm}-{rep:02}-plans"
                offsets=[2] if arm=="batch" else list(range(2,10))
                assert len(list(plan_dir.glob("proposal-*.json")))==len(offsets)
                for offset in offsets:
                    plan=read(plan_dir/f"proposal-{offset}.json")
                    assert plan["observations_at_lock"]==offset
                    end=K if arm=="batch" else offset+1
                    assert plan["selected"]==codes[offset:end]
                    for req in plan["requests"]:
                        assert [x["code"] for x in req["publicInfo"]["observed"]]==codes[:offset]
            assert len(codes)==len(set(codes))==K and codes[:2]==starts
            curve=[];best=None
            for c in codes:
                if c in ranks and (best is None or oracle[c]["nll"]<oracle[best]["nll"]):best=c
                curve.append(None if best is None else oracle[best]["nll"])
            if best is None:raise RuntimeError("Empty feasible portfolio")
            traces[arm].append(dict(rep=rep,codes=codes,selected=best,rank=ranks[best],curve=curve,
                regret=oracle[best]["nll"]-oracle[optimal]["nll"],first_best=codes.index(best)+1))
    representatives={}
    for arm,tr in traces.items():
        freq=Counter(t["selected"] for t in tr)
        representatives[arm]=min(freq,key=lambda c:(-freq[c],c))
    result=dict(optimal=optimal,n_feasible=len(ranked),ranks=ranks,
                oracle_nll=oracle[optimal]["nll"],traces=traces,representatives=representatives)
    p=OUT/"frozen.json"
    if p.exists() and read(p)!=result:raise RuntimeError("Frozen search selection differs")
    save(p,result)
    print("frozen",len(set(t["selected"] for tr in traces.values() for t in tr)), "distinct winners",flush=True)


def fresh_arc():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from confirmation import ARC,ARC_FILE,ARC_REV
    old={r["id"] for r in read(ROOT/"studies/confirmation-01/arc.json")}
    p=hf_hub_download(ARC,ARC_FILE,revision=ARC_REV,repo_type="dataset",local_files_only=True)
    eligible=[r for r in pq.read_table(p).to_pylist() if r["id"] not in old and len(r["choices"]["text"])==4 and r["answerKey"] in r["choices"]["label"]]
    return random.Random(SEED).sample(eligible,128)


def task_accuracy(model,tok,questions):
    import mlx.core as mx
    letters="ABCD"
    labels=[tok.encode(" "+c,add_special_tokens=False) for c in letters]
    assert all(len(x)==1 for x in labels)
    label_ids=mx.array([x[0] for x in labels])
    answers=[]
    for r in questions:
        choices=r["choices"]
        prompt="Question: "+r["question"]+"\n"+"\n".join(f"{c}. {s}" for c,s in zip(letters,choices["text"]))+"\nAnswer:"
        inp=tok.encode(prompt,add_special_tokens=False)
        assert all(tok.encode(prompt+" "+c,add_special_tokens=False)==inp+v for c,v in zip(letters,labels))
        scores=model(mx.array(inp)[None,:])[0,-1,label_ids].astype(mx.float32).tolist()
        answers.append(dict(id=r["id"],guess=max(range(4),key=scores.__getitem__),gold=choices["label"].index(r["answerKey"])))
    return answers


def validate():
    from mlx_lm import load
    from closed_world import expected
    from quant_trial import verify_model
    from mlx.utils import tree_flatten
    f=read(OUT/"frozen.json")
    if not (OUT/"test.json").exists():save(OUT/"test.json",corpus("test",128))
    if not (OUT/"arc.json").exists():save(OUT/"arc.json",fresh_arc())
    rows=read(OUT/"test.json");arc=read(OUT/"arc.json")
    assert not {r["hash"] for r in rows}.intersection(r["hash"] for r in read(OUT/"dev.json"))
    pool={t["selected"] for trials in f["traces"].values() for t in trials}
    task=set(f["representatives"].values())|{f["optimal"],"bf16","888888"}
    pending=[c for c in ["bf16"]+sorted((pool|task)-{"bf16"}) if not (OUT/"heldout"/(c+".json")).exists()]
    if not pending:
        return
    bank=Bank()
    for c in pending:
        target=OUT/"heldout"/(c+".json")
        model,total=bank.get(c)
        res=score(model,rows)
        preds=task_accuracy(model,bank.tok,arc) if c in task else []
        save(target,dict(code=c,weight_bytes=total,**res,arc=preds))
        if c=="bf16":bank.bf=None
        del model
        print("heldout",c,flush=True)


def summarize():
    f=read(OUT/"frozen.json");optimal=f["optimal"];traces=f["traces"]
    oracle={c:read(OUT/"oracle"/(c+".json")) for c in CODES}
    others={p.stem:read(p) for p in (OUT/"heldout").glob("*.json")}
    summary={};curves=[]
    for arm,ts in traces.items():
        ranks=np.array([t["rank"] for t in ts]);regs=np.array([t["regret"] for t in ts]);c=f["representatives"][arm]
        tests=[others[t["selected"]]["ppl"] for t in ts]
        summary[arm]=dict(mean_rank=ranks.mean(),mean_regret=regs.mean(),median_regret=float(np.median(regs)),
             exact=int((ranks==1).sum()),top5=int((ranks<=5).sum()),top10=int((ranks<=10).sum()),
             near=int((regs<=math.log(1.0025)).sum()),mean_test_ppl=statistics.mean(tests),
             representative=c,representative_count=sum(t["selected"]==c for t in ts),
             representative_arc=sum(r["gold"]==r["guess"] for r in others[c]["arc"]),
             mean_first_best=statistics.mean(t["first_best"] for t in ts))
        for i in range(K):
            nll=[t["curve"][i] for t in ts if t["curve"][i] is not None]
            curves.append(dict(method=arm,query=i+1,mean_best_ppl=statistics.mean(map(math.exp,nll)) if nll else None,
              mean_regret=statistics.mean(nll)-f["oracle_nll"] if nll else None,feasible_starts=len(nll)))
    seq=traces["sequential"]
    rng=np.random.default_rng(SEED)
    draws=rng.integers(N,size=(20000,N))
    comparisons={}
    for control in ["random","heuristic","batch"]:
        diffs=np.array([x["regret"]-y["regret"] for x,y in zip(seq,traces[control])])
        bound=float(np.quantile(diffs[draws].mean(axis=1),1-.05/3))
        gain=1-summary["sequential"]["mean_test_ppl"]/summary[control]["mean_test_ppl"]
        comparisons[control]=dict(delta_regret=diffs.mean(),upper_bound=bound,heldout_ppl_gain=gain,
            meaningful=bool(bound < -math.log(1.0025) and gain>=.0025),
            wins=int((diffs<0).sum()),ties=int((diffs==0).sum()),losses=int((diffs>0).sum()))
    pass_all=all(v["meaningful"] for v in comparisons.values())
    detail=dict(methods=summary,paired_comparisons=comparisons,pass_all=pass_all,n_feasible=f["n_feasible"],
            optimal=optimal,optimal_dev_ppl=oracle[optimal]["ppl"],weight_bytes=oracle[optimal]["weight_bytes"],
            dev_bf16=read(OUT/"oracle/bf16.json")["ppl"],test_bf16=others["bf16"]["ppl"],
            optimal_test_ppl=others[optimal]["ppl"],curves=curves)
    feasible=sorted(f["ranks"],key=lambda c:oracle[c]["nll"])
    near_count=sum(oracle[c]["nll"]-f["oracle_nll"]<=math.log(1.0025) for c in feasible)
    detail["landscape"]=dict(near_count=near_count,feasible_min_ppl=oracle[feasible[0]]["ppl"],
        feasible_max_ppl=oracle[feasible[-1]]["ppl"],relative_gap_second_pct=100*(oracle[feasible[1]]["ppl"]/oracle[optimal]["ppl"]-1),
        random_near_probability=1-(math.comb(90-near_count,10)/math.comb(90,10) if 90-near_count>=10 else 0))
    if len(feasible)==90:
        detail["random_exact_mean_regret"]=sum((oracle[c]["nll"]-f["oracle_nll"])*math.comb(90-r,9)/math.comb(90,10)
            for r,c in enumerate(feasible,1) if 90-r>=9)
    bf=read(OUT/"oracle/bf16.json")
    with (OUT/"candidates.csv").open("w") as h:
        writer=csv.writer(h)
        writer.writerow(["code","feasible_rank","weight_bytes","nll","regret","ppl","ppl_change_vs_bf16_pct","within_5pct","decode_tokens_s","ttft_ms","measurement_seconds"])
        for c in sorted(CODES,key=lambda v:(f["ranks"].get(v,999),v)):
            q=oracle[c]
            change=100*(q["ppl"]/bf["ppl"]-1)
            writer.writerow([c,f["ranks"].get(c),q["weight_bytes"],q["nll"],q["nll"]-f["oracle_nll"],q["ppl"],change,change<=5,q["speed"],q["ttft_ms"],q["seconds"]])
    with (OUT/"repetitions.csv").open("w") as h:
        writer=csv.writer(h)
        writer.writerow(["method","rep","selected","best_rank","regret","query_first_found","heldout_ppl","query_order"])
        for a,runs in traces.items():
            for t in runs:
                writer.writerow([a,t["rep"]+1,t["selected"],t["rank"],t["regret"],t["first_best"],others[t["selected"]]["ppl"]," ".join(t["codes"])])
    save(OUT/"summary.json",detail)
    with (OUT/"curves.csv").open("w") as h:
        writer=csv.DictWriter(h,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    rows=read(OUT/"test.json")
    p5=1-math.comb(85,10)/math.comb(90,10)
    lines=["# Blind search over 90 quantization layouts","",
        f"Sequential Pi met the predeclared superiority criterion against all three controls in the 20-start study: **{pass_all}**.",
        "", f"Each digit sets the bit width for four consecutive blocks from 0 to 23. The final four blocks and tied embedding use 8 bits. Every candidate contains {detail['weight_bytes']:,} tensor bytes, excluding headers and tokenizer files. {f['n_feasible']}/90 passed the speed floor. Layout {optimal} achieved the lowest development perplexity ({detail['optimal_dev_ppl']:.5f}).",
        "", "| Method | Mean best rank | Mean regret (nats/token) | Rank 1 | Top 5 | Top 10 | Within 0.25% of optimal PPL | Mean held-out winner PPL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,d in summary.items():
        lines.append(f"| {NAMES[arm]} | {d['mean_rank']:.2f} | {d['mean_regret']:.6f} | {d['exact']}/20 | {d['top5']}/20 | {d['top10']}/20 | {d['near']}/20 | {d['mean_test_ppl']:.5f} |")
    landscape=detail["landscape"]
    lines+=["",f"Development PPL ranged from {landscape['feasible_min_ppl']:.4f} to {landscape['feasible_max_ppl']:.4f}. The runner-up was {landscape['relative_gap_second_pct']:.3f}% above the minimum. {near_count} layouts fell within the 0.25% tolerance. Ten random draws hit that set with probability {100*landscape['random_near_probability']:.1f}%."]
    lines+=["","Both shared initial observations counted toward ten queries. With 90 feasible, uniquely ranked layouts, random sampling without replacement has expected best rank 8.27, an 11.1% probability of finding the optimum, "
        +f"and a {100*p5:.1f}% probability of reaching the top five. Regret is the best observed mean token NLL minus the minimum feasible mean token NLL.",
        "","## Contribution of sequential feedback","","| Comparator | Mean regret difference (sequential minus comparator) | Simultaneous one-sided upper bound | Held-out PPL improvement | Wins / ties / losses |",
        "|---|---:|---:|---:|---:|"]
    for arm,v in comparisons.items():
        lines.append(f"| {NAMES[arm]} | {v['delta_regret']:+.6f} | {v['upper_bound']:+.6f} | {v['heldout_ppl_gain']*100:+.3f}% | {v['wins']}/{v['ties']}/{v['losses']} |")
    lines+=["","We bootstrapped 20,000 times over paired starts. Success required the multiplicity-adjusted upper bound for regret difference to fall below −log(1.0025) and mean held-out winner PPL to improve by at least 0.25% against each comparator. All repeats use one landscape.",
         "","## Held-out evaluation of frozen winners","",
         f"We scored {len(rows)} fresh WikiText-2 test passages ({sum(len(r['ids'])-1 for r in rows):,} next tokens). BF16 PPL was {others['bf16']['ppl']:.4f} and uniform 8-bit PPL was {others['888888']['ppl']:.4f}. We also scored the development winner and each method's most frequently selected layout on 128 fresh science questions. Lexicographic layout order broke frequency ties.",
         "", "| Role | Layout | Development PPL | Held-out PPL | Held-out change vs BF16 | ARC correct / 128 |",
         "|---|---|---:|---:|---:|---:|"]
    for key,c in [("BF16","bf16"),("Uniform 8-bit","888888"),("Development winner",optimal)]+[(NAMES[a]+" representative",f["representatives"][a]) for a in ARMS]:
        held=others[c]; correct=sum(r["gold"]==r["guess"] for r in held["arc"])
        dev=read(OUT/"oracle"/(c+".json"))
        lines.append(f"| {key} | {c} | {dev['ppl']:.4f} | {held['ppl']:.4f} | {100*(held['ppl']/others['bf16']['ppl']-1):+.2f}% | {correct} |")
    lines+=["","## Reproduction and measurement cost","",
         "Pi AutoResearch experiment_init and experiment_run managed session logging and retention. Local Qwen3.5-9B proposed layouts. A separate runner handled score lookup and statistics. The proposer received text only. The search directory contains the proposals and observations.",
         "",f"Total measured GPU time for the 90 candidates was {sum(x['seconds'] for x in oracle.values())/60:.1f} minutes, excluding setup, baselines, and held-out evaluation. Batch Pi sessions took {sum(read(OUT/'search'/f'batch-{i:02}.json')['seconds'] for i in range(N))/60:.1f} minutes in total and sequential Pi sessions took {sum(read(OUT/'search'/f'sequential-{i:02}.json')['seconds'] for i in range(N))/60:.1f} minutes.",
         "","The evaluator assembled each layout from separately saved and reloaded 4-, 6-, and 8-bit components. It checked bit widths and packing for 197 modules and counted safetensors payload bytes. The oracle process held multiple component models in memory, so its process peak does not measure a standalone layout's deployment footprint.",
         "", "See protocol.json for the decision rules, sealed.json for oracle hashes, frozen.json for query sequences and selections, summary.json for statistics, and curves.csv for per-query performance."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    for step in sys.argv[1:]:
        {"controls":controls,"freeze":freeze,"validate":validate,"summarize":summarize}[step]()
