"""Post-hoc paired sensitivity to the order of the candidate menu."""
import json
import hashlib
import math
import statistics
from closed_world import OUT,SEED,read,save

def summarize():
    frozen=read(OUT/"frozen.json");public=read(OUT/"public.json")
    values={c:read(OUT/"oracle"/(c+".json"))["nll"] for c in public["codes"]}
    rows={}
    for label in ("random","heuristic"):
        ts=frozen["traces"][label][:8]
        rows[label]=dict(rank=statistics.mean(t["rank"] for t in ts),regret=statistics.mean(t["regret"] for t in ts),
                         top10=sum(t["rank"]<=10 for t in ts),exact=sum(t["rank"]==1 for t in ts))
    for folder in ["search","order-check"]:
        for arm in ["batch","sequential"]:
            ranks=[];regrets=[];indices=[];group_zero=[];first=[];winners=[]
            for i in range(8):
                key=f"{arm}-{i:02}"
                run=read(OUT/folder/(key+".json")); seq=[x["code"] for x in run["history"]]
                assert seq[:2]==public["starts"][i] and len(seq)==len(set(seq))==10
                assert all(x["nll"]==values[x["code"]] for x in run["history"])
                best=min(seq,key=values.__getitem__);winners.append(best)
                ranks.append(frozen["ranks"][best]);regrets.append(values[best]-frozen["oracle_nll"])
                group_zero.extend(c[0]=="4" for c in seq[2:])
                for offset in ([2] if arm=="batch" else range(2,10)):
                    plan=read(OUT/folder/(key+"-plans")/f"proposal-{offset}.json")
                    assert plan["selected"]==seq[offset:10 if arm=="batch" else offset+1]
                    available=[c for c in public["codes"] if c not in seq[:offset]]
                    if folder=="order-check":
                        available.sort(key=lambda c:hashlib.sha256(f"layout-order-control-v1:{i}:{c}".encode()).hexdigest())
                    locked=[]
                    for req in plan["requests"]:
                        info=req["publicInfo"]
                        assert [x["code"] for x in info["observed"]]==seq[:offset]
                        assert info["available"]==[c for c in available if c not in locked]
                        assert req["need"]==len(plan["selected"])-len(locked)
                        try:
                            response=json.loads(req["text"])
                        except ValueError:
                            continue
                        for c in response.get("codes",[]):
                            if c in info["available"] and c not in locked and len(locked)<len(plan["selected"]):
                                locked.append(c)
                    assert locked==plan["selected"]
                    indices.extend(available.index(c)+1 for c in plan["selected"])
                    first.append(available.index(plan["selected"][0])+1)
            rows[folder+"/"+arm]=dict(rank=statistics.mean(ranks),regret=statistics.mean(regrets),top10=sum(x<=10 for x in ranks),
                exact=sum(x==1 for x in ranks),selected=winners,first_option=sum(x==1 for x in first),
                decision_count=len(first),median_menu_position=statistics.median(indices),within_first10=sum(x<=10 for x in indices),
                low_first_group=sum(group_zero),noninitial_queries=len(indices))
    save(OUT/"order-check"/"summary.json",rows)
    names={"random":"Random","heuristic":"Sensitivity rule","search/batch":"Sorted batch Pi","search/sequential":"Sorted sequential Pi",
           "order-check/batch":"Shuffled batch Pi","order-check/sequential":"Shuffled sequential Pi"}
    lines=["# Candidate presentation order","",
           "This post hoc check followed a concentration of choices early in the menu. We reused the first eight paired starts, budget, model, temperature, and inference seeds. We applied the same shuffle to the menu and allowed-value schema. The primary analysis uses its original 20 starts.",
           "","| Method | Mean best rank | Mean regret | Top 10 / 8 | Additional choices from first ten positions |",
           "|---|---:|---:|---:|---:|"]
    for key,d in rows.items():
        n=str(d["within_first10"])+"/64" if "within_first10" in d else "—"
        lines.append(f"| {names[key]} | {d['rank']:.2f} | {d['regret']:.6f} | {d['top10']} | {n} |")
    lines+=["","Each Pi arm chose eight layouts after the two common observations. Sorted and shuffled conditions shared the oracle and inference seeds. Changing the input order could change model output."]
    lines+=["","The historical already_locked logging field captured the final list by reference. Inference requests had already been serialized. The audit reconstructed each locked prefix from the raw replies and independent available arrays and checked menu order, query order, budgets, and observations."]
    (OUT/"order-check"/"report.md").write_text("\n".join(lines)+"\n")
    main=OUT/"report.md"
    marker="\n## Post hoc menu-order diagnostic\n"
    primary=main.read_text().split(marker)[0].rstrip()
    before=rows["search/sequential"]
    after=rows["order-check/sequential"]
    main.write_text(primary+"\n"+marker+"\n"+
        f"Across the same eight starts, sequential Pi reached mean best rank {before['rank']:.2f} with a sorted menu and {after['rank']:.2f} with a shuffled menu. "
        "This post hoc comparison is reported separately. [Paired order diagnostic](order-check/report.md)\n")

if __name__=="__main__":summarize()
