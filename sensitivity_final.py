"""Freeze both blind arm selections, then evaluate disjoint rows and two prompt lengths."""
import json
import statistics
from pathlib import Path
from sensitivity import ROOT, STUDY, TEST_START, compact, layout, load, run, save


def choose(shared, arm, gates):
    eligible = [r for r in shared + arm if r["ppl"] <= gates["ppl_ceiling"] and r["speed"] >= gates["speed_floor"]]
    return min(eligible, key=lambda r:(r["peak"],r["ppl"]))


def matched(name):
    if not name.startswith("low:"):
        return name
    groups = [int(s) for s in name[4:].split(",")]
    k = sum(g < 7 for g in groups)
    even = [int((i+.5)*7/k) for i in range(k)]
    if 7 in groups:
        even.append(7)
    return layout(even)


def freeze():
    protocol = load(STUDY/"protocol.json")
    screen = load(STUDY/"screen.json")
    agent_state = load(STUDY/"agent.json")
    history = agent_state["history"]
    arms = {"rule":load(STUDY/"greedy.json"), "agent":[
        compact(load(ROOT/"results"/(r["record"]+".json"))) for r in history]}
    shared = [screen["baseline"]] + screen["singles"]
    choices = {}
    for name, trials in arms.items():
        if len(trials)!=protocol["budget_per_arm"] or len(set(r["layout"] for r in trials))!=len(trials):
            raise ValueError("Invalid arm budget")
        choices[name]=choose(shared,trials,protocol)
    roles = {"bf16":"bf16","uniform8":"q8","uniform4":"q4",
             "rule":choices["rule"]["layout"],"agent":choices["agent"]["layout"],
             "matched":matched(choices["agent"]["layout"])}
    selected=dict(roles=roles,selections=choices,
                  shared_best=choose(shared,[],protocol),arms=arms,
                  provenance="Minimum eligible development peak, then minimum perplexity. Shared screen available to both.")
    if (STUDY/"frozen.json").exists():
        if load(STUDY/"frozen.json") != selected:
            raise ValueError("A different selection has already been frozen")
    else:
        save("frozen.json",selected)
    return selected


def evaluate():
    selected=freeze()
    roles=selected["roles"]
    configs=list(dict.fromkeys(roles.values()))
    tasks=[(name,prompt) for prompt in ["short","512"] for name in configs]
    previous=load(ROOT/"studies/pilot-a5a9c3fc/heldout.json")
    old=load(ROOT/"results"/(previous["results"]["BF16"]["records"][0]+".json"))
    old_rows={p["row"] for p in old["quality"]["passages"]}
    expected_rows=None
    grouped={name:{"short":[],"512":[]} for name in configs}
    for rep,order in enumerate([tasks,tasks[::-1]],1):
        for name,profile in order:
            tag=f"final-{profile}-{rep}"
            rec=run(name,tag,test=True,length=512 if profile=="512" else None)
            rows = [(p["row"],p["predictions"]) for p in rec["quality"]["passages"]]
            if expected_rows is None:
                expected_rows=rows
            assert rows == expected_rows and min(r for r,_ in rows)>=TEST_START
            assert not old_rows.intersection(r for r,_ in rows)
            assert rec["data"]["split"]=="test" and rec["data"]["row_start"]==TEST_START
            assert (rec["generation"]["prompt_tokens"]==512)==(profile=="512")
            if name!="bf16":
                assert len(rec["verified_modules"])==197
            grouped[name][profile].append(compact(rec))
            print("FINAL",rep,profile,name,round(rec["quality"]["perplexity"],3),flush=True)

    profiles={}
    for prof in ["short","512"]:
        baseline=grouped["bf16"][prof]
        ceiling=baseline[0]["ppl"]*1.05
        floor=statistics.median(r["speed"] for r in baseline)*.9
        rows={}
        for role,name in roles.items():
            pair=grouped[name][prof]
            assert len(pair)==2 and pair[0]["ppl"]==pair[1]["ppl"] and pair[0]["ppl"]==grouped[name]["short"][0]["ppl"]
            speed=statistics.median(r["speed"] for r in pair)
            rows[role] = dict(layout=name,ppl=pair[0]["ppl"],speed=speed,
                peak=max(r["peak"] for r in pair),ttft=statistics.median(r["ttft"] for r in pair),
                pass_gates=pair[0]["ppl"]<=ceiling and speed>=floor,runs=pair)
        profiles[prof]=dict(ceiling=ceiling,floor=floor,rows=rows)
    save("heldout.json",dict(profiles=profiles,passage_rows=expected_rows,roles=roles,
                             baseline_test_overlap=0,scored_tokens=sum(x[1] for x in expected_rows)))
    report(selected, profiles, expected_rows)


def report(selected, profiles, rows):
    screen=load(STUDY/"screen.json")
    pi=load(STUDY/"agent.json")
    lines=["# M4 Qwen2.5-1.5B sensitivity-guided quantization","",
           "Each probe lowered one region of the 8-bit model to 4 bits. Both methods saw the same eight probes and evaluated five additional combinations.",
           "", "## Single-region sensitivity", "",
           "| Region at 4 bits | Development PPL | MiB saved vs 8-bit | Decode tokens/s |",
           "|---|---:|---:|---:|"]
    short=profiles["short"]["rows"]
    long=profiles["512"]["rows"]
    for pos,key in enumerate(["rule","agent"]):
        local_name={"rule":"Sensitivity rule","agent":"Pi agent"}[key]
        reduction=100*(1-short[key]["peak"]/short["uniform8"]["peak"])
        change=100*(short[key]["ppl"]/short["bf16"]["ppl"]-1)
        passed=short[key]["pass_gates"] and long[key]["pass_gates"]
        statement=(f"**{local_name}** selected a layout that "
                   f"{'passed' if passed else 'failed'} the joint held-out gates across both input lengths. "
                   f"Short-input peak memory fell {reduction:.1f}% versus uniform 8-bit. Held-out PPL changed {change:+.2f}% versus BF16.")
        lines[3+pos*2:3+pos*2]=["",statement]
    for s in screen["singles"]:
        i=s["group"]
        name="Tied embedding" if i==7 else f"Blocks {4*i}–{4*i+3}"
        lines.append(f"| {name} | {s['ppl']:.4f} | {s['bytes_saved']/2**20:.1f} | {s['speed']:.1f} |")
    lines += ["","## Equal-budget search", "",
              "Groups 0–6 each contain four consecutive blocks. Group 7 is the tied embedding. Listed groups use 4 bits and the remaining groups use 8 bits.",
              "", "| Trial | Method | 4-bit groups | Development PPL | Peak MLX GiB | Passed |",
              "|---:|---|---|---:|---:|---|"]
    gates=load(STUDY/"protocol.json")
    for ix in range(5):
        for arm in ["rule","agent"]:
            r=selected["arms"][arm][ix]
            ok=r["ppl"]<=gates["ppl_ceiling"] and r["speed"]>=gates["speed_floor"]
            lines.append(f"| {ix+1} | {arm} | {r['layout'][4:]} | {r['ppl']:.4f} | {r['peak']/2**30:.3f} | {'Pass' if ok else 'Fail'} |")
    lines += ["","## Held-out evaluation","",
              f"After freezing both choices, we predicted {sum(n for _,n in rows)} tokens across {len(rows)} fresh WikiText-2 test passages disjoint from the earlier evaluation. We ran two independent processes per configuration for short and 512-token inputs, reversing the second run order. The long input repeats the prompt tokens.",
              "", "| Input | Role | Layout | PPL | Peak MLX GiB | Decode tokens/s | First token ms | Passed |",
              "|---|---|---|---:|---:|---:|---:|---|"]
    for prof,data in profiles.items():
        for name,r in data["rows"].items():
            lines.append(f"| {prof} | {name} | {r['layout']} | {r['ppl']:.4f} | {r['peak']/2**30:.3f} | {r['speed']:.1f} | {r['ttft']:.1f} | {'Pass' if r['pass_gates'] else 'Fail'} |")
    lines += ["","The PPL ceiling was 5% above matched BF16 and the speed floor was 90% of BF16 at each input length. Speed and latency are medians of process medians. Memory is the larger MLX peak. Identical layouts share measurements.",
              "", "## Experiment records", "",
              "See protocol.json for gates, screen.json for the probes, greedy.json and agent.json for search histories, frozen.json for selections, and heldout.json for repeat identifiers. Pi records and proposal inputs are in "+pi["pi_repository"]+"/.auto/."]
    (STUDY/"report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    evaluate()
