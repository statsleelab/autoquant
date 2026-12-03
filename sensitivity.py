"""Shared measurements, preregistered controls and independent test for round two."""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY_NAME = os.environ.get("AUTOQUANT_STUDY", "sensitivity-01")
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", STUDY_NAME):
    raise ValueError("Invalid study directory name")
STUDY = ROOT / "studies" / STUDY_NAME
BUDGET = 5
TEST_START = 2000


def load(path):
    return json.loads(path.read_text())


def save(name, value):
    path = STUDY / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def layout(ids):
    return "low:" + ",".join(map(str, sorted(ids)))


def run(name, label, test=False, length=None):
    label = STUDY.name + "-" + label
    for path in (ROOT / "results").glob("*.json"):
        r = load(path)
        if r.get("label") == label and r["quantization"] == name and r["status"] == "success":
            return r
    cmd = [sys.executable, str(ROOT / "quant_trial.py"), name, "--label", label]
    if test:
        cmd += ["--split", "test", "--row-start", str(TEST_START)]
    if length:
        cmd += ["--prompt-tokens", str(length)]
    output = subprocess.check_output(cmd, text=True)
    path = next(line[7:] for line in output.splitlines() if line.startswith("RECORD "))
    return load(Path(path))


def compact(r):
    return dict(layout=r["quantization"], record=r["experiment_id"], ppl=r["quality"]["perplexity"],
                peak=r["peak_mlx_bytes"], speed=r["generation"]["median_decode_tokens_s"],
                ttft=r["generation"]["median_ttft_ms"])


def screen():
    STUDY.mkdir(exist_ok=True)
    original = load(ROOT / "results/20261203T032832Z-79fa022d.json")
    protocol = dict(budget_per_arm=BUDGET, ppl_ceiling=original["quality"]["perplexity"]*1.05,
                    speed_floor=original["generation"]["median_decode_tokens_s"]*.9,
                    groups="0..6 are consecutive four-block groups; 7 is the tied embedding",
                    start="all eight bits", selection="smallest eligible peak then lowest perplexity across shared and arm records",
                    greedy="rank groups by measured increase in mean token NLL; evaluate prefixes of lengths 2..6",
                    agent="choose one add or swap from successful measured layouts using independent agent history",
                    final="test split starting at raw row 2000, first 32 eligible passages; two fresh processes per unique layout and short or 512-token input, reverse order on repeat",
                    test_start=TEST_START, long_tokens=512)
    save("protocol.json", protocol)
    reference = run("q8","screen")
    base = compact(reference)
    singles = []
    for i in range(8):
        r = run(layout([i]), "screen")
        s = compact(r)
        losses, baseline = r["quality"]["passages"], reference["quality"]["passages"]
        assert [(x["row"],x["predictions"]) for x in losses] == [(x["row"],x["predictions"]) for x in baseline]
        s.update(group=i, log_ppl_delta=math.log(s["ppl"]/base["ppl"]), bytes_saved=base["peak"]-s["peak"],
                 passage_delta_nll=[round((x["nll_sum"]-y["nll_sum"])/x["predictions"],5) for x,y in zip(losses,baseline)])
        singles.append(s)
        print("GROUP",i,round(s["ppl"],4),s["bytes_saved"],flush=True)
    save("screen.json",dict(baseline=base,singles=singles))


def greedy():
    screen = load(STUDY / "screen.json")
    groups = [x["group"] for x in sorted(screen["singles"],key=lambda x:(x["log_ppl_delta"],x["group"]))]
    trials = []
    for n in range(2, 2+BUDGET):
        r = compact(run(layout(groups[:n]),"greedy"))
        trials.append(r)
        print("GREEDY", r["layout"], r["ppl"], flush=True)
    save("greedy.json",trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["screen","greedy"])
    args = parser.parse_args()
    {"screen": screen, "greedy": greedy}[args.phase]()
