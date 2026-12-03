"""Score frozen choices on held-out WikiText documents in two fresh processes per layout."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main(study):
    state = study / ".auto"
    frozen = read(state / "frozen.json")
    history = read(state / "history.json")
    protocol = read(state / "protocol.json")
    if len(history) != 1 + protocol["candidate_budget"]:
        raise ValueError("Search must finish before opening the test split")
    roles = {"BF16": "bf16", "Uniform 8-bit": "q8", "Uniform 4-bit": "q4",
             "Frozen mixed": frozen["candidate"], "Matched control": frozen["control"]}
    layouts = list(dict.fromkeys(roles.values()))
    buckets = {k: [] for k in layouts}
    for rep, order in enumerate([layouts, layouts[::-1]], 1):
        for layout in order:
            label = f"{study.name}-heldout-{rep}"
            prior = [read(p) for p in (ROOT / "results").glob("*.json")]
            done = [r for r in prior if r.get("label") == label and r["status"] == "success"
                    and r["quantization"] == layout and r["data"].get("split") == "test"]
            if not done:
                output = subprocess.check_output([sys.executable, str(ROOT / "quant_trial.py"),
                      layout, "--label", label, "--split", "test"], text=True)
                file = next(line.removeprefix("RECORD ") for line in output.splitlines() if line.startswith("RECORD "))
                done = [read(Path(file))]
            r = done[-1]
            buckets[layout].append(r)
            print("HELDOUT", rep, layout, r["quality"]["perplexity"], flush=True)
    summary = {}
    for role, layout in roles.items():
        records = buckets[layout]
        if records[0]["quality"] != records[1]["quality"]:
            raise ValueError("Held-out quality did not reproduce")
        summary[role] = dict(layout=layout, perplexity=records[0]["quality"]["perplexity"],
                            predictions=records[0]["quality"]["predictions"],
                            peak_bytes=[r["peak_mlx_bytes"] for r in records],
                            speeds=[r["generation"]["median_decode_tokens_s"] for r in records],
                            ttfts=[r["generation"]["median_ttft_ms"] for r in records],
                            records=[r["experiment_id"] for r in records])
    bf = summary["BF16"]
    ceiling = bf["perplexity"] * protocol["quality_ratio"]
    floor = statistics.median(bf["speeds"]) * protocol["speed_ratio"]
    for row in summary.values():
        row["eligible"] = row["perplexity"] <= ceiling and statistics.median(row["speeds"]) >= floor
    selected = summary["Frozen mixed"]
    uniforms = [r for k,r in summary.items() if k.startswith("Uniform") and r["eligible"]]
    device_win = bool(frozen["eligible_on_dev"] and selected["eligible"] and uniforms and
                      max(selected["peak_bytes"]) < min(min(r["peak_bytes"]) for r in uniforms))
    control = summary["Matched control"]
    doc = dict(study=study.name, protocol=protocol, frozen=frozen, test_ppl_ceiling=ceiling,
               test_speed_floor=floor, results=summary, device_win=device_win,
               control_ppl_delta=selected["perplexity"]-control["perplexity"])
    def median(row, field):
        return statistics.median(row[field])
    doc["candidate_minus_control"] = {
        "perplexity": doc["control_ppl_delta"],
        "decode_tokens_s": median(selected,"speeds") - median(control,"speeds"),
        "ttft_ms": median(selected,"ttfts") - median(control,"ttfts"),
        "peak_mlx_bytes": median(selected,"peak_bytes") - median(control,"peak_bytes")}
    for name, row in summary.items():
        row["ppl_change_vs_bf16_pct"] = 100 * (row["perplexity"] / bf["perplexity"] - 1)
    (study/"heldout.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    lines = ["# Qwen2.5-1.5B on Apple M4",
             "", "Pi AutoResearch pilot with five proposals from local Qwen3.5-9B. "
             "Every MLX measurement used its own process after unloading the proposer.",
             "", "## Development search", "",
             "| Layout (8-bit block IDs for mixed) | Pi decision | PPL | GiB | tok/s |",
             "|---|---|---:|---:|---:|"]
    for r in history:
        lines.append(f"| {r['layout']} | {r['status']} | {r['perplexity']:.4f} | {r['peak_bytes']/2**30:.3f} | {r['speed']:.2f} |")
    lines += ["", f"Development gates: PPL ≤ {protocol['ppl_ceiling']:.4f}, speed ≥ {protocol['speed_floor']:.2f} tok/s.",
              "", "## Held-out comparison", "",
              f"WikiText-2 raw test, first 32 eligible passages, {bf['predictions']} predictions. "
              f"PPL ceiling {ceiling:.4f}; throughput floor {floor:.2f} tok/s. Each pair shows two independent launches.",
              "", "| Layout | PPL | Peak MLX GiB | Decode tok/s | TTFT ms | Pass |",
              "|---|---:|---|---|---|---|"]
    for name,r in summary.items():
        def pair(key,scale=1):
            return " / ".join(f"{x/scale:.2f}" for x in r[key])
        lines.append(f"| {name} | {r['perplexity']:.4f} | {pair('peak_bytes',2**30)} | {pair('speeds')} | {pair('ttfts')} | {r['eligible']} |")
    lines += ["", f"Device memory win against eligible uniform baselines: {device_win}.",
              f"Frozen candidate minus matched-control perplexity: {doc['control_ppl_delta']:+.4f}.",
              "", "The final sample was reserved until the selection was frozen. A single 32-passage sample and generation prompt limit generalization.",
              "", "Per-run JSON under the project results directory contains the actual reloaded bit map, passage losses, token IDs, peak memory, and software versions. "
              "The .auto directory in this study contains the frozen decision, trial history, protocol, and Pi event log."]
    (study/"report.md").write_text("\n".join(lines)+"\n")
    print(study/"report.md")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    main(parser.parse_args().study.resolve())
