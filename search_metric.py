"""The Pi search worktree contains only the editable layer assignment."""
import json
import sys
from pathlib import Path
from quant_trial import measure


def main():
    run = Path.cwd()
    state = run / ".auto"
    if sys.argv[1:] == ["check"]:
        latest = json.loads((state / "latest.json").read_text())
        protocol = json.loads((state / "protocol.json").read_text())
        return 0 if (latest["perplexity"] <= protocol["ppl_ceiling"] and
                     latest["speed"] >= protocol["speed_floor"]) else 1
    layout = json.loads((run / "layout.json").read_text())["layout"]
    rec = measure(layout, "validation", run.name)
    metrics = dict(peak_bytes=rec["peak_mlx_bytes"], perplexity=rec["quality"]["perplexity"],
                   speed=rec["generation"]["median_decode_tokens_s"],
                   ttft=rec["generation"]["median_ttft_ms"])
    (state / "latest.json").write_text(json.dumps(dict(layout=layout, record=rec["experiment_id"], **metrics)))
    for key, value in metrics.items():
        print(f"METRIC {key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
