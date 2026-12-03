"""Run one offline, unquantized Qwen baseline in a fresh macOS process."""
import hashlib
import importlib.metadata as metadata
import json
import math
import platform
import resource
import statistics
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import pyarrow.parquet as pq
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import generate_step

from assets import DATASET, DATA_REV, DEV_FILE, MODEL, MODEL_REV, paths

ROOT = Path(__file__).resolve().parent
PROMPT = "A weather station records the temperature every hour. Over the course of a day,"
GENERATE = 64
REPEATS = 3
PASSAGES = 32
MIN_TOKENS = 64
MAX_TOKENS = 128


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generation(model, prompt):
    # generate_step yields synchronized token IDs. Measure host-visible time.
    tokens = []
    start = perf_counter()
    for token, _ in generate_step(prompt, model, max_tokens=GENERATE):
        now = perf_counter()
        if not tokens:
            first = now
        tokens.append(token)
    if len(tokens) != GENERATE:
        raise RuntimeError("Incomplete generation")
    return {"ttft_ms": (first - start) * 1000,
            "decode_tokens_s": (len(tokens) - 1) / (now - first),
            "token_ids": tokens}


def quality(model, tokenizer, dev, row_start=0):
    rows = []
    for index, text in enumerate(pq.read_table(dev, columns=["text"])["text"]):
        if index < row_start:
            continue
        ids = tokenizer.encode(text.as_py().strip(), add_special_tokens=False)
        if len(ids) < MIN_TOKENS:
            continue
        ids = mx.array(ids[:MAX_TOKENS])[None, :]
        logits = model(ids[:, :-1]).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="sum").item()
        rows.append({"row": index, "predictions": ids.size - 1, "nll_sum": loss})
        if len(rows) == PASSAGES:
            break
    if len(rows) != PASSAGES:
        raise ValueError("Insufficient eligible validation passages")
    count = sum(row["predictions"] for row in rows)
    ppl = math.exp(sum(row["nll_sum"] for row in rows) / count)
    if not math.isfinite(ppl):
        raise ValueError("Nonfinite perplexity")
    return {"perplexity": ppl, "predictions": count, "passages": rows}


def run(record, checkpoint=None, corpus=None, verify=None, row_start=0, prompt_tokens=None):
    mx.set_default_device(mx.gpu)
    mx.random.seed(17)
    record["environment"] = {
        "architecture": platform.machine(), "macos": platform.mac_ver()[0],
        "os_build": subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip(),
        "python": platform.python_version(), "device": mx.device_info(),
        "git": subprocess.check_output(["git", "--version"], text=True).strip(),
        "packages": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()}}
    model_path, dev = paths()
    model_path = checkpoint or model_path
    dev = corpus or dev
    record["data"]["sha256"] = digest(dev)
    model, tokenizer = load(str(model_path), lazy=False)
    dtypes = sorted({str(weight.dtype) for _, weight in tree_flatten(model.parameters())})
    if verify is not None:
        record["verified_modules"] = verify(model)
    elif dtypes != [str(mx.bfloat16)]:
        raise ValueError(f"Unexpected baseline weight types {dtypes}")
    record["weight_dtypes"] = dtypes
    encoded = tokenizer.encode(PROMPT, add_special_tokens=False)
    if prompt_tokens is not None:
        encoded = (encoded * ((prompt_tokens + len(encoded) - 1) // len(encoded)))[:prompt_tokens]
    prompt = mx.array(encoded)
    mx.eval(prompt)
    warm = generation(model, prompt)
    trials = [generation(model, prompt) for _ in range(REPEATS)]
    if any(t["token_ids"] != warm["token_ids"] for t in trials):
        raise RuntimeError("Greedy token IDs changed across repetitions")
    record["generation"] = {
        "prompt": PROMPT, "input_token_ids": encoded, "prompt_tokens": prompt.size, "generated_tokens_per_trial": GENERATE,
        "warmups": 1, "measured_repeats": REPEATS,
        "token_ids": warm["token_ids"], "text": tokenizer.decode(warm["token_ids"]),
        "trials": [{k: v for k, v in t.items() if k != "token_ids"} for t in trials],
        "median_ttft_ms": statistics.median(t["ttft_ms"] for t in trials),
        "median_decode_tokens_s": statistics.median(t["decode_tokens_s"] for t in trials)}
    record["generation_peak_mlx_bytes_since_launch"] = mx.get_peak_memory()
    record["quality"] = quality(model, tokenizer, dev, row_start)
    record["peak_mlx_bytes"] = mx.get_peak_memory()
    record["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main():
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    experiment = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = results / f"{experiment}.json"
    record = {"experiment_id": experiment, "model": MODEL, "model_revision": MODEL_REV,
              "tokenizer_revision": MODEL_REV, "quantization": "none", "seed": 17,
              "data": {"repository": DATASET, "revision": DATA_REV, "file": DEV_FILE,
                       "passages": PASSAGES, "min_tokens": MIN_TOKENS, "max_tokens": MAX_TOKENS},
              "file_sha256": {f: digest(ROOT / f) for f in
                              ["benchmark.py", "assets.py", "requirements.lock"]}}
    try:
        run(record)
        record["status"] = "success"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        tmp.replace(output)
        print(output, flush=True)


if __name__ == "__main__":
    main()
