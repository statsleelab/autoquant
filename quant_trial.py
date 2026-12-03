"""Measure one verified Qwen configuration, isolating conversion from inference."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from assets import DATASET, DATA_REV, DEV_FILE, MODEL, MODEL_REV, paths

ROOT = Path(__file__).resolve().parent
BLOCKS = 28
GROUP = 64
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def specification(layout):
    if layout == "bf16":
        return {}
    if layout.startswith("low:"):
        groups = [int(i) for i in layout.removeprefix("low:").split(",")]
        if groups != sorted(set(groups)) or any(i not in range(8) for i in groups):
            raise ValueError("Expected distinct ascending group IDs 0..7")
        layers = {"model.embed_tokens": 4 if 7 in groups else 8}
        for i in range(BLOCKS):
            for projection in PROJECTIONS:
                layers[f"model.layers.{i}.{projection}"] = 4 if i // 4 in groups else 8
        return layers
    if layout in ("q4", "q8"):
        default = int(layout[1])
        high = set()
    else:
        prefix, sep, raw = layout.partition(":")
        if prefix != "mixed" or not sep:
            raise ValueError(f"Unknown layout {layout}")
        ids = [int(i) for i in raw.split(",")]
        if ids != sorted(set(ids)) or not all(0 <= i < BLOCKS for i in ids):
            raise ValueError("Use ascending unique zero-based block indices")
        default = 4
        high = set(ids)
    layers = {"model.embed_tokens": default}
    for i in range(BLOCKS):
        for projection in PROJECTIONS:
            layers[f"model.layers.{i}.{projection}"] = 8 if i in high else default
    return layers


def build(layout, dest):
    from mlx_lm.convert import convert
    spec = specification(layout)
    def params(name, module):
        return {"bits": spec[name], "group_size": GROUP, "mode": "affine"}
    convert(str(paths()[0]), str(dest), quantize=True, q_bits=4 if layout != "q8" else 8,
            q_group_size=GROUP, dtype="bfloat16", quant_predicate=params)


def verify_model(model, expected):
    import mlx.core as mx
    actual = {}
    for name, module in model.named_modules():
        if hasattr(module, "bits"):
            if module.group_size != GROUP or module.mode != "affine" or module.weight.dtype != mx.uint32:
                raise ValueError(f"Invalid quantization at {name}")
            # A packed uint32 stores 32/bits original weights along the last axis.
            if module.weight.shape[-1] * 32 != module.scales.shape[-1] * GROUP * module.bits:
                raise ValueError(f"Packed width mismatch at {name}")
            actual[name] = module.bits
    if expected != actual:
        raise ValueError("Reloaded checkpoint differs from requested layer map")
    return actual


def measure(layout, split, label, row_start=0, prompt_tokens=None):
    import benchmark as bench
    from huggingface_hub import hf_hub_download
    if row_start < 0 or (prompt_tokens is not None and prompt_tokens <= 0):
        raise ValueError("Invalid benchmark slice")
    spec = specification(layout)
    filename = DEV_FILE if split == "validation" else DEV_FILE.replace("validation-", "test-")
    eid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    out = ROOT / "results" / f"{eid}.json"
    out.parent.mkdir(exist_ok=True)
    record = dict(experiment_id=eid, label=label, model=MODEL, model_revision=MODEL_REV,
                  tokenizer_revision=MODEL_REV, quantization=layout, seed=17,
                  group_size=GROUP if spec else None, mode="affine" if spec else None,
                  data=dict(repository=DATASET, revision=DATA_REV, file=filename, split=split, row_start=row_start,
                            passages=bench.PASSAGES, min_tokens=bench.MIN_TOKENS, max_tokens=bench.MAX_TOKENS),
                  file_sha256={name: bench.digest(ROOT / name) for name in
                               ("assets.py", "requirements.lock", "benchmark.py", "quant_trial.py")})
    try:
        corpus = Path(hf_hub_download(DATASET, filename, revision=DATA_REV, repo_type="dataset",
                                      local_files_only=split == "validation"))
        with tempfile.TemporaryDirectory(prefix="autoquant-checkpoint-") as temp:
            checkpoint = None
            if spec:
                checkpoint = Path(temp) / "model"
                subprocess.run([sys.executable, __file__, layout, "--build", str(checkpoint)],
                               check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
            bench.run(record, checkpoint, corpus, (lambda model: verify_model(model, spec)) if spec else None,
                      row_start=row_start, prompt_tokens=prompt_tokens)
        record["status"] = "success"
    except Exception as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        tmp.replace(out)
        print(f"RECORD {out}", flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("layout")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--label", default="manual")
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--prompt-tokens", type=int)
    args = parser.parse_args()
    if args.build:
        build(args.layout, args.build)
    else:
        r = measure(args.layout, args.split, args.label, args.row_start, args.prompt_tokens)
        print(r["quantization"], r["quality"]["perplexity"], r["peak_mlx_bytes"],
              r["generation"]["median_decode_tokens_s"], flush=True)
