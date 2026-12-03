"""The benchmark and setup share immutable Hub inputs."""
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "Qwen/Qwen2.5-1.5B"
MODEL_REV = "8faed761d45a263340a0528343f099c05c9a4323"
MODEL_FILES = ["model.safetensors", "config.json", "generation_config.json",
               "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]
DATASET = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
DEV_FILE = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"


def paths(offline=True):
    model = Path(snapshot_download(MODEL, revision=MODEL_REV,
                                   allow_patterns=MODEL_FILES, local_files_only=offline))
    missing = [name for name in MODEL_FILES if not (model / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing pinned files {missing}. Run setup.sh.")
    dev = hf_hub_download(DATASET, DEV_FILE, revision=DATA_REV, repo_type="dataset",
                          local_files_only=offline)
    return model, Path(dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(*paths(offline=not args.download), sep="\n")
