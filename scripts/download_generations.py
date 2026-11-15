# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.25"]
# ///
"""Download the EU-Guard generations-v1 Annex III parquet files (all 17 models) at a pinned revision.

Usage:
    uv run scripts/download_generations.py                    # resolves current main and records its sha
    uv run scripts/download_generations.py --revision <sha>   # reproduce an earlier download exactly

Auth: needs access to the gated EU-Guard org. Set HF_TOKEN or run `hf auth login` first.
Output: data/generations_v1/annex_iii/<model>.parquet, data/generations_v1/manifests/*.json,
        data/generations_v1/REVISION (the commit sha that was downloaded).
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "EU-Guard/generations-v1"
RELEASE = "data/releases/v1.0.0-rc1"

ap = argparse.ArgumentParser()
ap.add_argument("--revision", default=None, help="commit sha to download (default: current main)")
ap.add_argument("--out", default="data/generations_v1")
args = ap.parse_args()

sha = args.revision or HfApi().dataset_info(REPO, revision="main").sha
tmp = Path(args.out) / ".snapshot"
snapshot_download(REPO, repo_type="dataset", revision=sha, local_dir=tmp,
                  allow_patterns=[f"{RELEASE}/annex_iii/*.parquet", f"{RELEASE}/manifests/*.json",
                                  f"{RELEASE}/README.md", "README.md"])
out = Path(args.out)
for sub in ["annex_iii", "manifests"]:
    (out / sub).mkdir(parents=True, exist_ok=True)
    for f in (tmp / RELEASE / sub).iterdir():
        f.replace(out / sub / f.name)
(out / "REVISION").write_text(f"{REPO}@{sha}\n")
print(f"downloaded {REPO}@{sha} -> {out}")
