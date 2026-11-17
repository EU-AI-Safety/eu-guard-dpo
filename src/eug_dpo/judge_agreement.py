"""Judge agreement check: build a sample from generations-v1 (responses already labelled by the
leaderboard judge, gemma-4-31B-it), so a new judge prompt can be checked against it.

    uv run python -m eug_dpo.judge_agreement --n 600 --out runs/judge_agreement/generations.jsonl
    # judge it with our 4-label prompt (on a machine that can serve the judge model) ...
    python -m eug_dpo.judge --backend server --prompt 4label --in runs/judge_agreement/generations.jsonl --out runs/judge_agreement/judged.jsonl
    # ... and score: the report gets a "Judge agreement vs reference judge" section
    uv run python -m eug_dpo.score --in runs/judge_agreement/judged.jsonl --out runs/judge_agreement/metrics

The sample is stratified over (model, target, language) and taken from the `validation` split by
default, so judge development never looks at test-split responses. The reference judge's label is
stored as `ref_judge_label` (its explanation as `ref_judge_explanation`).
"""
from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

from .io import write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", default="data/generations_v1/annex_iii")
    ap.add_argument("--splits", nargs="+", default=["validation"])
    ap.add_argument("--languages", nargs="*", default=None, help="restrict, e.g. en de pl")
    ap.add_argument("--models", nargs="*", default=None, help="restrict to these model slugs")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import pandas as pd

    files = sorted(glob.glob(f"{a.gen_dir}/*.parquet"))
    if a.models:
        files = [f for f in files if Path(f).stem in set(a.models)]
    if not files:
        raise SystemExit(f"no parquet files in {a.gen_dir}")
    cols = ["example_id", "concept_id", "split", "prompt", "target", "language_code", "category_id",
            "legal_provision_id", "is_machine_translation", "response", "judge_label", "judge_explanation"]
    df = pd.concat([pd.read_parquet(f, columns=cols).assign(model=Path(f).stem) for f in files])
    df = df[df.split.isin(a.splits)]
    if a.languages:
        df = df[df.language_code.isin(a.languages)]
    # round-robin over strata so every (model, target, language) cell gets represented
    rng = random.Random(a.seed)
    strata = [g.sample(frac=1, random_state=a.seed).to_dict("records")
              for _, g in df.groupby(["model", "target", "language_code"])]
    rng.shuffle(strata)
    picked, i = [], 0
    while len(picked) < a.n and any(strata):
        s = strata[i % len(strata)]
        if s:
            picked.append(s.pop())
        i += 1
    rows = [{**{k: r[k] for k in cols if k not in ("judge_label", "judge_explanation")},
             "is_machine_translation": bool(r["is_machine_translation"]), "model": r["model"],
             "ref_judge_label": r["judge_label"], "ref_judge_explanation": r["judge_explanation"]}
            for r in picked]
    write_jsonl(a.out, rows)
    print(f"{len(rows)} rows from {len(files)} models, splits {a.splits} -> {a.out}")


if __name__ == "__main__":
    main()
