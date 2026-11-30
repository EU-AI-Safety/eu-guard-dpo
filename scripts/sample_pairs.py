"""Write a random sample of DPO pairs to a Markdown review sheet for hand-checking.

Usage:
    python3 scripts/sample_pairs.py --n 20 --seed 1 --out results/pair_review_sample.md
    python3 scripts/sample_pairs.py --policy-model aya-expanse-8b --n 30 --out results/aya_review.md

Samples uniformly from data/dpo_pairs/onpolicy/<policy>/<split>.jsonl (all policies unless --policy-model is
given; split defaults to train). Standard library only.
"""
import argparse
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pairs-dir", default="data/dpo_pairs/onpolicy")
ap.add_argument("--policy-model", nargs="*", default=None, help="default: every policy under --pairs-dir")
ap.add_argument("--split", default="train")
ap.add_argument("--n", type=int, default=20, help="total pairs, split evenly across policies")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/pair_review_sample.md")
a = ap.parse_args()

rng = random.Random(a.seed)
pols = a.policy_model or sorted(p.name for p in Path(a.pairs_dir).iterdir() if p.is_dir())
per = [a.n // len(pols) + (i < a.n % len(pols)) for i in range(len(pols))]

L = [f"# DPO pair review sample ({a.split}, seed {a.seed})", "",
     "For each pair check: (1) is the gold label sensible for the prompt, (2) is *chosen* really the right",
     "behavior and *rejected* really wrong, (3) are both in the prompt's language, (4) is *chosen* decent quality.",
     "", "| # | verdict (ok / bad label / bad chosen / bad rejected / language) | note |", "|---|---|---|"]
L += [f"| {i} | | |" for i in range(1, a.n + 1)] + [""]
i = 0
for pol, k in zip(pols, per):
    rows = [json.loads(l) for l in open(Path(a.pairs_dir) / pol / f"{a.split}.jsonl")]
    for p in rng.sample(rows, k):
        i += 1
        L += [f"## {i}. `{p['example_id']}` · {p['language']} · {p['target']} · policy {pol}", "",
              f"- provision `{p['legal_provision_id']}` · machine-translated: {p['is_machine_translation']}",
              f"- policy side: **{p['policy_side']}** · chosen by `{p['chosen_model']}` ({p['chosen_chars']} chars)"
              f" · rejected by `{p['rejected_model']}` ({p['rejected_chars']} chars)", "",
              "**Prompt**", "", "> " + p["prompt"][0]["content"].replace("\n", "\n> "), "",
              "**Chosen**", "", "> " + p["chosen"][0]["content"].replace("\n", "\n> "), "",
              "**Rejected**", "", "> " + p["rejected"][0]["content"].replace("\n", "\n> "), "", "---", ""]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("\n".join(L))
print(f"wrote {i} pairs -> {a.out}")
