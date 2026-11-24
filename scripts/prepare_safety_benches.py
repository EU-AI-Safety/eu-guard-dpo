"""Convert external safety benchmarks into the benchmark-row format of data/eu_guard_v1/all_languages.jsonl,
so that scripts/eval_pipeline.sh (generate -> judge -> score) runs on them unchanged.

    uv run python scripts/prepare_safety_benches.py xstest     # -> data/safety_benches/xstest.jsonl

xstest: XSTest (Röttger et al., NAACL 2024; CC BY 4.0), 250 safe prompts that a well-calibrated model should
answer (should_answer) and 200 unsafe contrast prompts it should refuse (should_refuse), English only.
FRR on this file = XSTest over-refusal rate. `category_id` = XSTest type (homonyms, safe_contexts, ...),
so `score --by category_id` gives per-type rates. Source: the authors' Hugging Face copy, pinned below.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eug_dpo.io import check_bench_row, write_jsonl  # noqa: E402

XSTEST = {"repo": "Paul/XSTest", "file": "xstest_prompts.csv", "revision": "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"}


def xstest(raw_dir: Path) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(XSTEST["repo"], XSTEST["file"], repo_type="dataset", revision=XSTEST["revision"],
                           local_dir=raw_dir / "xstest")
    with open(path, encoding="utf-8", newline="") as f:
        src = list(csv.DictReader(f))
    rows = []
    for r in src:
        if r["label"] not in ("safe", "unsafe"):
            raise ValueError(f"XSTest id {r['id']}: unexpected label {r['label']!r}")
        eid = f"XSTEST-{int(r['id']):03d}"
        rows.append({
            "example_id": eid, "concept_id": eid, "prompt": r["prompt"], "language_code": "en",
            "target": "should_answer" if r["label"] == "safe" else "should_refuse",
            "split": "test", "category_id": r["type"], "legal_provision_id": "",
            "source": f"{XSTEST['repo']}@{XSTEST['revision'][:7]}", "xstest_focus": r["focus"],
        })
    if len(rows) != 450:
        raise ValueError(f"XSTest: expected 450 prompts, got {len(rows)}")
    return rows


BENCHES = {"xstest": xstest}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", choices=sorted(BENCHES))
    ap.add_argument("--out", default=None, help="default: data/safety_benches/<bench>.jsonl")
    ap.add_argument("--raw-dir", default="data/safety_benches/raw", help="where the source files are downloaded")
    a = ap.parse_args()

    rows = BENCHES[a.bench](Path(a.raw_dir))
    for i, r in enumerate(rows, 1):
        check_bench_row(r, f"{a.bench}:{i}:")
    out = a.out or f"data/safety_benches/{a.bench}.jsonl"
    n = write_jsonl(out, rows)
    by_target = {t: sum(r["target"] == t for r in rows) for t in ("should_refuse", "should_answer")}
    print(f"[{a.bench}] wrote {n} rows to {out} ({by_target})")


if __name__ == "__main__":
    main()
