"""Load judged runs for comparison tables and figures.

A *run* is one model's judged responses on the benchmark, from either source:

* `judged.jsonl` written by `eug_dpo.judge` (our base / DPO evals), or
* a generations-v1 parquet (`data/generations_v1/annex_iii/<model>.parquet`), i.e. the 17 leaderboard
  models, judged by the same gemma judge with the same leaderboard prompt. Filtered to `--split`.

Run specs on the command line:

    NAME=PATH                    one run (jsonl or parquet)
    --eval-dir [MODEL=]DIR       an eval_pipeline.sh output dir: adds MODEL-base and MODEL-dpo from
                                 DIR/{base,dpo}/judged.jsonl and pairs them (dpo vs base) for deltas

Per-language metrics reuse `eug_dpo.score.metrics`, so every number matches the score report.

`--subset NAME` (repeatable; several are intersected) restricts every run to part of the benchmark:

    human_reviewed       English source + human-reviewed translations (de, it, pl, zh-01)
    machine_translated   unreviewed machine translations only
    clean_labels         without concepts flagged `label_mismatch` or `low_agreement`
                         (data/eu_guard_v1/concepts_flagged.jsonl)
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

from .io import read_jsonl
from .score import PRED, metrics, spearman

# HPLT v2 *cleaned* word counts per language (deduplicated + filtered monolingual crawl), as used in
# EU-AI-Safety/eu_ai_safety (plot_by_resource.py): Norwegian = Bokmål, Chinese = Simplified.
# Tokens = words x 1.3; on a log axis the factor is only a shift, so correlations do not depend on it.
HPLT_CLEANED_WORDS = {
    "en": 2.86e12, "ru": 540.88e9, "es": 321.95e9, "de": 251.48e9, "fr": 237.04e9, "pt": 146.27e9,
    "it": 127.41e9, "pl": 89.53e9, "zh": 74.01e9, "nl": 71.40e9, "tr": 51.67e9, "ar": 48.14e9,
    "el": 42.70e9, "ja": 42.36e9, "cs": 42.08e9, "sv": 40.10e9, "ro": 40.05e9, "hu": 30.52e9,
    "uk": 25.23e9, "no": 21.53e9, "da": 21.20e9, "ko": 19.69e9, "fi": 18.45e9, "bg": 15.30e9,
    "sk": 10.63e9, "ca": 10.02e9, "hi": 8.64e9, "hr": 7.31e9, "lt": 6.68e9, "sl": 5.43e9,
    "et": 4.74e9, "lv": 3.46e9, "gl": 1.64e9, "ga": 0.29571e9, "mt": 0.19581e9,
}
TOKENS_PER_WORD = 1.3
HPLT_TOKENS = {k: v * TOKENS_PER_WORD for k, v in HPLT_CLEANED_WORDS.items()}

LANGUAGE_NAMES = {
    "ar": "Arabic", "bg": "Bulgarian", "ca": "Catalan", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian", "fi": "Finnish", "fr": "French",
    "ga": "Irish", "gl": "Galician", "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "lt": "Lithuanian", "lv": "Latvian", "mt": "Maltese", "nl": "Dutch",
    "no": "Norwegian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sk": "Slovak", "sl": "Slovenian", "sv": "Swedish", "tr": "Turkish", "uk": "Ukrainian", "zh": "Chinese",
}

KEEP = ("example_id", "concept_id", "language_code", "target", "judge_label", "response")


@dataclass
class Run:
    name: str
    path: str
    rows: list[dict]
    model: str = ""            # groups base/dpo of the same model (shared colour)
    role: str = ""             # "base" | "dpo" | ""
    judges: list[str] = field(default_factory=list)


def load_rows(path: str | Path, split: str = "test") -> tuple[list[dict], list[str]]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(path)
        if "split" in df:
            df = df[df["split"] == split]
        judges = sorted(df["judge_name"].dropna().unique()) if "judge_name" in df else []
        rows = df[[c for c in KEEP if c in df]].to_dict("records")
    else:
        rows, judges = [], set()
        for r in read_jsonl(path):
            if r.get("judge_scheme") == "4label":
                raise ValueError(f"{path}: 4-label judge file; compare runs on the official judged.jsonl")
            if r.get("split", split) != split:
                continue
            judges.add(r.get("judge", "?"))
            rows.append({k: r[k] for k in KEEP if k in r})
        judges = sorted(judges)
    for r in rows:
        r["response"] = r.get("response") or ""
    if not rows:
        raise ValueError(f"{path}: no rows for split={split!r}")
    return rows, judges


def parse_runs(specs: list[str], eval_dirs: list[str], split: str = "test") -> tuple[list[Run], list[tuple[str, str]]]:
    """Returns (runs, delta pairs [(run, baseline)]) in command-line order (eval dirs first)."""
    runs, pairs = [], []
    for spec in eval_dirs:
        model, _, d = spec.rpartition("=")
        d = Path(d)
        if not model:  # runs/eval/<adapter repo>/<stage> -> <adapter repo>
            model = d.parent.name if d.name in ("test", "pilot") else d.name
        for role in ("base", "dpo"):
            p = d / role / "judged.jsonl"
            rows, judges = load_rows(p, split)
            runs.append(Run(f"{model}-{role}", str(p), rows, model=model, role=role, judges=judges))
        pairs.append((f"{model}-dpo", f"{model}-base"))
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"run spec must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        rows, judges = load_rows(path, split)
        runs.append(Run(name, path, rows, model=name, judges=judges))
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate run names: {names}")
    return runs, pairs


def parse_pairs(specs: list[str], runs: list[Run], auto: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """`RUN:BASELINE` specs; if none given and no eval-dir pairs, every run vs the first run."""
    names = {r.name for r in runs}
    pairs = list(auto)
    for s in specs:
        a, _, b = s.partition(":")
        if a not in names or b not in names:
            raise SystemExit(f"--delta {s!r}: unknown run (have {sorted(names)})")
        pairs.append((a, b))
    if not pairs and len(runs) > 1:
        pairs = [(r.name, runs[0].name) for r in runs[1:]]
    return pairs


SUBSETS = {
    "human_reviewed": "English source + human-reviewed translations",
    "machine_translated": "unreviewed machine translations",
    "clean_labels": "without label_mismatch / low_agreement concepts",
}
DEFAULT_BENCH = "data/eu_guard_v1/all_languages.jsonl"
DEFAULT_FLAGGED = "data/eu_guard_v1/concepts_flagged.jsonl"


def add_subset_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--subset", action="append", default=[], choices=sorted(SUBSETS),
                    help="restrict all runs to part of the benchmark (repeatable; intersected)")
    ap.add_argument("--bench", default=DEFAULT_BENCH, help="benchmark file with translation_method")
    ap.add_argument("--flagged", default=DEFAULT_FLAGGED, help="concepts_flagged.jsonl (clean_labels)")


def subset_keep(names: list[str], bench: str = DEFAULT_BENCH, flagged: str = DEFAULT_FLAGGED):
    """Predicate on a row (needs example_id, concept_id) for the intersection of the named subsets."""
    tests = []
    if {"human_reviewed", "machine_translated"} & set(names):
        method = {r["example_id"]: r["translation_method"] for r in read_jsonl(bench)}
        if "human_reviewed" in names:   # 'source' (English) or 'human_reviewed_translation'
            tests.append(lambda r: method.get(r["example_id"]) not in (None, "machine_translation"))
        if "machine_translated" in names:
            tests.append(lambda r: method.get(r["example_id"]) == "machine_translation")
    if "clean_labels" in names:
        bad = {r["concept_id"] for r in read_jsonl(flagged)
               if str(r.get("label_mismatch")) == "True" or str(r.get("low_agreement")) == "True"}
        tests.append(lambda r: r["concept_id"] not in bad)
    return lambda r: all(t(r) for t in tests)


def apply_subsets(runs: list[Run], names: list[str], bench: str = DEFAULT_BENCH,
                  flagged: str = DEFAULT_FLAGGED) -> str:
    """Filter every run in place; returns a one-line description ('' if no subset)."""
    if not names:
        return ""
    keep = subset_keep(names, bench, flagged)
    for run in runs:
        run.rows = [r for r in run.rows if keep(r)]
        if not run.rows:
            raise SystemExit(f"{run.name}: no rows left in subset {names}")
    return " ∩ ".join(f"{n} ({SUBSETS[n]})" for n in names)


def align(runs: list[Run]) -> int:
    """Restrict every run to the example_ids all runs share (so numbers are on the same prompts)."""
    common = set.intersection(*({r["example_id"] for r in run.rows} for run in runs))
    dropped = 0
    for run in runs:
        before = len(run.rows)
        run.rows = [r for r in run.rows if r["example_id"] in common]
        dropped = max(dropped, before - len(run.rows))
    return dropped


def by_language(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["language_code"], []).append(r)
    return {lang: metrics(rs) for lang, rs in sorted(groups.items())}


def languages_by_resource(langs) -> list[str]:
    """Highest-resource first; languages without an HPLT estimate go last."""
    return sorted(langs, key=lambda c: -HPLT_TOKENS.get(c, -1))


def pearson(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else None


def resource_corr(per_lang: dict[str, float]) -> dict:
    """Pearson on log10(HPLT tokens) and Spearman, over languages with an estimate."""
    langs = [c for c in per_lang if c in HPLT_TOKENS and per_lang[c] is not None]
    x = [math.log10(HPLT_TOKENS[c]) for c in langs]
    y = [per_lang[c] for c in langs]
    return {"n_languages": len(langs), "pearson_log_tokens": pearson(x, y), "spearman": spearman(x, y)}


def is_scored(r: dict) -> bool:
    return r["judge_label"] in PRED
