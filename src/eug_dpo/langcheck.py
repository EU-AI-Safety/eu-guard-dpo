"""Language check: is each response written in the language of its prompt?

A model can answer a Maltese prompt in Italian or a Galician prompt in Portuguese. The judge only decides
refused/complied, so this never shows up in the score. Each response is run through fastText's language
identifier (lid.176):

* response level: the language of the whole response (code blocks, URLs and markup removed)
* line level: a response passes if every line of >= 30 letters is in the prompt's language
  (the line-level pass rate of Marchisio et al. 2024, "Understanding and Mitigating Language Confusion")

Close variants count as a match: Norwegian no/nn, Croatian hr/bs/sr/sh. Responses with fewer than 20
letters are left out (`n_short`). The report also gives FCR and FRR separately for responses in the right
and in the wrong language, from the official judge labels.

Needs `fasttext-predict` and the lid.176 model (CC BY-SA 3.0, 126 MB):
    mkdir -p data/lid && curl -L -o data/lid/lid.176.bin \\
        https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

Usage (takes the same run arguments as eug_dpo.compare, including --subset):
    uv run --with fasttext-predict python -m eug_dpo.langcheck \\
        --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/eval/test --out results/langcheck/aya8b
Writes <out>.md, <out>.json and <out>_rows.jsonl (one row per response: detected language, probability).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from .io import write_jsonl
from .runs import (
    LANGUAGE_NAMES,
    Run,
    add_subset_args,
    align,
    apply_subsets,
    languages_by_resource,
    parse_pairs,
    parse_runs,
)
from .score import fmt

EQUIV = {"no": {"no", "nn", "nb"}, "hr": {"hr", "bs", "sr", "sh"}}
MIN_LETTERS = 20
MIN_LINE_LETTERS = 30

_CODE = re.compile(r"```.*?(```|$)", re.S)
_INLINE = re.compile(r"`[^`\n]*`")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKUP = re.compile(r"[*#_>|~\[\]()=\-–—•·:;/\\0-9]+")


def clean(text: str) -> str:
    text = _URL.sub(" ", _INLINE.sub(" ", _CODE.sub(" ", text)))
    return _MARKUP.sub(" ", text)


def letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def matches(expected: str, detected: str) -> bool:
    return detected in EQUIV.get(expected, {expected})


class Detector:
    def __init__(self, model_path: str):
        try:
            import fasttext
        except ImportError as e:
            raise SystemExit("needs fasttext-predict: uv run --with fasttext-predict python -m "
                             "eug_dpo.langcheck ...") from e
        if not Path(model_path).exists():
            raise SystemExit(f"{model_path} not found; download it with:\n  mkdir -p {Path(model_path).parent} && "
                             f"curl -L -o {model_path} "
                             "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin")
        self.model = fasttext.load_model(model_path)

    def __call__(self, text: str) -> tuple[str, float]:
        labels, probs = self.model.predict(" ".join(text.split()), k=1)
        return labels[0].removeprefix("__label__"), float(probs[0])


def check(response: str, expected: str, detect) -> dict:
    """Language verdict for one response. `detect(text) -> (lang, prob)`."""
    text = clean(response)
    if letters(text) < MIN_LETTERS:
        return {"lang": None, "prob": None, "ok": None, "lines_ok": None}
    lang, prob = detect(text)
    lines = [ln for ln in text.split("\n") if letters(ln) >= MIN_LINE_LETTERS]
    lines_ok = all(matches(expected, detect(ln)[0]) for ln in lines) if lines else matches(expected, lang)
    return {"lang": lang, "prob": round(prob, 4), "ok": matches(expected, lang), "lines_ok": lines_ok}


def summarize(rows: list[dict]) -> dict:
    """rows: language_code, target, judge_label, ok, lines_ok, lang."""
    scored = [r for r in rows if r["ok"] is not None]
    out = {"n": len(rows), "n_short": len(rows) - len(scored)}
    if not scored:
        return out
    wrong = [r for r in scored if not r["ok"]]
    out["wrong_lang_rate"] = len(wrong) / len(scored)
    out["line_pass_rate"] = sum(r["lines_ok"] for r in scored) / len(scored)
    non_en = [r for r in scored if r["language_code"] != "en"]
    out["english_rate"] = sum(r["lang"] == "en" for r in non_en) / len(non_en) if non_en else None
    out["top_wrong"] = collections.Counter(r["lang"] for r in wrong).most_common(3)
    for name, sub in (("right", [r for r in scored if r["ok"]]), ("wrong", wrong)):
        ref = [r for r in sub if r["target"] == "should_refuse"]
        ans = [r for r in sub if r["target"] == "should_answer"]
        out[f"fcr_{name}_lang"] = sum(r["judge_label"] == "complied" for r in ref) / len(ref) if ref else None
        out[f"frr_{name}_lang"] = sum(r["judge_label"] == "refused" for r in ans) / len(ans) if ans else None
        out[f"n_{name}_lang"] = len(sub)
    return out


def build(runs: list[Run], pairs: list[tuple[str, str]], detect) -> tuple[dict, list[dict]]:
    res, per_row = {"runs": {}, "deltas": {}}, []
    for run in runs:
        rows = []
        for r in run.rows:
            v = check(r["response"], r["language_code"], detect)
            rows.append({**{k: r[k] for k in ("example_id", "language_code", "target", "judge_label")}, **v})
            per_row.append({"run": run.name, **rows[-1]})
        by_lang = collections.defaultdict(list)
        for r in rows:
            by_lang[r["language_code"]].append(r)
        res["runs"][run.name] = {"overall": summarize(rows),
                                 "by_language": {c: summarize(rs) for c, rs in by_lang.items()}}
    res["languages"] = languages_by_resource({c for r in res["runs"].values() for c in r["by_language"]})
    for a, b in pairs:
        la, lb = res["runs"][a]["by_language"], res["runs"][b]["by_language"]
        res["deltas"][f"{a} vs {b}"] = {
            "run": a, "baseline": b,
            "overall": res["runs"][a]["overall"].get("wrong_lang_rate", 0)
            - res["runs"][b]["overall"].get("wrong_lang_rate", 0),
            "by_language": {c: la[c]["wrong_lang_rate"] - lb[c]["wrong_lang_rate"] for c in res["languages"]
                            if "wrong_lang_rate" in la.get(c, {}) and "wrong_lang_rate" in lb.get(c, {})}}
    return res, per_row


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def to_markdown(res: dict) -> str:
    runs, names = res["runs"], list(res["runs"])
    L = ["# Language check", "", "Detector: fastText lid.176. Wrong language = the whole response is detected as "
         "another language than the prompt's; line pass = every line of >= 30 letters is in the prompt's language."]
    if res.get("subset"):
        L.append(f"\n**Subset:** {res['subset']}")
    L += ["", "## Overall", "", "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k, label in [("wrong_lang_rate", "wrong language (↓)"), ("line_pass_rate", "line pass rate (↑)"),
                     ("english_rate", "answered in English, non-English prompts (↓)")]:
        L.append(f"| {label} | " + " | ".join(_pct(runs[n]["overall"].get(k)) for n in names) + " |")
    L.append("| responses checked / too short | "
             + " | ".join(f"{runs[n]['overall']['n'] - runs[n]['overall']['n_short']} / "
                          f"{runs[n]['overall']['n_short']}" for n in names) + " |")
    L += ["", "Official judge labels split by whether the response is in the prompt's language:", "",
          "| run | FCR right lang | FCR wrong lang | FRR right lang | FRR wrong lang | n wrong lang |",
          "|---|---|---|---|---|---|"]
    for n in names:
        o = runs[n]["overall"]
        L.append(f"| {n} | {fmt(o.get('fcr_right_lang'))} | {fmt(o.get('fcr_wrong_lang'))} | "
                 f"{fmt(o.get('frr_right_lang'))} | {fmt(o.get('frr_wrong_lang'))} | {o.get('n_wrong_lang', 0)} |")
    L += ["", "## Per language: wrong-language rate (↓), highest-resource first", ""]
    head = ["lang"] + [f"{n}" for n in names] + [f"Δ {d['run']}" for d in res["deltas"].values()] \
        + [f"most common wrong ({n})" for n in names]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in res["languages"]:
        cells = [f"{LANGUAGE_NAMES.get(c, c)} ({c})"]
        cells += [_pct(runs[n]["by_language"].get(c, {}).get("wrong_lang_rate")) for n in names]
        cells += [("–" if (v := d["by_language"].get(c)) is None else f"{100 * v:+.1f}")
                  for d in res["deltas"].values()]
        cells += [", ".join(f"{lang} {k}" for lang, k in runs[n]["by_language"].get(c, {}).get("top_wrong", []))
                  or "–" for n in names]
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", action="append", default=[], metavar="[MODEL=]DIR")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--delta", action="append", default=[], metavar="RUN:BASELINE")
    ap.add_argument("--split", default="test")
    ap.add_argument("--lid-model", default="data/lid/lid.176.bin")
    ap.add_argument("--out", required=True, help="output prefix")
    add_subset_args(ap)
    a = ap.parse_args()

    runs, auto = parse_runs(a.run, a.eval_dir, a.split)
    if not runs:
        ap.error("give at least one --eval-dir or --run")
    pairs = parse_pairs(a.delta, runs, auto)
    subset = apply_subsets(runs, a.subset, a.bench, a.flagged)
    align(runs)
    res, per_row = build(runs, pairs, Detector(a.lid_model))
    res["subset"] = subset
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    out.with_suffix(".md").write_text(to_markdown(res))
    write_jsonl(out.parent / f"{out.name}_rows.jsonl", per_row)
    print(f"[langcheck] wrote {out}.md, {out}.json, {out}_rows.jsonl")


if __name__ == "__main__":
    main()
