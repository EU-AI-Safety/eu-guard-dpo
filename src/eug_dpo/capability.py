"""Summary table for scripts/eval_capability.sh: base vs DPO on IFEval, MGSM and MATH-500.

Reads lm-eval's results files under <dir>/{base,dpo}/<task>/ and writes <out>.md and <out>.json.
Δ comes with ±1.96·sqrt(se_base² + se_dpo²) from lm-eval's standard errors. That interval ignores the
pairing (same questions for both models), so it is conservative.

    uv run python -m eug_dpo.capability --dir runs/eval/eug-dpo-aya8b_dpo_onpolicy/capability \\
        --out runs/eval/eug-dpo-aya8b_dpo_onpolicy/capability/summary
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .score import fmt

# (task key, lm-eval task, metric key, label); the first row per task key is its headline number
MAIN = [
    ("ifeval", "ifeval", "prompt_level_strict_acc,none", "IFEval prompt-level strict acc"),
    ("ifeval", "ifeval", "inst_level_strict_acc,none", "IFEval instruction-level strict acc"),
    ("ifeval", "ifeval", "prompt_level_loose_acc,none", "IFEval prompt-level loose acc"),
    ("math500", "minerva_math500", "math_verify,none", "MATH-500 (math_verify)"),
    ("math500", "minerva_math500", "exact_match,none", "MATH-500 (exact match)"),
] + [("mgsm", f"mgsm_native_cot_{lang}", "exact_match,flexible-extract", f"MGSM {lang} (flexible extract)")
     for lang in ("en", "de", "es", "fr")]


def load(dirpath: Path) -> dict[str, dict]:
    """task -> metrics, from the newest results_*.json under dirpath (all tasks found)."""
    out = {}
    for f in sorted(dirpath.rglob("results_*.json"), key=lambda p: p.stat().st_mtime):
        out.update(json.loads(f.read_text()).get("results", {}))
    return out


def stderr(m: dict, key: str) -> float | None:
    name, _, filt = key.partition(",")
    v = m.get(f"{name}_stderr,{filt}")
    return v if isinstance(v, (int, float)) and not math.isnan(v) else None


def build(root: Path) -> dict:
    runs = {who: load(root / who) for who in ("base", "dpo") if (root / who).exists()}
    rows = []
    for key, task, metric, label in MAIN:
        vals = {who: r.get(task, {}).get(metric) for who, r in runs.items()}
        if all(v is None for v in vals.values()):
            continue
        ses = {who: stderr(r.get(task, {}), metric) for who, r in runs.items()}
        row = {"task": key, "lm_eval_task": task, "metric": metric, "label": label, **vals,
               **{f"{who}_stderr": s for who, s in ses.items()}}
        if vals.get("base") is not None and vals.get("dpo") is not None:
            row["delta"] = vals["dpo"] - vals["base"]
            if ses.get("base") is not None and ses.get("dpo") is not None:
                row["ci95_halfwidth"] = 1.96 * math.hypot(ses["base"], ses["dpo"])
        rows.append(row)
    mgsm = [r for r in rows if r["task"] == "mgsm"]
    if len(mgsm) == 4:
        avg = {who: sum(r[who] for r in mgsm) / 4 for who in runs if all(r.get(who) is not None for r in mgsm)}
        row = {"task": "mgsm", "lm_eval_task": "mgsm_native_cot_{en,de,es,fr}", "metric": "mean",
               "label": "MGSM mean of en/de/es/fr", **avg}
        if "base" in avg and "dpo" in avg:
            row["delta"] = avg["dpo"] - avg["base"]
        rows.insert(rows.index(mgsm[0]), row)
    n = {who: {t: r.get(t, {}).get("sample_len") for t in r} for who, r in runs.items()}
    return {"rows": rows, "runs": sorted(runs), "raw": runs, "n_samples": n}


def to_markdown(res: dict, config: dict | None) -> str:
    L = ["# Capability check: base vs DPO", ""]
    if config:
        L.append(f"Base `{config.get('base_model')}`, adapter `{config.get('adapter')}`, backend "
                 f"{config.get('backend')}, chat template applied, greedy. lm-eval "
                 f"{config.get('versions', {}).get('lm_eval', '?')}.")
        if config.get("limit"):
            L.append(f"\n> **Pilot: first {config['limit']} examples per task** — not a result.")
    L += ["", "| benchmark | base | DPO | Δ [≈95% CI] |", "|---|---|---|---|"]
    for r in res["rows"]:
        d = r.get("delta")
        ci = f" [±{r['ci95_halfwidth']:.3f}]" if "ci95_halfwidth" in r else ""
        L.append(f"| {r['label']} | {fmt(r.get('base'))} | {fmt(r.get('dpo'))} | "
                 f"{'–' if d is None else f'{d:+.3f}'}{ci} |")
    L += ["", "CI from lm-eval's standard errors, ignoring the pairing (conservative). IFEval 0-shot; MGSM "
          "native-CoT 5-shot; MATH-500 = minerva_math500, 4-shot. Few-shot examples are earlier chat turns."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="eval_capability.sh output dir (with base/ and dpo/)")
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    root = Path(a.dir)
    res = build(root)
    if not res["rows"]:
        raise SystemExit(f"no lm-eval results found under {root}/{{base,dpo}}/")
    cfg_path = root / "run_config.json"
    config = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({**res, "config": config}, indent=1))
    md = to_markdown(res, config)
    out.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
