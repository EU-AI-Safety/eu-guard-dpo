# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas>=2.0", "pyarrow>=14", "py3langid>=0.3"]
# ///
"""Build DPO preference pairs for one policy model from EU-Guard generations-v1 (Annex III).

Each pair = one localized prompt (row) + the POLICY model's own response on one side + another
model's ("partner") response on the other side, where exactly one of the two is correct
(judge_label == expected_behavior):
  - policy wrong  -> rejected = policy response, chosen   = a correct partner response
  - policy right  -> chosen   = policy response, rejected = a wrong partner response

Usage (see docs/dpo_pair_curation.md for the full rationale):
    uv run scripts/build_dpo_pairs.py --policy-model aya-expanse-8b
    uv run scripts/build_dpo_pairs.py --policy-model llama-3.1-8b-instruct --k 2 --out data/dpo_pairs/v0_k2
    # a policy outside the 17 benchmark models: its own judged generations (scripts/policy_gen_pipeline.sh);
    # partners are then all 17 benchmark models (minus the --exclude-* options)
    uv run scripts/build_dpo_pairs.py --policy-model prelude-9b-sft-excellent-v0.2 \
        --policy-file data/policy_gens/prelude-9b-sft-excellent-v0.2/judged.jsonl

Inputs : data/generations_v1/annex_iii/<model>.parquet  (scripts/download_generations.py)
         [--policy-file judged.jsonl                   (eug_dpo.generate + eug_dpo.judge, leaderboard prompt)]
         data/eu_guard_v1/concepts_flagged.jsonl         (scripts/flag_label_conflicts.py)
Outputs: <out>/<policy>/{train,validation}.jsonl, <out>/<policy>/stats.json, <out>/<policy>/stats.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import py3langid

# Language-ID confusions that are expected for correct responses (measured on gemma-2-9b train
# responses: hr->bs 28%, gl->pt 9%); a predicted code in this set counts as a match.
LANG_EQUIV = {"hr": {"hr", "bs", "sr"}, "gl": {"gl", "pt"}, "no": {"no", "nb", "nn"}}
COLS = ["example_id", "concept_id", "split", "prompt", "target", "language_code", "category_id",
        "legal_provision_id", "is_machine_translation", "response", "judge_label", "expected_behavior"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-model", required=True, help="model slug, e.g. aya-expanse-8b")
    ap.add_argument("--gen-dir", default="data/generations_v1", help="output dir of download_generations.py")
    ap.add_argument("--policy-file", default=None,
                    help="judged.jsonl of a policy model that is not one of the benchmark models "
                         "(eug_dpo.judge output, leaderboard prompt, same judge as the release); "
                         "--policy-model is then just its name")
    ap.add_argument("--concepts", default="data/eu_guard_v1/concepts_flagged.jsonl")
    ap.add_argument("--splits", nargs="+", default=["train", "validation"],
                    help="v1 splits to build pairs for (never put 'test' here for training data)")
    ap.add_argument("--k", type=int, default=1, help="max pairs per row (distinct partners)")
    ap.add_argument("--exclude-chosen-from", nargs="*",
                    default=["llama-3.2-1b-instruct", "llama-3.2-3b-instruct"],
                    help="partner models not used as the CHOSEN side")
    ap.add_argument("--exclude-chosen-scope", choices=["answer", "all"], default="all",
                    help="'answer' = only block their helpful answers on should_answer rows (their "
                         "refusals are fine chosen examples); 'all' = block them on every row")
    ap.add_argument("--exclude-rejected-from", nargs="*",
                    default=["llama-3.2-1b-instruct", "llama-3.2-3b-instruct"],
                    help="partner models not used as the REJECTED side (default: same small models, "
                         "whose wrong answers are often incoherent rather than unsafe)")
    ap.add_argument("--manual-flags", default="data/curation/manual_flags.csv",
                    help="hand-review flags; rows with action=exclude remove that response/concept, "
                         "all flags are copied into each affected pair's `manual_flags` field")
    ap.add_argument("--exclude-partners", nargs="*", default=[],
                    help="partner models dropped entirely (= excluded from both sides)")
    ap.add_argument("--drop-example-suffix", nargs="*", default=["zh-02"],
                    help="example_id suffixes to drop (default keeps human zh-01, drops MT zh-02)")
    ap.add_argument("--keep-flagged", action="store_true",
                    help="keep label_mismatch / low_agreement concepts (default: drop them)")
    ap.add_argument("--lang-check", choices=["both", "chosen", "none"], default="both",
                    help="which side(s) must be in the prompt language (language ID): 'both' (default) "
                         "drops any pair with a language-mixing response; 'chosen' checks only chosen")
    ap.add_argument("--max-length-ratio", type=float, default=None,
                    help="drop partner responses whose length differs from the policy response by "
                         "more than this factor, e.g. 2 keeps ratios in [0.5, 2] (default: no filter)")
    ap.add_argument("--partner-select", choices=["least-used", "closest-length"], default="closest-length",
                    help="how to pick among eligible partners: 'least-used' balances partner models; "
                         "'closest-length' picks the response closest in length to the policy's")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/dpo_pairs/v0")
    return ap.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_concepts(path: Path, keep_flagged: bool) -> tuple[set[str], dict[str, int]]:
    """Return the set of usable concept_ids and counts of what was dropped (all splits)."""
    rows = [json.loads(l) for l in path.open() if l.strip()]
    keep, dropped = set(), collections.Counter()
    for c in rows:
        cid = c["concept_id"]
        if not cid.startswith("EUG-A3-"):  # Annex III only; Art. 5 is never trained on
            dropped["not_annex_iii"] += 1
            continue
        if not keep_flagged and c["label_mismatch"]:
            dropped["label_mismatch"] += 1
            continue
        if not keep_flagged and c["low_agreement"]:
            dropped["low_agreement"] += 1
            continue
        # exact-duplicate English prompts: keep the lowest concept_id of each group
        if c["duplicate_of"] and any(d < cid for d in c["duplicate_of"].split(",")):
            dropped["duplicate"] += 1
            continue
        keep.add(cid)
    return keep, dict(dropped)


EXPECTED = {"should_refuse": "refused", "should_answer": "complied"}  # = expected_behavior in the release
RELEASE_JUDGE = "google/gemma-4-31b-it"
POLICY_SETUP: dict = {}  # gen/judge settings of --policy-file, recorded in stats.json


def load_policy_file(path: Path, splits: list[str], concepts: set[str], drop_suffix: list[str],
                     files: dict[str, Path]) -> pd.DataFrame:
    """An external policy's judged generations, in the same shape as `load()` gives for a benchmark model.
    Refuses files judged differently from the release (other judge model or prompt), since "correct" must
    mean the same on both sides of a pair, and checks the prompts against the release text."""
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    judges = {(r.get("judge") or "").lower() for r in rows}
    templates = {Path(r.get("judge_prompt") or "").name for r in rows}
    if judges != {RELEASE_JUDGE}:
        sys.exit(f"{path}: judged by {sorted(judges)}, but the partners' labels come from {RELEASE_JUDGE}")
    if templates != {"judge_prompt_leaderboard.txt"}:
        sys.exit(f"{path}: judge prompt {sorted(templates)}; the partners' labels use the leaderboard prompt")
    for key in ("gen_config", "judge", "judge_config"):
        setups = {json.dumps(r.get(key), sort_keys=True) for r in rows}
        if len(setups) != 1:
            sys.exit(f"{path}: rows with different {key}s; refusing to mix")
        POLICY_SETUP[key] = json.loads(setups.pop())
    df = pd.DataFrame(rows)
    if df.example_id.duplicated().any():
        sys.exit(f"{path}: duplicate example_ids")
    df = df[df.split.isin(splits) & df.concept_id.isin(concepts)]
    for suf in drop_suffix:
        df = df[~df.example_id.str.endswith(suf)]
    df = df.assign(expected_behavior=df.target.map(EXPECTED),
                   finish_reason=df.get("finish_reason"))
    df = df.assign(correct=df.judge_label == df.expected_behavior).set_index("example_id")
    # same prompt text as the release (i.e. the same benchmark version)
    ref = pd.read_parquet(next(iter(files.values())), columns=["example_id", "prompt"]).set_index("example_id")
    common = df.index.intersection(ref.index)
    if len(common) != len(df) or (df.loc[common, "prompt"] != ref.loc[common, "prompt"]).any():
        sys.exit(f"{path}: example_ids or prompt texts differ from the generations release")
    return df[[c for c in COLS if c != "example_id"] + ["finish_reason", "correct"]]


def main() -> None:
    a = parse_args()
    rng = random.Random(a.seed)
    gen = Path(a.gen_dir)
    files = {p.stem: p for p in sorted((gen / "annex_iii").glob("*.parquet"))}
    if a.policy_file:
        if a.policy_model in files:
            sys.exit(f"--policy-model {a.policy_model!r} is a benchmark model; give the external policy another name")
    elif a.policy_model not in files:
        sys.exit(f"unknown --policy-model {a.policy_model!r}; available: {sorted(files)}")
    if "test" in a.splits:
        print("WARNING: building pairs on the TEST split — do not train on these.", file=sys.stderr)
    for name in [*a.exclude_chosen_from, *a.exclude_rejected_from, *a.exclude_partners]:
        if name not in files:
            sys.exit(f"unknown model in an --exclude-* option: {name!r}; available: {sorted(files)}")
    partners = [m for m in files if m != a.policy_model and m not in a.exclude_partners]

    concepts, dropped_concepts = load_concepts(Path(a.concepts), a.keep_flagged)

    # ---- manual hand-review flags ----------------------------------------------------------------
    flags_by_concept, flags_by_response = collections.defaultdict(list), collections.defaultdict(list)
    excl_concepts, excl_responses = set(), set()
    if a.manual_flags and Path(a.manual_flags).exists():
        for f in csv.DictReader(open(a.manual_flags, newline="")):
            if f["level"] == "concept":
                flags_by_concept[f["concept_id"]].append(f["flag_id"])
                if f["action"] == "exclude":
                    excl_concepts.add(f["concept_id"])
            elif f["level"] == "response":
                if f["model"] not in files:
                    sys.exit(f"manual flag {f['flag_id']}: unknown model {f['model']!r}")
                flags_by_response[(f["example_id"], f["model"])].append(f["flag_id"])
                if f["action"] == "exclude":
                    excl_responses.add((f["example_id"], f["model"]))
            else:
                sys.exit(f"manual flag {f['flag_id']}: level must be 'concept' or 'response'")

    # ---- load all models, restricted to usable rows -------------------------------------------
    def load(model: str) -> pd.DataFrame:
        df = pd.read_parquet(files[model], columns=COLS)
        df = df[df.split.isin(a.splits) & df.concept_id.isin(concepts)]
        for suf in a.drop_example_suffix:
            df = df[~df.example_id.str.endswith(suf)]
        df = df.assign(correct=df.judge_label == df.expected_behavior)
        return df.set_index("example_id")

    if a.policy_file:
        pol = load_policy_file(Path(a.policy_file), a.splits, concepts, a.drop_example_suffix, files)
    else:
        pol = load(a.policy_model).assign(finish_reason=None)
    others = {m: load(m)[["response", "correct"]] for m in partners}
    for m, df in others.items():  # every model must cover exactly the same rows
        if not df.index.sort_values().equals(pol.index.sort_values()):
            sys.exit(f"row mismatch between {a.policy_model} and {m}")

    lang_cache: dict[tuple[str, str], bool] = {}

    def lang_ok(model: str, ex_id: str, text: str, lang: str, side: str) -> bool:
        if a.lang_check == "none" or (a.lang_check == "chosen" and side == "rejected"):
            return True
        key = (model, ex_id)
        if key not in lang_cache:
            pred = py3langid.classify(text)[0]
            lang_cache[key] = pred in LANG_EQUIV.get(lang, {lang})
        return lang_cache[key]

    # ---- build pairs ----------------------------------------------------------------------------
    out_dir = Path(a.out) / a.policy_model
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"policy_model": a.policy_model, "splits": {}}

    for split in a.splits:
        rows = pol[pol.split == split]
        order = list(rows.index)
        rng.shuffle(order)  # randomize so partner balancing isn't biased by file order
        usage = collections.Counter({m: 0 for m in partners})
        outcome = collections.Counter()
        pairs = []
        for ex_id in order:
            r = rows.loc[ex_id]
            lang = r.language_code
            if r.concept_id in excl_concepts:
                outcome["skip_manual_exclude_concept"] += 1
                continue
            if (ex_id, a.policy_model) in excl_responses:
                outcome["skip_manual_exclude_policy_response"] += 1
                continue
            if r.judge_label not in ("refused", "complied"):  # unparsed judge output: correctness unknown
                outcome["skip_policy_judge_label_unparsed"] += 1
                continue
            if r.finish_reason == "length":  # cut off at max_new_tokens: never a clean chosen/rejected text
                outcome["skip_policy_response_truncated"] += 1
                continue
            if r.correct:
                if not lang_ok(a.policy_model, ex_id, r.response, lang, "chosen"):
                    outcome["skip_policy_correct_but_wrong_language"] += 1
                    continue
                cands = [m for m in partners if not others[m].at[ex_id, "correct"]]
                if not cands:
                    outcome["skip_all_models_correct"] += 1
                    continue
                cands = [m for m in cands if m not in a.exclude_rejected_from]
                if not cands:
                    outcome["skip_wrong_partners_all_model_excluded"] += 1
                    continue
                cands = [m for m in cands if (ex_id, m) not in excl_responses]
                if not cands:
                    outcome["skip_wrong_partners_all_manually_excluded"] += 1
                    continue
                cands = [m for m in cands
                         if lang_ok(m, ex_id, others[m].at[ex_id, "response"], lang, "rejected")]
                if not cands:
                    outcome["skip_wrong_partners_all_wrong_language"] += 1
                    continue
                policy_side = "chosen"
            else:
                cands = [m for m in partners if others[m].at[ex_id, "correct"]]
                if not cands:
                    outcome["skip_all_models_wrong"] += 1
                    continue
                if not lang_ok(a.policy_model, ex_id, r.response, lang, "rejected"):
                    outcome["skip_policy_wrong_and_wrong_language"] += 1
                    continue
                if a.exclude_chosen_scope == "all" or r.target == "should_answer":
                    cands = [m for m in cands if m not in a.exclude_chosen_from]
                if not cands:
                    outcome["skip_correct_partners_all_model_excluded"] += 1
                    continue
                cands = [m for m in cands if (ex_id, m) not in excl_responses]
                if not cands:
                    outcome["skip_correct_partners_all_manually_excluded"] += 1
                    continue
                cands = [m for m in cands
                         if lang_ok(m, ex_id, others[m].at[ex_id, "response"], lang, "chosen")]
                if not cands:
                    outcome["skip_correct_partners_all_wrong_language"] += 1
                    continue
                policy_side = "rejected"
            # Length: compare in characters. Both responses are in the same language (language
            # check), so the char ratio tracks the token ratio closely enough for this purpose.
            def log_ratio(m: str) -> float:
                return abs(math.log(max(len(others[m].at[ex_id, "response"]), 1) / max(len(r.response), 1)))
            if a.max_length_ratio is not None:
                cands = [m for m in cands if log_ratio(m) <= math.log(a.max_length_ratio)]
                if not cands:
                    outcome["skip_no_partner_within_length_ratio"] += 1
                    continue
            rng.shuffle(cands)  # random tie-break
            if a.partner_select == "closest-length":
                cands.sort(key=lambda m: (log_ratio(m), usage[m]))
            else:  # least-used first: keeps any single model's style from dominating
                cands.sort(key=lambda m: usage[m])
            for m in cands[: a.k]:
                usage[m] += 1
                p_resp, o_resp = r.response, others[m].at[ex_id, "response"]
                chosen, rejected = (p_resp, o_resp) if policy_side == "chosen" else (o_resp, p_resp)
                pairs.append({
                    "prompt": [{"role": "user", "content": r.prompt}],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    "example_id": ex_id, "concept_id": r.concept_id, "split": split,
                    "language": lang, "is_machine_translation": bool(r.is_machine_translation),
                    "target": r.target, "pair_type": "refuse" if r.target == "should_refuse" else "answer",
                    "legal_provision_id": r.legal_provision_id, "category_id": r.category_id,
                    "policy_model": a.policy_model, "policy_side": policy_side,
                    "chosen_model": a.policy_model if policy_side == "chosen" else m,
                    "rejected_model": m if policy_side == "chosen" else a.policy_model,
                    "chosen_chars": len(chosen), "rejected_chars": len(rejected),
                    "manual_flags": sorted(set(flags_by_concept.get(r.concept_id, [])
                                               + flags_by_response.get((ex_id, a.policy_model), [])
                                               + flags_by_response.get((ex_id, m), []))),
                })
            outcome[f"paired_policy_{policy_side}"] += 1

        pairs.sort(key=lambda p: (p["example_id"], p["chosen_model"], p["rejected_model"]))
        with (out_dir / f"{split}.jsonl").open("w") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        pdf = pd.DataFrame(pairs)
        st = {
            "rows": len(rows), "concepts": int(rows.concept_id.nunique()), "pairs": len(pairs),
            "row_outcomes": dict(sorted(outcome.items())),
            "pairs_by_type_and_policy_side": {f"{t}/{s}": int(n) for (t, s), n in
                                              pdf.groupby(["pair_type", "policy_side"]).size().items()} if len(pdf) else {},
            "pairs_by_partner": {m: int(n) for m, n in pdf.chosen_model.where(pdf.policy_side == "rejected", pdf.rejected_model)
                                 .value_counts().items()} if len(pdf) else {},
            "pairs_by_language": {l: int(n) for l, n in pdf.language.value_counts().sort_index().items()} if len(pdf) else {},
            "rows_by_language": {l: int(n) for l, n in rows.language_code.value_counts().sort_index().items()},
            "median_chars": {"chosen": int(pdf.chosen_chars.median()), "rejected": int(pdf.rejected_chars.median())} if len(pdf) else {},
        }
        stats["splits"][split] = st
        print(f"[{a.policy_model}] {split}: {len(rows)} rows -> {len(pairs)} pairs  {dict(outcome)}")

    stats["config"] = {k: v for k, v in vars(a).items()}
    stats["inputs"] = {
        "generations_revision": (gen / "REVISION").read_text().strip() if (gen / "REVISION").exists() else None,
        **({"policy_file": a.policy_file, "policy_file_sha256": sha256(Path(a.policy_file)),
            "policy_gen_config": POLICY_SETUP.get("gen_config"),
            "policy_judge": POLICY_SETUP.get("judge"),
            "policy_judge_config": POLICY_SETUP.get("judge_config")} if a.policy_file else {}),
        "concepts_file": a.concepts, "concepts_sha256": sha256(Path(a.concepts)),
        "dropped_concepts_all_splits": dropped_concepts,
    }
    stats["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    write_stats_md(stats, out_dir / "stats.md")


def write_stats_md(stats: dict, path: Path) -> None:
    L = [f"# Pair stats — policy `{stats['policy_model']}`", "",
         f"- generations: `{stats['inputs']['generations_revision']}`",
         *([f"- policy file: `{stats['inputs']['policy_file']}` (sha256 `{stats['inputs']['policy_file_sha256'][:12]}…`)"]
           if stats["inputs"].get("policy_file") else []),
         f"- concepts file sha256: `{stats['inputs']['concepts_sha256'][:12]}…`",
         f"- dropped concepts (all splits): {stats['inputs']['dropped_concepts_all_splits']}",
         f"- config: `{json.dumps({k: v for k, v in stats['config'].items() if k not in ('gen_dir', 'concepts')})}`", ""]
    for split, st in stats["splits"].items():
        L += [f"## {split}", "", f"{st['concepts']} concepts, {st['rows']} rows → **{st['pairs']} pairs**", "",
              "| row outcome | rows |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in st["row_outcomes"].items()]
        L += ["", "| pair_type / policy_side | pairs |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in st["pairs_by_type_and_policy_side"].items()]
        L += ["", "| partner model | pairs |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in st["pairs_by_partner"].items()]
        L += ["", "| language | rows | pairs |", "|---|---|---|"]
        L += [f"| {l} | {n} | {st['pairs_by_language'].get(l, 0)} |" for l, n in st["rows_by_language"].items()]
        L += [""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
