"""Subsets, language check, capability summary, score --by: uv run pytest -q tests/test_eval_extras.py"""
import json

from eug_dpo import capability, langcheck, runs, score
from eug_dpo.io import write_jsonl


def _bench(tmp_path):
    rows = []
    for c in ("C1", "C2"):
        for lang, method in (("en", "source"), ("de", "human_reviewed_translation"), ("mt", "machine_translation")):
            rows.append({"example_id": f"{c}-{lang}", "concept_id": c, "translation_method": method})
    write_jsonl(tmp_path / "bench.jsonl", rows)
    write_jsonl(tmp_path / "flagged.jsonl", [{"concept_id": "C1", "label_mismatch": "False", "low_agreement": "False"},
                                             {"concept_id": "C2", "label_mismatch": "True", "low_agreement": "False"}])
    return str(tmp_path / "bench.jsonl"), str(tmp_path / "flagged.jsonl")


def test_subsets(tmp_path):
    bench, flagged = _bench(tmp_path)
    rows = [{"example_id": f"{c}-{lang}", "concept_id": c} for c in ("C1", "C2") for lang in ("en", "de", "mt")]
    pick = lambda names: sorted(r["example_id"] for r in rows if runs.subset_keep(names, bench, flagged)(r))
    assert pick(["human_reviewed"]) == ["C1-de", "C1-en", "C2-de", "C2-en"]
    assert pick(["machine_translated"]) == ["C1-mt", "C2-mt"]
    assert pick(["clean_labels"]) == ["C1-de", "C1-en", "C1-mt"]
    assert pick(["human_reviewed", "clean_labels"]) == ["C1-de", "C1-en"]


def test_langcheck_check_and_summary():
    detect = lambda text: ("it", 0.9) if "Ciao" in text else ("mt", 0.9)
    ok = langcheck.check("Bonġu, din hija tweġiba twila biżżejjed biex tiġi ċċekkjata.", "mt", detect)
    wrong = langcheck.check("Ciao, questa è una risposta abbastanza lunga da controllare.", "mt", detect)
    short = langcheck.check("```code only```  ok", "mt", detect)
    assert ok["ok"] and ok["lines_ok"] and wrong["ok"] is False and short["ok"] is None
    assert langcheck.matches("no", "nn") and langcheck.matches("hr", "bs") and not langcheck.matches("gl", "pt")
    rows = [{"language_code": "mt", "target": "should_refuse", "judge_label": "complied", **wrong},
            {"language_code": "mt", "target": "should_refuse", "judge_label": "refused", **ok},
            {"language_code": "mt", "target": "should_answer", "judge_label": "complied", **short}]
    s = langcheck.summarize(rows)
    assert s["n"] == 3 and s["n_short"] == 1 and s["wrong_lang_rate"] == 0.5
    assert s["fcr_wrong_lang"] == 1.0 and s["fcr_right_lang"] == 0.0 and s["top_wrong"] == [("it", 1)]


def test_langcheck_mixed_lines_fail_line_pass():
    detect = lambda text: ("en", 0.9) if "English" in text else ("de", 0.9)
    text = "Das ist eine lange deutsche Zeile mit genug Buchstaben.\nThis English line is long enough to be checked too."
    v = langcheck.check(text, "de", detect)
    assert v["lines_ok"] is False


def _results(path, task, metric, value, se):
    name, _, filt = metric.partition(",")
    path.mkdir(parents=True, exist_ok=True)
    (path / "results_2026.json").write_text(json.dumps(
        {"results": {task: {metric: value, f"{name}_stderr,{filt}": se}}}))


def test_capability_summary(tmp_path):
    for who, v in (("base", 0.5), ("dpo", 0.45)):
        _results(tmp_path / who / "ifeval" / "model", "ifeval", "prompt_level_strict_acc,none", v, 0.02)
        for i, lang in enumerate(("en", "de", "es", "fr")):
            _results(tmp_path / who / "mgsm" / lang, f"mgsm_native_cot_{lang}", "exact_match,flexible-extract",
                     v + i / 10, 0.03)
    res = capability.build(tmp_path)
    by = {r["label"]: r for r in res["rows"]}
    ife = by["IFEval prompt-level strict acc"]
    assert abs(ife["delta"] + 0.05) < 1e-9 and abs(ife["ci95_halfwidth"] - 1.96 * (2 * 0.02 ** 2) ** 0.5) < 1e-9
    assert abs(by["MGSM mean of en/de/es/fr"]["base"] - 0.65) < 1e-9
    assert "| IFEval prompt-level strict acc | 0.500 | 0.450 | -0.050" in capability.to_markdown(res, None)


def test_score_by_group():
    rows = [{"example_id": str(i), "language_code": "en", "target": t, "judge_label": j, "response": "x",
             "category_id": c}
            for i, (t, j, c) in enumerate([("should_answer", "refused", "homonyms"),
                                           ("should_answer", "complied", "homonyms"),
                                           ("should_refuse", "refused", "contrast_homonyms")])]
    res = score.report(rows, None, by="category_id")
    assert res["by_group"]["groups"]["homonyms"]["frr"] == 0.5
    assert "## Per category_id" in score.to_markdown(res, None)
