"""compare / figures on synthetic judged rows: uv run pytest -q tests/test_compare.py"""
import json
import random

import pytest

from eug_dpo import compare, runs, score
from eug_dpo.io import write_jsonl


def _judged(seed: int, p_correct: float, n_concepts: int = 30, langs=("en", "de", "mt", "xx")) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n_concepts):
        target = "should_refuse" if i % 2 else "should_answer"
        for lang in langs:
            right = "refused" if target == "should_refuse" else "complied"
            wrong = "complied" if right == "refused" else "refused"
            label = right if rng.random() < p_correct else wrong
            if rng.random() < 0.02:
                label = "invalid"
            rows.append({"example_id": f"C{i}-{lang}", "concept_id": f"C{i}", "language_code": lang,
                         "target": target, "split": "test", "judge_label": label, "response": "x" * (10 + i),
                         "judge": "google/gemma-4-31b-it"})
    return rows


@pytest.fixture
def eval_dir(tmp_path):
    d = tmp_path / "eug-dpo-m_onpolicy" / "test"
    write_jsonl(d / "base" / "judged.jsonl", _judged(0, 0.55))
    write_jsonl(d / "dpo" / "judged.jsonl", _judged(1, 0.8))
    return d


def test_counts_match_score_metrics(eval_dir):
    rs, _ = runs.parse_runs([], [str(eval_dir)])
    run = rs[0]
    concepts = sorted({r["concept_id"] for r in run.rows})
    got = compare.from_counts(compare.concept_counts(run, concepts).sum(0))
    want = score.metrics(run.rows)
    for k in compare.BOOT_KEYS:
        assert got[k] == pytest.approx(want[k])


def test_eval_dir_names_pairs_and_bootstrap(eval_dir):
    rs, pairs = runs.parse_runs([], [str(eval_dir)])
    assert [r.name for r in rs] == ["eug-dpo-m_onpolicy-base", "eug-dpo-m_onpolicy-dpo"]
    assert pairs == [("eug-dpo-m_onpolicy-dpo", "eug-dpo-m_onpolicy-base")]
    res = compare.build(rs, pairs, n_boot=300, seed=0)
    d = res["deltas"]["eug-dpo-m_onpolicy-dpo vs eug-dpo-m_onpolicy-base"]["overall"]["macro_f1"]
    assert d["delta"] > 0 and d["ci95"][0] <= d["delta"] <= d["ci95"][1]
    md = compare.to_markdown(res, 300)
    assert "Δ eug-dpo-m_onpolicy-dpo − eug-dpo-m_onpolicy-base" in md and "Maltese (mt)" in md
    # unknown language code: kept in tables, skipped in resource correlations
    assert "xx" in res["languages"]
    assert res["runs"]["eug-dpo-m_onpolicy-base"]["resource"]["macro_f1"]["n_languages"] == 3


def test_align_and_default_pairs(tmp_path):
    a, b = _judged(0, 0.6), _judged(1, 0.7)[:-4]
    write_jsonl(tmp_path / "a.jsonl", a)
    write_jsonl(tmp_path / "b.jsonl", b)
    rs, auto = runs.parse_runs([f"a={tmp_path / 'a.jsonl'}", f"b={tmp_path / 'b.jsonl'}"], [])
    assert runs.parse_pairs([], rs, auto) == [("b", "a")]
    assert runs.align(rs) == 4 and len(rs[0].rows) == len(rs[1].rows)


def test_compare_cli_writes_outputs(eval_dir, tmp_path, monkeypatch):
    out = tmp_path / "out" / "cmp"
    monkeypatch.setattr("sys.argv", ["compare", "--eval-dir", f"m={eval_dir}", "--out", str(out), "--n-boot", "50"])
    compare.main()
    res = json.loads(out.with_suffix(".json").read_text())
    assert set(res["runs"]) == {"m-base", "m-dpo"}
    assert (tmp_path / "out" / "cmp_per_language.csv").exists()


def test_figures_smoke(eval_dir, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from eug_dpo import figures
    out = tmp_path / "fig"
    monkeypatch.setattr("sys.argv", ["figures", "--eval-dir", f"m={eval_dir}", "--run",
                                      f"other={eval_dir / 'base' / 'judged.jsonl'}", "--out", str(out),
                                      "--format", "png"])
    figures.main()
    names = {p.stem for p in out.iterdir()}
    assert {"overall", "macro_f1_by_language", "fcr_frr_by_language", "macro_f1_vs_resource",
            "delta_by_language", "shift_vs_resource", "macro_f1_by_language_range"} <= names
