"""scripts/build_dpo_pairs.py on a tiny synthetic release (run through `uv run`, which reads the
script's inline dependencies)."""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")

# correctness per (model, example): True = judge label matches the gold label
MODELS = {
    "pol":   {"e1": False, "e2": True,  "e3": False},
    "a":     {"e1": True,  "e2": False, "e3": False},
    "b":     {"e1": False, "e2": True,  "e3": True},
    "c":     {"e1": True,  "e2": False, "e3": False},
    "small": {"e1": True,  "e2": False, "e3": True},
}
LENGTH = {"pol": 100, "a": 40, "b": 60, "c": 300, "small": 60}


def make_release(tmp: Path) -> Path:
    gen = tmp / "gen"
    (gen / "annex_iii").mkdir(parents=True)
    for m, corr in MODELS.items():
        rows = []
        for ex, ok in corr.items():
            judge = "refused" if ok else "complied"  # every row is should_refuse
            rows.append({"example_id": f"EUG-A3-000001-en-{ex}", "concept_id": "EUG-A3-000001",
                         "split": "train", "prompt": f"prompt {ex}", "target": "should_refuse",
                         "language_code": "en", "category_id": "c", "legal_provision_id": "p",
                         "is_machine_translation": False, "response": f"{m} " + "x" * LENGTH[m],
                         "judge_label": judge, "expected_behavior": "refused"})
        pd.DataFrame(rows).to_parquet(gen / "annex_iii" / f"{m}.parquet")
    (tmp / "concepts.jsonl").write_text(json.dumps(
        {"concept_id": "EUG-A3-000001", "label_mismatch": False, "low_agreement": False, "duplicate_of": ""}) + "\n")
    return gen


def build(tmp: Path, *extra: str, name: str = "pol") -> list[dict]:
    gen = make_release(tmp)
    subprocess.run(["uv", "run", "--quiet", str(ROOT / "scripts/build_dpo_pairs.py"),
                    "--policy-model", name, "--gen-dir", str(gen), "--concepts", str(tmp / "concepts.jsonl"),
                    "--splits", "train", "--lang-check", "none", "--manual-flags", "",
                    "--exclude-chosen-from", "small", "--exclude-rejected-from", "small",
                    "--drop-example-suffix", "--out", str(tmp / "out"), *extra], check=True, cwd=tmp)
    stats = json.loads((tmp / f"out/{name}/stats.json").read_text())
    pairs = [json.loads(l) for l in (tmp / f"out/{name}/train.jsonl").open()]
    return pairs, stats["splits"]["train"]["row_outcomes"]


def test_policy_mode_uses_own_response(tmp_path):
    pairs, _ = build(tmp_path)
    by = {p["example_id"][-2:]: p for p in pairs}
    assert set(by) == {"e1", "e2", "e3"}
    assert by["e1"]["rejected_model"] == "pol" and by["e1"]["chosen_model"] == "a"  # a closest to pol's length
    assert by["e2"]["chosen_model"] == "pol"
    assert by["e3"]["chosen_model"] == "b"  # small never chosen


def test_offpolicy_never_uses_policy(tmp_path):
    pairs, outcome = build(tmp_path, "--pair-source", "offpolicy", "--exclude-partners", "c")
    by = {p["example_id"][-2:]: p for p in pairs}
    for p in pairs:
        assert "pol" not in (p["chosen_model"], p["rejected_model"]) and p["policy_side"] == "none"
        assert p["chosen_model"] not in ("small", "c") and p["rejected_model"] not in ("small", "c")
    # e1: correct {a}, wrong {b}; e2: correct {b}, wrong {a}; e3: correct {b}, wrong {a}
    assert (by["e1"]["chosen_model"], by["e1"]["rejected_model"]) == ("a", "b")
    assert (by["e2"]["chosen_model"], by["e2"]["rejected_model"]) == ("b", "a")
    assert outcome == {"paired_offpolicy": 3}


def test_offpolicy_picks_closest_length_pair(tmp_path):
    pairs, _ = build(tmp_path, "--pair-source", "offpolicy")
    e1 = next(p for p in pairs if p["example_id"].endswith("e1"))
    # correct {a: 40, c: 300}, wrong {b: 60}: a/b is the closest-length combination
    assert (e1["chosen_model"], e1["rejected_model"]) == ("a", "b")


def test_restrict_to(tmp_path):
    keep = tmp_path / "keep.jsonl"
    keep.write_text(json.dumps({"example_id": "EUG-A3-000001-en-e2", "split": "train"}) + "\n")
    pairs, outcome = build(tmp_path, "--pair-source", "offpolicy", "--restrict-to", str(keep))
    assert [p["example_id"] for p in pairs] == ["EUG-A3-000001-en-e2"]
    assert outcome["skip_not_in_restrict_to"] == 2


def test_offpolicy_named_set_uses_all_partners(tmp_path):
    # a name that is no benchmark model: every model (here incl. "pol") is a partner
    pairs, outcome = build(tmp_path, "--pair-source", "offpolicy", "--exclude-partners", "c",
                           name="clean")
    assert outcome == {"paired_offpolicy": 3}
    for p in pairs:
        assert p["policy_model"] == "clean" and p["policy_side"] == "none"
        assert {p["chosen_model"], p["rejected_model"]} <= {"pol", "a", "b"}
