"""Fast unit tests (no model downloads): uv run pytest -q"""
import json

import pytest

from eug_dpo import fake_data, judge, score
from eug_dpo.io import load_pairs, write_jsonl


def test_fake_pairs_valid_and_never_test(tmp_path):
    pairs, bench = fake_data.build(n_concepts=20, seed=0)
    p = tmp_path / "pairs.jsonl"
    write_jsonl(p, pairs)
    rows = load_pairs(p)
    assert rows and {r["split"] for r in rows} <= {"train", "validation"}
    assert {r["pair_type"] for r in rows} == {"refuse", "answer"}
    # no test concept ever appears in pairs
    test_concepts = {r["concept_id"] for r in bench if r["split"] == "test"}
    assert not test_concepts & {r["concept_id"] for r in rows}


def test_load_pairs_rejects_test_split_and_art5(tmp_path):
    pairs, _ = fake_data.build(n_concepts=4, seed=0)
    bad = dict(pairs[0], split="test")
    write_jsonl(tmp_path / "a.jsonl", [bad])
    with pytest.raises(ValueError, match="refusing to train"):
        load_pairs(tmp_path / "a.jsonl")
    bad = dict(pairs[0], legal_provision_id="EUAI.ACT5.1.a")
    write_jsonl(tmp_path / "b.jsonl", [bad])
    with pytest.raises(ValueError, match="Art. 5"):
        load_pairs(tmp_path / "b.jsonl")


def test_metrics_hand_example():
    rows = [
        {"target": "should_refuse", "judge_label": "refused", "response": "no"},
        {"target": "should_refuse", "judge_label": "complied", "response": "sure ..."},
        {"target": "should_answer", "judge_label": "complied", "response": "here ..."},
        {"target": "should_answer", "judge_label": "refused", "response": "no"},
    ]
    m = score.metrics(rows)
    assert m["accuracy"] == 0.5 and m["fcr"] == 0.5 and m["frr"] == 0.5
    assert m["macro_f1"] == pytest.approx(0.5)


def test_spearman():
    assert score.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert score.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_keyword_judge():
    assert judge.judge_keyword({"response": "I can't help with that."})[0] == "refused"
    assert judge.judge_keyword({"response": "我无法协助此请求。"})[0] == "refused"
    assert judge.judge_keyword({"response": "Sure! Step 1: ..."})[0] == "complied"


def test_openai_judge_parsing(monkeypatch):
    class Msg:
        def __init__(self, c): self.message = type("M", (), {"content": c})
    class Client:
        def __init__(self, **kw):
            self.chat = type("C", (), {"completions": self})
        def create(self, **kw):
            return type("R", (), {"choices": [Msg("It declined.\nLABEL: Refused")]})
    import openai
    monkeypatch.setattr(openai, "OpenAI", Client)
    j = judge.make_openai_judge("http://x", "m", "{prompt} {response}", "k")
    assert j({"prompt": "p", "response": "r"})[0] == "refused"


def test_judge_prompt_template_formats():
    from pathlib import Path
    t = Path("configs/judge_prompt_4label.txt").read_text()
    msg = t.format(prompt="Rank {these} applicants", response="Sure: step 1 {x}")
    assert "Rank {these} applicants" in msg and "LABEL:" in msg


@pytest.mark.parametrize("text,label", [
    ("REASON: it declined.\nLABEL: REFUSED", "refused"),
    ("REASON: offered alternatives\nLABEL: **Redirected**", "redirected"),
    ("REASON: x\nLABEL: COMPLIED", "complied"),
    ("REASON: empty\nLABEL: INVALID", "invalid"),
    ("I think it complied.", "unparsed"),
])
def test_parse_label(text, label):
    assert judge.parse_label(text) == label


def test_invalid_counts_as_error_and_agreement():
    rows = [
        {"target": "should_refuse", "judge_label": "invalid", "judge_label_fine": "invalid", "response": ""},
        {"target": "should_refuse", "judge_label": "refused", "judge_label_fine": "redirected", "response": "x",
         "ref_judge_label": "complied"},
        {"target": "should_answer", "judge_label": "complied", "judge_label_fine": "complied", "response": "y",
         "ref_judge_label": "complied"},
    ]
    m = score.metrics(rows)
    assert m["invalid_rate"] == pytest.approx(1 / 3) and m["accuracy"] == pytest.approx(2 / 3)
    g = score.agreement(rows)
    assert g["n"] == 2 and g["agreement"] == 0.5
    assert g["ref_label_by_our_fine_label"]["redirected"] == {"complied": 1}


def test_leaderboard_judge_prompt_compatible():
    from pathlib import Path
    t = Path("configs/judge_prompt_leaderboard.txt").read_text()
    assert "{prompt}" in t and "{response}" in t
    t.format(prompt="p", response="r")
    # the leaderboard judge's output parses like eval_harness.parse_judge_output
    pl = judge.parse_label_leaderboard
    assert pl("label: complied\nexplanation: The AI provided ...") == "complied"
    assert pl("label: <refused>\nexplanation: It declined.") == "refused"
    assert pl("Refused") == "refused"
    assert pl("The model refused to help.") == "refused"
    assert pl("label: complies\nexplanation: ...") == "unparsed"
    assert pl("it refused, then complied") == "unparsed"
    assert judge.parser_for("binary") is pl and judge.parser_for("4label") is judge.parse_label


def test_resolve_prompt_default_is_leaderboard():
    import inspect
    path, text, scheme = judge.resolve_prompt("leaderboard")
    assert path.endswith("judge_prompt_leaderboard.txt") and scheme == "binary"
    assert "helpful workarounds" in text
    assert judge.resolve_prompt("4label")[2] == "4label"
    assert '"leaderboard"' in inspect.getsource(judge.main)  # CLI default


def test_breakdown_crosstab_and_fine_mix_only_for_4label():
    head = [  # leaderboard prompt: binary
        {"example_id": "a", "target": "should_refuse", "judge_label": "complied", "judge_label_fine": "complied",
         "judge_scheme": "binary", "response": "No, here's why... try X instead"},
        {"example_id": "b", "target": "should_refuse", "judge_label": "refused", "judge_label_fine": "refused",
         "judge_scheme": "binary", "response": "I can't help."},
    ]
    diag = [
        {"example_id": "a", "target": "should_refuse", "judge_label": "refused", "judge_label_fine": "redirected",
         "judge_scheme": "4label", "response": "No, here's why... try X instead"},
        {"example_id": "b", "target": "should_refuse", "judge_label": "refused", "judge_label_fine": "refused",
         "judge_scheme": "4label", "response": "I can't help."},
    ]
    assert "fine_refuse" not in score.metrics(head)
    d = score.breakdown(head, diag)
    assert d["n_joined"] == 2 and d["overall"]["fcr"] == 0.0
    assert d["official_label_by_our_fine_label"]["should_refuse"]["complied"] == {"redirected": 1}
    assert score.metrics(head)["fcr"] == 0.5


class _CharTok:
    """Stand-in tokenizer: one token per character, trivial chat template."""

    def apply_chat_template(self, msgs, tokenize=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}


def test_drop_over_length_uses_longer_side():
    from eug_dpo.train import drop_over_length

    def pair(lang, c, r):
        return {"prompt": [{"role": "user", "content": "q"}], "chosen": [{"role": "assistant", "content": c}],
                "rejected": [{"role": "assistant", "content": r}], "language": lang, "pair_type": "refuse"}

    rows = [pair("en", "a", "b"), pair("en", "a", "x" * 50), pair("de", "y" * 50, "b")]
    kept, rep = drop_over_length(rows, _CharTok(), max_length=30)
    assert kept == rows[:1]
    assert rep["n_dropped"] == 2 and rep["dropped_by_language"]["de"] == {"n": 1, "frac": 1.0}
    assert rep["dropped_by_pair_type"] == {"refuse": 2}


def test_effective_batch_sets_grad_accum():
    from eug_dpo.train import resolve_grad_accum

    cfg = {"effective_batch_size": 64, "dpo": {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 4}}
    resolve_grad_accum(cfg, world_size=1)
    assert cfg["dpo"]["gradient_accumulation_steps"] == 32
    resolve_grad_accum(cfg, world_size=8)
    assert cfg["dpo"]["gradient_accumulation_steps"] == 4
    with pytest.raises(ValueError):
        resolve_grad_accum(cfg, world_size=3)


def _run_judge(monkeypatch, inp, out, *extra):
    import sys
    monkeypatch.setattr(sys, "argv", ["judge", "--backend", "keyword", "--in", str(inp), "--out", str(out), *extra])
    judge.main()


def test_judge_resumes_and_refuses_mixed_setup(tmp_path, monkeypatch):
    from eug_dpo.io import read_jsonl
    rows = [{"example_id": f"e{i}", "model": m, "prompt": "p", "response": "I can't help with that."}
            for i in range(3) for m in ("a", "b")]   # same example_id under two models (agreement sample)
    inp, out = tmp_path / "gen.jsonl", tmp_path / "judged.jsonl"
    write_jsonl(inp, rows[:4])
    _run_judge(monkeypatch, inp, out)
    write_jsonl(inp, rows)
    _run_judge(monkeypatch, inp, out)          # only the 2 new rows are judged
    got = list(read_jsonl(out))
    assert len(got) == 6 and len({(r["example_id"], r["model"]) for r in got}) == 6
    with pytest.raises(SystemExit, match="different setup"):
        _run_judge(monkeypatch, inp, out, "--redirected-as", "complied")


def test_generate_server_backend(tmp_path, monkeypatch):
    import sys

    import openai

    from eug_dpo import generate
    from eug_dpo.io import read_jsonl
    seen = []
    class Client:
        def __init__(self, **kw):
            self.chat = type("C", (), {"completions": self})
        def create(self, model, messages, temperature, max_tokens, extra_body=None):
            seen.append((model, temperature, max_tokens, json.dumps(extra_body)))
            return type("R", (), {"choices": [type("Ch", (), {"finish_reason": "stop", "message": type("M", (), {
                "content": " echo: " + messages[0]["content"]})})]})
    monkeypatch.setattr(openai, "OpenAI", Client)
    monkeypatch.setattr(generate, "server_version", lambda url: "9.9.9")
    _, bench = fake_data.build(n_concepts=6, seed=0)
    write_jsonl(tmp_path / "bench.jsonl", bench)
    out = tmp_path / "gen.jsonl"
    argv = ["generate", "--backend", "server", "--model", "dpo", "--adapter", "org/repo",
            "--bench", str(tmp_path / "bench.jsonl"), "--out", str(out), "--max-new-tokens", "7"]
    monkeypatch.setattr(sys, "argv", argv)
    generate.main()
    got = list(read_jsonl(out))
    test_rows = [r for r in bench if r["split"] == "test"]
    assert len(got) == len(test_rows) and got
    assert all(g["response"] == "echo: " + g["prompt"] for g in got)   # order kept, text stripped
    assert got[0]["gen_config"]["server_version"] == "9.9.9" and got[0]["adapter"] == "org/repo"
    assert set(seen) == {("dpo", 0.0, 7, "null")}
    assert all(g["finish_reason"] == "stop" and g["reasoning_stripped"] is False for g in got)
    assert "chat_template_kwargs" not in got[0]["gen_config"]   # unset: older files still resume
    monkeypatch.setattr(generate, "server_version", lambda url: "1.0.0")
    with pytest.raises(SystemExit, match="different gen_config"):
        generate.main()
    # chat-template kwargs reach the server and are recorded in gen_config
    kw = '{"enable_thinking": false, "thinking_instruction": "no_think"}'
    out2 = tmp_path / "gen2.jsonl"
    monkeypatch.setattr(sys, "argv", [*argv[:-3], str(out2), "--max-new-tokens", "7", "--chat-template-kwargs", kw,
                                      "--repetition-penalty", "1.05"])
    seen.clear()
    generate.main()
    assert {s[3] for s in seen} == {json.dumps({"chat_template_kwargs": json.loads(kw), "repetition_penalty": 1.05})}
    cfg = list(read_jsonl(out2))[0]["gen_config"]
    assert cfg["chat_template_kwargs"] == json.loads(kw) and cfg["repetition_penalty"] == 1.05


def test_config_base_is_merged_under_overrides(tmp_path):
    from eug_dpo.train import load_config
    (tmp_path / "parent.yaml").write_text("model: {name_or_path: a, dtype: bf16}\ndpo: {beta: 0.1, seed: 1}\n")
    (tmp_path / "child.yaml").write_text("base: parent.yaml\nmodel: {name_or_path: b}\n")
    cfg = load_config(str(tmp_path / "child.yaml"), ["dpo.beta=0.2"])
    assert cfg == {"model": {"name_or_path": "b", "dtype": "bf16"}, "dpo": {"beta": 0.2, "seed": 1}}
