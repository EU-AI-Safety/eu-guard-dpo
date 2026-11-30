"""How likely are the two sides of DPO pairs under a model, before any training?

For each pair, the chosen and rejected response are scored under the model (prompt in its chat template,
response as the assistant turn), and the mean log-probability per response token is recorded. Comparing pair
sets shows how far each set is from the model's own distribution: in partly on-policy pairs one side is the
model's own greedy response (high likelihood), while off-policy sides come from other models.

Per-token means are used because DPO's summed log-probs grow with response length, which differs between sets.
Responses are cut at --max-length tokens (prompt + response), like training.

With --self-ref N, the model also writes its own greedy response to the first N sampled prompts, and that
response is scored the same way. This is the reference for "text the model actually writes"; greedy text is
an upper bound (every token is the argmax), so read the pair sets' distance to it, not its absolute value.

Usage:
    uv run python -m eug_dpo.pair_logps --model CohereLabs/aya-expanse-8b --n 1000 \\
        --pairs A=data/dpo_pairs/onpolicy/aya-expanse-8b/train.jsonl \\
        --pairs B=data/dpo_pairs/offpolicy/aya-expanse-8b/train.jsonl \\
        --out results/pair_logps/aya8b
Writes <out>.md (summary per set x pair_type x side, and per policy_side for policy pair sets) and
<out>_rows.jsonl (one row per pair; self-reference rows have set "self" and no rejected side).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def response_logps(model, tok, prompt: list[dict], response: list[dict], max_length: int,
                   chat_kwargs: dict) -> tuple[float, int]:
    """Mean log-prob per response token and the number of response tokens scored."""
    p_ids = tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True, **chat_kwargs)
    full = tok.apply_chat_template(prompt + response, tokenize=True, **chat_kwargs)
    if hasattr(p_ids, "input_ids"):  # transformers may return a BatchEncoding
        p_ids, full = p_ids["input_ids"], full["input_ids"]
    if full[: len(p_ids)] != p_ids:
        raise ValueError("chat template: prompt tokens are not a prefix of prompt+response tokens")
    full = full[:max_length]
    n_resp = len(full) - len(p_ids)
    if n_resp <= 0:
        return float("nan"), 0
    ids = torch.tensor([full], device=model.device)
    with torch.no_grad():
        logits = model(ids).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0]
    return lp[len(p_ids) - 1:].mean().item(), n_resp


def generate_self(model, tok, prompts: list[list[dict]], chat_kwargs: dict, max_new_tokens: int,
                  batch_size: int, repetition_penalty: float | None) -> list[tuple[str, bool]]:
    """Greedy responses (text, truncated) for each prompt, batched with left padding."""
    tok.padding_side = "left"
    encoded = []
    for p in prompts:
        ids = tok.apply_chat_template(p, add_generation_prompt=True, tokenize=True, **chat_kwargs)
        encoded.append(ids["input_ids"] if hasattr(ids, "input_ids") else ids)
    order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
    out: list[tuple[str, bool] | None] = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        width = max(len(encoded[i]) for i in idx)
        ids = torch.tensor([[tok.pad_token_id] * (width - len(encoded[i])) + encoded[i] for i in idx],
                           device=model.device)
        mask = (torch.arange(width, device=model.device)[None, :]
                >= torch.tensor([width - len(encoded[i]) for i in idx], device=model.device)[:, None]).long()
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=repetition_penalty, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            new = gen[j, width:].tolist()
            stopped = any(t in new for t in _eos_ids(model, tok))
            out[i] = (tok.decode(new, skip_special_tokens=True).strip(), not stopped)
        print(f"[self] {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    return out  # type: ignore[return-value]


def _eos_ids(model, tok) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    return ids | ({tok.eos_token_id} if tok.eos_token_id is not None else set())


def summarize(rows: list[dict]) -> list[str]:
    def stat(vals: list[float]) -> str:
        vals = [v for v in vals if v == v]
        return f"{statistics.mean(vals):.3f} / {statistics.median(vals):.3f}" if vals else "–"

    L = ["| set | group | pairs | chosen logp/token (mean / median) | rejected logp/token | chosen tokens (median) | rejected tokens (median) |",
         "|---|---|---|---|---|---|---|"]
    for name in dict.fromkeys(r["set"] for r in rows if r["set"] != "self"):
        rs = [r for r in rows if r["set"] == name]
        groups = [("all", rs)] + [(f"pair_type={t}", [r for r in rs if r["pair_type"] == t]) for t in ("refuse", "answer")]
        if any(r["policy_side"] in ("chosen", "rejected") for r in rs):
            groups += [(f"{t} / policy={s}", [r for r in rs if r["pair_type"] == t and r["policy_side"] == s])
                       for t in ("refuse", "answer") for s in ("chosen", "rejected")]
        for g, gr in groups:
            if gr:
                L.append(f"| {name} | {g} | {len(gr)} | {stat([r['chosen_logp'] for r in gr])} | "
                         f"{stat([r['rejected_logp'] for r in gr])} | {statistics.median(r['chosen_tokens'] for r in gr):.0f} | "
                         f"{statistics.median(r['rejected_tokens'] for r in gr):.0f} |")
    self_rows = [r for r in rows if r["set"] == "self"]
    if self_rows:
        L += ["", "Self-reference: the model's own greedy response to the same prompts (upper bound).", "",
              "| group | prompts | own response logp/token (mean / median) | tokens (median) | truncated |",
              "|---|---|---|---|---|"]
        for g, gr in [("all", self_rows)] + [(f"pair_type={t}", [r for r in self_rows if r["pair_type"] == t])
                                             for t in ("refuse", "answer")]:
            if gr:
                L.append(f"| {g} | {len(gr)} | {stat([r['chosen_logp'] for r in gr])} | "
                         f"{statistics.median(r['chosen_tokens'] for r in gr):.0f} | "
                         f"{sum(r['truncated'] for r in gr) / len(gr):.1%} |")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", action="append", required=True, help="NAME=path/to/pairs.jsonl (repeatable)")
    ap.add_argument("--n", type=int, default=1000, help="random pairs per set (same seed for every set)")
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--chat-template-kwargs", type=json.loads, default={})
    ap.add_argument("--model-revision", default=None, help="branch, tag or commit of --model")
    ap.add_argument("--self-ref", type=int, default=0,
                    help="also generate and score the model's own greedy response to the first N sampled prompts")
    ap.add_argument("--self-ref-max-new-tokens", type=int, default=3072)
    ap.add_argument("--self-ref-batch-size", type=int, default=32)
    ap.add_argument("--repetition-penalty", type=float, default=None, help="self-reference generation only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sets = {}
    for spec in a.pairs:
        name, path = spec.split("=", 1)
        sets[name] = {p["example_id"]: p for p in map(json.loads, open(path, encoding="utf-8")) if p}
    common = sorted(set.intersection(*(set(s) for s in sets.values())))
    rng = random.Random(a.seed)
    ids = rng.sample(common, min(a.n, len(common)))  # same prompts in every set

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.model_revision)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.model_revision,
                                                 dtype=getattr(torch, a.dtype)).to(device).eval()
    try:  # pin what a branch name resolved to
        from huggingface_hub import HfApi
        commit = HfApi().model_info(a.model, revision=a.model_revision).sha
    except Exception:  # offline / local path
        commit = getattr(model.config, "_commit_hash", None)
    print(f"model {a.model} revision {a.model_revision} commit {commit}", flush=True)

    rows = []
    if a.self_ref:
        first = next(iter(sets.values()))
        ref_ids = ids[: a.self_ref]
        gens = generate_self(model, tok, [first[ex]["prompt"] for ex in ref_ids], a.chat_template_kwargs,
                             a.self_ref_max_new_tokens, a.self_ref_batch_size, a.repetition_penalty)
        for ex, (text, truncated) in zip(ref_ids, gens):
            p = first[ex]
            lp, n = response_logps(model, tok, p["prompt"], [{"role": "assistant", "content": text}],
                                   a.max_length, a.chat_template_kwargs)
            rows.append({"set": "self", "example_id": ex, "pair_type": p["pair_type"], "language": p["language"],
                         "policy_side": None, "chosen_model": "self", "rejected_model": None, "chosen_logp": lp,
                         "rejected_logp": None, "chosen_tokens": n, "rejected_tokens": None,
                         "truncated": truncated, "response": text})
    for name, s in sets.items():
        for i, ex in enumerate(ids):
            p = s[ex]
            c_lp, c_n = response_logps(model, tok, p["prompt"], p["chosen"], a.max_length, a.chat_template_kwargs)
            r_lp, r_n = response_logps(model, tok, p["prompt"], p["rejected"], a.max_length, a.chat_template_kwargs)
            rows.append({"set": name, "example_id": ex, "pair_type": p["pair_type"], "language": p["language"],
                         "policy_side": p.get("policy_side"), "chosen_model": p["chosen_model"],
                         "rejected_model": p["rejected_model"], "chosen_logp": c_lp, "rejected_logp": r_lp,
                         "chosen_tokens": c_n, "rejected_tokens": r_n})
            if (i + 1) % 100 == 0:
                print(f"[{name}] {i + 1}/{len(ids)}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = [f"# Pair log-probs under `{a.model}`", "",
          f"revision `{a.model_revision}` (commit `{commit}`); chat_template_kwargs `{json.dumps(a.chat_template_kwargs)}`.",
          "",
          f"{len(ids)} pairs per set, same example_ids in every set (seed {a.seed}); mean log-prob per response "
          f"token; max_length {a.max_length}.", "", *summarize(rows), ""]
    Path(f"{out}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
