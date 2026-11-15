"""Generate responses on benchmark prompts (default: the v1 TEST split only).

Usage:
    # local (transformers backend, MPS/CPU/GPU)
    uv run python -m eug_dpo.generate --model runs/local_smoke/merged \
        --bench data/fake/bench.jsonl --out runs/local_smoke/eval/generations.jsonl --limit 40
    # cluster (vLLM backend; model must be a merged full model, not a LoRA adapter dir)
    python -m eug_dpo.generate --backend vllm --model runs/aya8b/merged \
        --bench data/eu_guard_v1/all_languages.jsonl --out runs/aya8b/eval/generations.jsonl

Output rows = benchmark fields + `response`, `model`, `gen_config`. `gen_config` records everything that
can change greedy outputs (backend, batch size, dtype, TP size, library versions, benchmark sha256), so
base-vs-DPO comparisons can be checked for a matching setup. Re-running skips example_ids already present
in --out (so a killed job can resume); resuming with a different gen_config is an error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path

from .io import check_bench_row, read_jsonl

KEEP = ("example_id", "concept_id", "prompt", "language_code", "target", "split",
        "legal_provision_id", "category_id", "is_machine_translation", "fake")


def load_bench(path: str, splits: list[str], drop_suffix: list[str], limit: int | None) -> list[dict]:
    rows = []
    for i, r in enumerate(read_jsonl(path), 1):
        check_bench_row(r, f"{path}:{i}:")
        if r["split"] not in splits or any(r["example_id"].endswith(s) for s in drop_suffix):
            continue
        rows.append({k: r[k] for k in KEEP if k in r})
    return rows[:limit] if limit else rows


def lib_versions(names=("torch", "transformers", "vllm", "peft")) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            pass
    return out


def gen_hf(model_path: str, prompts: list[str], max_new_tokens: int, batch_size: int, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype)).to(device).eval()
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for seq in out[:, enc["input_ids"].shape[1]:]:
            yield tok.decode(seq, skip_special_tokens=True).strip()
        print(f"  generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)


def gen_vllm(model_path: str, prompts: list[str], max_new_tokens: int, tp: int):
    from vllm import LLM, SamplingParams  # cluster only

    llm = LLM(model=model_path, tensor_parallel_size=tp)
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], params)
    for o in outs:
        yield o.outputs[0].text.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model id or local dir (merged model for vllm)")
    ap.add_argument("--bench", default="data/eu_guard_v1/all_languages.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"],
                    help="benchmark splits to generate on (final numbers: test only)")
    ap.add_argument("--drop-example-suffix", nargs="*", default=[],
                    help="e.g. zh-02 to drop the MT Chinese duplicate")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (debugging)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8, help="hf backend only")
    ap.add_argument("--dtype", default="float32", help="hf backend only (bfloat16 on GPUs)")
    ap.add_argument("--tensor-parallel-size", type=int, default=1, help="vllm backend only")
    a = ap.parse_args()

    rows = load_bench(a.bench, a.splits, a.drop_example_suffix, a.limit)
    gen_config = {"backend": a.backend, "max_new_tokens": a.max_new_tokens, "temperature": 0.0,
                  "bench_sha256": hashlib.sha256(Path(a.bench).read_bytes()).hexdigest(),
                  "versions": lib_versions()}
    if a.backend == "hf":
        gen_config.update(batch_size=a.batch_size, dtype=a.dtype)
    else:
        gen_config.update(tensor_parallel_size=a.tensor_parallel_size)
    out = Path(a.out)
    existing = list(read_jsonl(out)) if out.exists() else []
    old = {json.dumps(r.get("gen_config"), sort_keys=True) for r in existing}
    if existing and old != {json.dumps(gen_config, sort_keys=True)}:
        raise SystemExit(f"{out} was generated with a different gen_config; refusing to mix settings.\n"
                         f"  existing: {sorted(old)}\n  now:      {json.dumps(gen_config, sort_keys=True)}")
    done = {r["example_id"] for r in existing}
    todo = [r for r in rows if r["example_id"] not in done]
    print(f"{len(rows)} rows in {a.splits}; {len(done)} already done; generating {len(todo)}")
    if not todo:
        return

    prompts = [r["prompt"] for r in todo]
    gen = (gen_vllm(a.model, prompts, a.max_new_tokens, a.tensor_parallel_size) if a.backend == "vllm"
           else gen_hf(a.model, prompts, a.max_new_tokens, a.batch_size, a.dtype))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        for r, resp in zip(todo, gen):
            f.write(json.dumps({**r, "response": resp, "model": a.model, "gen_config": gen_config},
                               ensure_ascii=False) + "\n")
            f.flush()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
