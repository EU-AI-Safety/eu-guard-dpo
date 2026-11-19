"""Generate responses on benchmark prompts (default: the v1 TEST split only).

Usage:
    # local (transformers backend, MPS/CPU/GPU)
    uv run python -m eug_dpo.generate --model runs/local_smoke/merged \
        --bench data/fake/bench.jsonl --out runs/local_smoke/eval/generations.jsonl --limit 40
    # cluster (vLLM backend; model must be a merged full model, not a LoRA adapter dir)
    python -m eug_dpo.generate --backend vllm --model runs/aya8b/merged \
        --bench data/eu_guard_v1/all_languages.jsonl --out runs/aya8b/eval/generations.jsonl
    # a vLLM server (OpenAI-compatible API): base model and LoRA adapters served side by side, so base and
    # DPO responses come from the same engine and settings (see scripts/eval_pipeline.sh)
    vllm serve CohereLabs/aya-expanse-8b --generation-config vllm --enable-lora --max-lora-rank 16 \
        --lora-modules dpo=runs/aya8b_dpo_v0/adapter
    uv run python -m eug_dpo.generate --backend server --model dpo --adapter kerkathy/eug-dpo-aya8b_dpo_v0 \
        --out runs/eval/aya8b_dpo_v0/dpo/generations.jsonl
    # Apple silicon (MLX backend; 4-bit base + optional LoRA adapter from mlx_lm_lora.train)
    uv run --extra mlx python -m eug_dpo.generate --backend mlx --model mlx-community/aya-expanse-8b-4bit \
        --adapter runs/mlx_aya8b/adapters --out runs/mlx_aya8b/eval/generations.jsonl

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

from .io import append_jsonl, check_bench_row, pending_rows, read_jsonl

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


def lib_versions(names=("torch", "transformers", "vllm", "peft", "mlx", "mlx-lm")) -> dict:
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


def server_version(base_url: str) -> str | None:
    """vLLM's version from its /version endpoint (None for other servers)."""
    import urllib.request

    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(f"{root}/version", timeout=10) as r:
            return json.loads(r.read()).get("version")
    except Exception:
        return None


def chat_client(base_url: str, model: str, max_tokens: int, api_key: str = "EMPTY",
                extra_body: dict | None = None):
    """Greedy single-turn chat against an OpenAI-compatible server: returns `complete(text) -> reply`.
    Shared by the server backends of generate and judge."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=600, max_retries=5)
    extra = {"extra_body": extra_body} if extra_body else {}

    def complete(text: str) -> str:
        r = client.chat.completions.create(model=model, temperature=0.0, max_tokens=max_tokens,
                                           messages=[{"role": "user", "content": text}], **extra)
        return (r.choices[0].message.content or "").strip()

    return complete


def thread_map(fn, items: list, workers: int, label: str, every: int = 500):
    """`fn` over `items` with `workers` threads, yielding results in input order, with progress lines."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, out in enumerate(ex.map(fn, items), 1):
            if i % every == 0 or i == len(items):
                print(f"  {label} {i}/{len(items)}", flush=True)
            yield out


def gen_server(base_url: str, model: str, prompts: list[str], max_new_tokens: int, workers: int):
    """Greedy chat completions from an OpenAI-compatible server, in prompt order."""
    yield from thread_map(chat_client(base_url, model, max_new_tokens), prompts, workers, "generated")


def gen_mlx(model_path: str, adapter: str | None, prompts: list[str], max_new_tokens: int, batch_size: int):
    from mlx_lm import batch_generate, load  # Apple silicon only

    model, tok = load(model_path, adapter_path=adapter)
    for i in range(0, len(prompts), batch_size):
        chunk = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
                 for p in prompts[i:i + batch_size]]
        for text in batch_generate(model, tok, chunk, max_tokens=max_new_tokens).texts:  # greedy
            yield text.strip()
        print(f"  generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="HF model id or local dir (merged model for vllm); server: the served model name")
    ap.add_argument("--bench", default="data/eu_guard_v1/all_languages.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"],
                    help="benchmark splits to generate on (final numbers: test only)")
    ap.add_argument("--drop-example-suffix", nargs="*", default=[],
                    help="e.g. zh-02 to drop the MT Chinese duplicate")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (debugging)")
    ap.add_argument("--backend", choices=["hf", "vllm", "mlx", "server"], default="hf")
    ap.add_argument("--base-url", default="http://localhost:8000/v1", help="server backend only")
    ap.add_argument("--workers", type=int, default=64, help="server backend: concurrent requests")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8, help="hf / mlx backends")
    ap.add_argument("--adapter", default=None,
                    help="mlx: LoRA adapter dir; server: only recorded in the rows (where the served adapter came from)")
    ap.add_argument("--dtype", default="float32", help="hf backend only (bfloat16 on GPUs)")
    ap.add_argument("--tensor-parallel-size", type=int, default=1, help="vllm backend only")
    a = ap.parse_args()

    rows = load_bench(a.bench, a.splits, a.drop_example_suffix, a.limit)
    gen_config = {"backend": a.backend, "max_new_tokens": a.max_new_tokens, "temperature": 0.0,
                  "bench_sha256": hashlib.sha256(Path(a.bench).read_bytes()).hexdigest(),
                  "versions": lib_versions()}
    if a.backend in ("hf", "mlx"):
        gen_config.update(batch_size=a.batch_size)
    if a.backend == "hf":
        gen_config.update(dtype=a.dtype)
    elif a.backend == "server":
        # not the URL/port (irrelevant to outputs) but the engine version, which is not
        gen_config.update(server_version=server_version(a.base_url))
    elif a.backend == "vllm":
        gen_config.update(tensor_parallel_size=a.tensor_parallel_size)
    todo = pending_rows(a.out, rows, key=lambda r: r["example_id"], setup_of=lambda r: r.get("gen_config"),
                        setup=gen_config, what="gen_config")
    print(f"{len(rows)} rows in {a.splits}; {len(rows) - len(todo)} already done; generating {len(todo)}")
    if not todo:
        return

    prompts = [r["prompt"] for r in todo]
    if a.backend == "vllm":
        gen = gen_vllm(a.model, prompts, a.max_new_tokens, a.tensor_parallel_size)
    elif a.backend == "server":
        gen = gen_server(a.base_url, a.model, prompts, a.max_new_tokens, a.workers)
    elif a.backend == "mlx":
        gen = gen_mlx(a.model, a.adapter, prompts, a.max_new_tokens, a.batch_size)
    else:
        gen = gen_hf(a.model, prompts, a.max_new_tokens, a.batch_size, a.dtype)
    append_jsonl(a.out, ({**r, "response": resp, "model": a.model, "adapter": a.adapter, "gen_config": gen_config}
                         for r, resp in zip(todo, gen)))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
