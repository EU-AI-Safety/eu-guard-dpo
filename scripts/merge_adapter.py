"""Merge a LoRA adapter into its base model and save the full model (bf16) with the base tokenizer.

For serving with vLLM when --enable-lora is not possible, e.g. Prelude: vLLM's LoRA path needs a
vocab of at most 258,048 tokens.

    uv run python scripts/merge_adapter.py --base openeurollm/Prelude-... --revision <sha> \
        --adapter runs/eval/<run>/test/adapter --out runs/eval/<run>/test/merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--adapter", required=True, help="local dir with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(a.base, revision=a.revision, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.base, revision=a.revision).save_pretrained(a.out)
    print(f"merged model saved to {a.out}")


if __name__ == "__main__":
    main()
