"""Train a policy with plain DPO (TRL `DPOTrainer`, sigmoid loss) from a YAML config.

Usage:
    uv run python -m eug_dpo.train --config configs/local_smoke.yaml
    # override any `dpo:` field from the CLI, e.g.
    uv run python -m eug_dpo.train --config configs/local_smoke.yaml --set dpo.beta=0.05 dpo.max_steps=5
    # multi-GPU: accelerate launch -m eug_dpo.train --config configs/lumi_aya8b.yaml

Config sections (see configs/*.yaml):
  model : name_or_path, dtype, attn_implementation, optional revision (model + tokenizer) and
          chat_template_kwargs (passed to every apply_chat_template call: TRL tokenization, the length
          filter and sample generations; e.g. {enable_thinking: false} for thinking models)
  data  : train / validation pair files (scripts/build_dpo_pairs.py output), optional
          max_train_samples / max_eval_samples / languages filter, and drop_over_length: drop
          pairs whose prompt+chosen or prompt+rejected exceeds dpo.max_length tokens (model's own
          tokenizer + chat template) instead of letting TRL truncate the end of the response
  lora  : peft.LoraConfig kwargs, or null for full fine-tuning
  dpo   : trl.DPOConfig kwargs (any transformers.TrainingArguments field works too)
  merge_adapter : also save a merged full model to <output_dir>/merged (needed for vLLM eval)
  effective_batch_size : optional; sets gradient_accumulation_steps = this / (per-device batch x
          number of GPUs), so the optimisation is the same on 1 or 8 GPUs
  logging : per-pair-type eval, sample generations, W&B project (see eug_dpo/tracking.py)
  hub   : upload adapter + run files (and each checkpoint) to a private HF repo (see eug_dpo/hub.py)

Resume: `--resume last` (newest checkpoint-* in output_dir), `--resume hub` (last-checkpoint/ from the
hub repo, e.g. after the instance was lost), or `--resume <checkpoint dir>`.

Metric tracking: set `dpo.report_to: wandb` (or `--set dpo.report_to=wandb`). Without internet on
compute nodes use WANDB_MODE=offline and `wandb sync <output_dir>/wandb/offline-run-*` afterwards.

With LoRA, the reference model is the base model with the adapter disabled (no second copy).
Outputs in <output_dir>: adapter/model weights, run_info.json (config, data hashes, pair stats),
trainer_state.json (every logged step in `log_history`), samples.jsonl (generations at each eval).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
from pathlib import Path

import yaml

from .io import load_pairs

KEEP_COLS = ("prompt", "chosen", "rejected")


def parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def merge(base: dict, over: dict) -> dict:
    """Recursive dict merge: `over` wins; nested sections are merged key by key, lists replaced."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str, overrides: list[str]) -> dict:
    """YAML config + `--set` overrides. A top-level `base: other.yaml` (relative to this file) is loaded
    first and this file's values are merged over it."""
    cfg = yaml.safe_load(Path(path).read_text())
    if base := cfg.pop("base", None):
        cfg = merge(load_config(str(Path(path).parent / base), []), cfg)
    for ov in overrides:
        key, _, val = ov.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = parse_value(val)
    return cfg


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(rows: list[dict], languages, max_n, seed: int) -> list[dict]:
    if languages:
        rows = [r for r in rows if r["language"] in set(languages)]
    if max_n is not None and len(rows) > max_n:
        import random
        rows = random.Random(seed).sample(rows, max_n)
    return rows


def pair_stats(rows: list[dict]) -> dict:
    by_type = collections.Counter(r["pair_type"] for r in rows)
    by_lang = collections.Counter(r["language"] for r in rows)
    length = {}
    for pt in sorted(by_type):
        sub = [r for r in rows if r["pair_type"] == pt]
        cl = [len(r["chosen"][-1]["content"]) for r in sub]
        rl = [len(r["rejected"][-1]["content"]) for r in sub]
        length[pt] = {
            "median_chosen_chars": statistics.median(cl),
            "median_rejected_chars": statistics.median(rl),
            "frac_chosen_longer": sum(c > r for c, r in zip(cl, rl)) / len(sub),
        }
    return {"n": len(rows), "by_pair_type": dict(by_type), "by_language": dict(sorted(by_lang.items())),
            "length": length}


def seq_len(tok, prompt: list[dict], completion: list[dict], chat_kwargs: dict | None = None) -> int:
    """Tokens in prompt + completion, rendered with the model's chat template."""
    text = tok.apply_chat_template(prompt + completion, tokenize=False, **(chat_kwargs or {}))
    return len(tok(text, add_special_tokens=False)["input_ids"])


def drop_over_length(rows: list[dict], tok, max_length: int,
                     chat_kwargs: dict | None = None) -> tuple[list[dict], dict]:
    """Keep pairs whose longer side fits in max_length. Returns (kept, report with drops per language)."""
    kept, dropped = [], collections.Counter()
    total = collections.Counter(r["language"] for r in rows)
    for r in rows:
        n = max(seq_len(tok, r["prompt"], r["chosen"], chat_kwargs),
                seq_len(tok, r["prompt"], r["rejected"], chat_kwargs))
        if n <= max_length:
            kept.append(r)
        else:
            dropped[(r["language"], r["pair_type"])] += 1
    by_lang = collections.Counter()
    for (lang, _), n in dropped.items():
        by_lang[lang] += n
    report = {
        "max_length": max_length, "n_in": len(rows), "n_dropped": len(rows) - len(kept),
        "frac_dropped": round((len(rows) - len(kept)) / len(rows), 4) if rows else 0.0,
        "dropped_by_pair_type": dict(collections.Counter(pt for (_, pt) in dropped.elements())),
        "dropped_by_language": {l: {"n": n, "frac": round(n / total[l], 4)}
                                for l, n in sorted(by_lang.items())},
    }
    return kept, report


def resolve_grad_accum(cfg: dict, world_size: int) -> None:
    """If `effective_batch_size` is set, derive dpo.gradient_accumulation_steps from it (in place)."""
    eff = cfg.get("effective_batch_size")
    if not eff:
        return
    per_step = cfg["dpo"].get("per_device_train_batch_size", 8) * world_size
    if eff % per_step:
        raise ValueError(f"effective_batch_size {eff} is not divisible by per-device batch x GPUs = {per_step}")
    cfg["dpo"]["gradient_accumulation_steps"] = eff // per_step


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. dpo.beta=0.05 lora.r=32 (may be repeated; "
                         "later values win)")
    ap.add_argument("--resume", metavar="last|hub|PATH",
                    help="resume from the newest local checkpoint, the hub repo's last-checkpoint/, or a path")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    resolve_grad_accum(cfg, world_size)

    # heavy imports after arg parsing so --help is fast
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DPOConfig

    from accelerate import PartialState

    from . import hub
    from .tracking import EUGDPOTrainer, RunInfoCallback, SampleGenerationsCallback

    mcfg, dcfg, dpo_kwargs = cfg["model"], cfg["data"], dict(cfg["dpo"])
    lcfg = cfg.get("logging") or {}
    if lcfg.get("wandb_project"):
        os.environ.setdefault("WANDB_PROJECT", lcfg["wandb_project"])
    if lcfg.get("wandb_entity"):
        os.environ.setdefault("WANDB_ENTITY", lcfg["wandb_entity"])
    dpo_kwargs.setdefault("run_name", Path(dpo_kwargs["output_dir"]).name)
    os.environ.setdefault("WANDB_DIR", dpo_kwargs["output_dir"])   # keep offline runs next to the model
    seed = dpo_kwargs.get("seed", 42)
    chat_kwargs = mcfg.get("chat_template_kwargs") or None
    revision = mcfg.get("revision")

    # hub repo first, so a missing/read-only HF_TOKEN fails before any data or model loading
    state = PartialState()
    hub_cfg = cfg.get("hub") or {}
    repo_id = hub.resolve_repo_id(hub_cfg, dpo_kwargs["run_name"])
    if dpo_kwargs.get("push_to_hub"):
        raise ValueError("use the `hub:` config section instead of dpo.push_to_hub (see eug_dpo/hub.py)")
    if repo_id and state.is_main_process:
        print(f"hub repo: {hub.create_repo(repo_id, hub_cfg.get('private', True))}")

    resume = a.resume
    if resume == "last":
        from transformers.trainer_utils import get_last_checkpoint
        resume = get_last_checkpoint(dpo_kwargs["output_dir"])
        if resume is None:
            raise FileNotFoundError(f"--resume last: no checkpoint-* in {dpo_kwargs['output_dir']}")
    elif resume == "hub":
        if not repo_id:
            raise ValueError("--resume hub needs hub.namespace or hub.repo_id in the config")
        with state.main_process_first():
            resume = str(hub.download_last_checkpoint(repo_id, Path(dpo_kwargs["output_dir"])))
    if resume:
        print(f"resuming from {resume}")

    # language filter -> length filter -> subsample, so max_*_samples counts pairs that are actually used
    langs = dcfg.get("languages")
    train_rows = select(load_pairs(dcfg["train"]), langs, None, seed)
    eval_rows = select(load_pairs(dcfg["validation"]), langs, None, seed) if dcfg.get("validation") else None
    length_filter = None
    tok = AutoTokenizer.from_pretrained(mcfg["name_or_path"], revision=revision)
    if dcfg.get("drop_over_length"):
        max_length = dpo_kwargs.get("max_length")
        if not max_length:
            raise ValueError("data.drop_over_length needs an explicit dpo.max_length")
        train_rows, length_filter = drop_over_length(train_rows, tok, max_length, chat_kwargs)
        length_filter = {"train": length_filter}
        if eval_rows:
            eval_rows, length_filter["validation"] = drop_over_length(eval_rows, tok, max_length, chat_kwargs)
    train_rows = select(train_rows, None, dcfg.get("max_train_samples"), seed)
    if eval_rows:
        eval_rows = select(eval_rows, None, dcfg.get("max_eval_samples"), seed)
    if {r["split"] for r in train_rows} != {"train"}:
        raise ValueError("training file contains non-train splits: "
                         f"{sorted({r['split'] for r in train_rows})}")

    def to_ds(rows):
        extra = {"chat_template_kwargs": chat_kwargs} if chat_kwargs else {}   # read by TRL's tokenize step
        return Dataset.from_list([{**{k: r[k] for k in KEEP_COLS}, **extra} for r in rows])

    model_init_kwargs = {k: v for k, v in mcfg.items()
                         if k not in ("name_or_path", "chat_template_kwargs") and v is not None}
    dpo_kwargs.setdefault("model_init_kwargs", model_init_kwargs)
    if eval_rows is None:
        dpo_kwargs["eval_strategy"] = "no"
    args = DPOConfig(**dpo_kwargs)

    peft_config = LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]) if cfg.get("lora") else None

    out = Path(args.output_dir)
    info = {
        "config": cfg,
        "data": {
            "train_file": dcfg["train"], "train_sha256": sha256(dcfg["train"]),
            "validation_file": dcfg.get("validation"),
            "validation_sha256": sha256(dcfg["validation"]) if dcfg.get("validation") else None,
            "contains_fake_data": any(r.get("fake") for r in train_rows),
        },
        "world_size": world_size,
        "hub_repo_id": repo_id,
        "resumed_from": resume,
        "effective_batch_size": (args.per_device_train_batch_size * args.gradient_accumulation_steps
                                 * world_size),
        "length_filter": length_filter,
        "train_pairs": pair_stats(train_rows),
        "eval_pairs": pair_stats(eval_rows) if eval_rows else None,
    }

    eval_ds = None
    if eval_rows and lcfg.get("eval_by_pair_type"):
        by_type = collections.defaultdict(list)
        for r in eval_rows:
            by_type[r["pair_type"]].append(r)
        eval_ds = {pt: to_ds(rows) for pt, rows in sorted(by_type.items())}
    elif eval_rows:
        eval_ds = to_ds(eval_rows)

    callbacks = [RunInfoCallback(info, out / "run_info.json")]
    if eval_rows and lcfg.get("sample_generations"):
        callbacks.append(SampleGenerationsCallback(eval_rows, lcfg["sample_generations"],
                                                   lcfg.get("sample_max_new_tokens", 192), out, seed,
                                                   chat_kwargs))
    uploader = None
    if repo_id and state.is_main_process:
        uploader = hub.HubUploadCallback(repo_id, out, hub_cfg.get("push_checkpoints", True))
        callbacks.append(uploader)

    out.mkdir(parents=True, exist_ok=True)
    trainer = EUGDPOTrainer(
        model=mcfg["name_or_path"],
        args=args,
        processing_class=tok,   # same tokenizer (and revision) as the length filter
        train_dataset=to_ds(train_rows),
        eval_dataset=eval_ds,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    if trainer.accelerator.is_main_process:
        (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        print(json.dumps({k: info[k] for k in ("world_size", "effective_batch_size", "length_filter",
                                                "train_pairs")}, indent=2, ensure_ascii=False))

    trainer.train(resume_from_checkpoint=resume)
    trainer.save_state()   # trainer_state.json: full per-step log_history, independent of report_to
    if eval_rows:
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
    trainer.save_model(str(out))
    if trainer.accelerator.is_main_process:
        trainer.processing_class.save_pretrained(str(out))
    if uploader is not None:   # before merging, so the run is safe even if the merge fails
        print(f"uploaded outputs to {uploader.upload_final()}")

    if cfg.get("merge_adapter") and peft_config is not None:
        trainer.accelerator.wait_for_everyone()
        if trainer.accelerator.is_main_process:
            merged = trainer.accelerator.unwrap_model(trainer.model).merge_and_unload()
            merged.save_pretrained(str(out / "merged"))
            trainer.processing_class.save_pretrained(str(out / "merged"))
            print(f"merged model saved to {out / 'merged'}")


if __name__ == "__main__":
    main()
