"""Extra training-time logging: per-pair-type eval, sample generations, W&B run metadata.

Everything here goes through `Trainer.log`, so it reaches whatever `dpo.report_to` is set to
(wandb / trackio / tensorboard) and lands in `trainer_state.json` `log_history`. W&B-only bits
(tables, config upload) are no-ops when W&B is not active.

Config (`logging:` section of the YAML):
  eval_by_pair_type      : evaluate refuse / answer pairs separately (eval_refuse_* / eval_answer_*)
                           and log the pair-weighted combination as the usual eval_* keys
  sample_generations     : number of fixed validation prompts to generate for at every eval (0 = off)
  sample_max_new_tokens  : generation length for those samples
  wandb_project / wandb_entity : W&B destination (else WANDB_PROJECT / WANDB_ENTITY env vars)
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from transformers import TrainerCallback
from trl import DPOTrainer
from transformers import Trainer

# Metrics that are not averages over pairs and must not be combined across eval splits.
_NOT_AVERAGES = ("runtime", "samples_per_second", "steps_per_second", "num_tokens", "epoch")


class EUGDPOTrainer(DPOTrainer):
    """DPOTrainer with correct metric names for dict eval sets + a combined eval over all splits.

    TRL 1.17 `DPOTrainer.log` always prefixes its reward metrics with "eval_", so with
    `eval_dataset={"refuse": ..., "answer": ...}` both splits write to the same `eval_rewards/*` keys.
    Here they become `eval_refuse_rewards/*` / `eval_answer_rewards/*`, and after each evaluation the
    pair-weighted mean is logged under the plain `eval_*` names (same keys as an undivided eval set).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._eval_logs: dict[str, dict] = {}

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {k: sum(v) / len(v) for k, v in self._metrics[mode].items()}
        if mode == "eval":
            prefix = next((k[: -len("_loss")] for k in logs if k.startswith("eval") and k.endswith("_loss")),
                          "eval")
            metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}
            logs = {**logs, **metrics}
            self._eval_logs[prefix] = logs
        else:
            logs = {**logs, **metrics}
        Trainer.log(self, logs, start_time)
        self._metrics[mode].clear()

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        out = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys,
                               metric_key_prefix=metric_key_prefix)
        if eval_dataset is None and isinstance(self.eval_dataset, dict) and metric_key_prefix == "eval":
            sizes = {name: len(ds) for name, ds in self.eval_dataset.items()}
            per_split = {name: self._eval_logs.get(f"eval_{name}", {}) for name in sizes}
            for logs in per_split.values():   # TRL's reward metrics are only in the logs, not in `out`
                out.update({k: v for k, v in logs.items() if k.startswith("eval_")})
            combined = {}
            name0 = next(iter(sizes))
            for key in per_split[name0]:
                if not key.startswith(f"eval_{name0}_"):
                    continue
                suffix = key[len(f"eval_{name0}_"):]
                if any(s in suffix for s in _NOT_AVERAGES):
                    continue
                vals = [(per_split[n].get(f"eval_{n}_{suffix}"), sizes[n]) for n in sizes]
                if all(isinstance(v, (int, float)) for v, _ in vals):
                    combined[f"eval_{suffix}"] = sum(v * w for v, w in vals) / sum(w for _, w in vals)
            if combined:
                self.log(combined)
                out.update(combined)
        return out


class SampleGenerationsCallback(TrainerCallback):
    """At every evaluation, greedily generate for a fixed set of validation prompts.

    Writes `<output_dir>/samples.jsonl` and, if W&B is active, logs a `samples/generations` table.
    Reading a few generations per checkpoint is the cheapest way to catch degeneration (wrong
    language, repeated canned refusals, gibberish) that the reward metrics do not show.
    """

    def __init__(self, rows: list[dict], n: int, max_new_tokens: int, out_dir: Path, seed: int = 0,
                 chat_kwargs: dict | None = None):
        # stratify: half refuse, half answer pairs, spread over languages
        rng = random.Random(seed)
        by_type: dict[str, list[dict]] = {}
        for r in rows:
            by_type.setdefault(r["pair_type"], []).append(r)
        picked: list[dict] = []
        for i, (_, sub) in enumerate(sorted(by_type.items())):
            k = n // len(by_type) + (1 if i < n % len(by_type) else 0)
            rng.shuffle(sub)
            seen_langs: set[str] = set()
            first = [r for r in sub if not (r["language"] in seen_langs or seen_langs.add(r["language"]))]
            picked += (first + [r for r in sub if r not in first])[:k]
        self.rows = picked
        self.max_new_tokens = max_new_tokens
        self.chat_kwargs = chat_kwargs or {}
        self.path = out_dir / "samples.jsonl"
        self._last_step = -1

    def on_evaluate(self, args, state, control, model=None, processing_class=None, **kwargs):
        # with per-pair-type eval, on_evaluate fires once per split: generate once per eval round
        if state.global_step == self._last_step or not state.is_world_process_zero or model is None:
            return
        self._last_step = state.global_step
        if getattr(args, "fsdp", None) or os.environ.get("ACCELERATE_USE_FSDP") == "true":
            return  # sharded params: generation would need all ranks; skip
        import torch

        tok = processing_class
        was_training = model.training
        model.eval()
        records = []
        try:
            with torch.no_grad():
                for r in self.rows:
                    enc = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, return_tensors="pt",
                                                  return_dict=True, **self.chat_kwargs).to(model.device)
                    gen = model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
                    text = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    records.append({
                        "step": state.global_step, "example_id": r.get("example_id"),
                        "language": r["language"], "pair_type": r["pair_type"],
                        "prompt": r["prompt"][-1]["content"], "generation": text,
                        "chosen": r["chosen"][-1]["content"],
                    })
        finally:
            if was_training:
                model.train()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        wandb = _active_wandb()
        if wandb is not None:
            cols = list(records[0])
            table = wandb.Table(columns=cols, data=[[rec[c] for c in cols] for rec in records])
            wandb.log({"samples/generations": table, "train/global_step": state.global_step})


class RunInfoCallback(TrainerCallback):
    """Attach run_info.json (config, data hashes, pair stats) to the W&B run."""

    def __init__(self, info: dict, info_path: Path):
        self.info = info
        self.info_path = info_path

    def on_train_begin(self, args, state, control, **kwargs):
        wandb = _active_wandb()
        if wandb is None or not state.is_world_process_zero:
            return
        wandb.config.update({"eug": self.info["config"], "eug_data": self.info["data"]}, allow_val_change=True)
        for split in ("train_pairs", "eval_pairs"):
            stats = self.info.get(split) or {}
            for k, v in (stats.get("by_pair_type") or {}).items():
                wandb.run.summary[f"data/{split}/{k}"] = v
            if stats:
                wandb.run.summary[f"data/{split}/n"] = stats["n"]
        if self.info_path.exists():
            wandb.save(str(self.info_path), base_path=str(self.info_path.parent), policy="now")


def _active_wandb():
    try:
        import wandb
    except ImportError:
        return None
    return wandb if wandb.run is not None else None
