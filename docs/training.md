# Training

DPO training with TRL + LoRA (`eug_dpo.train`). The plan for the main run and the loss ablations is in
[dpo_training_plan.md](dpo_training_plan.md); how the pairs are built is in
[dpo_pair_curation.md](dpo_pair_curation.md).

## Method choices (decided)

- **Plain DPO**: TRL `DPOTrainer` with `loss_type: [sigmoid]`. With LoRA, the reference model is
  the base with the adapter disabled. Length-normalised DPO (`sigmoid_norm`), `ld_alpha` and
  SimPO are ablations for later (`docs/dpo_training_plan.md`).
- **Length bias is handled in the data**, not the loss: `build_dpo_pairs.py
  --partner-select closest-length` and `--max-length-ratio`.
- **Strict splits**: pairs come only from v1 `train`. `validation` is for checkpoint and
  hyperparameter selection. `test` is used only for the final eval. Art. 5 data is never trained on.
  `eug_dpo.train` refuses pair files that contain `test` rows or Art. 5 provisions.

## Config reference (`configs/*.yaml`)

| Section | Meaning |
|---|---|
| `base` | optional; another config file (path relative to this one) loaded first, with this file's values merged over it |
| `model` | `name_or_path`, `dtype` (`float32` on Mac, `bfloat16` on GPUs), `attn_implementation` |
| `data` | `train` / `validation` pair files, optional `max_train_samples`, `max_eval_samples`, `languages`, `drop_over_length` |
| `lora` | `peft.LoraConfig` kwargs, or `null` for full fine-tuning (then use `configs/accelerate/fsdp.yaml`) |
| `dpo` | passed as-is to `trl.DPOConfig` (any `TrainingArguments` field works) |
| `merge_adapter` | also save `<output_dir>/merged/`, which the vLLM eval needs |
| `effective_batch_size` | optional; sets `gradient_accumulation_steps` from the per-device batch and GPU count, so 1 and 8 GPUs train the same way |
| `logging` | `eval_by_pair_type`, `sample_generations`, `sample_max_new_tokens`, `wandb_project`, `wandb_entity` |

**Over-long pairs.** TRL truncates sequences longer than `dpo.max_length` by cutting the end of the
response, which is often where the refusal or compliance is. With `data.drop_over_length: true` such
pairs are dropped instead (measured with the policy model's own tokenizer and chat template), and the
drops per language and pair type go into `run_info.json`. The cut-off matters for the language
comparison: at 2048 tokens, 1.4% (aya) / 7.3% (llama-3.1) of on-policy train pairs are dropped, mostly
low-resource languages (llama: ga 60%, mt 34%, et/lv 22%). At 3072, at most 5 pairs are dropped.

Each run's `<output_dir>` contains:
- `run_info.json`: the full config, SHA-256 hashes of the data files, and pair stats per pair type
  and language (including chosen vs rejected length)
- `trainer_state.json`: every logged step, in `log_history`
- `samples.jsonl`: generations for fixed validation prompts at each eval

## Metric tracking (W&B)

```bash
uv run wandb login --relogin --host=https://api.forge.coreweave.com   # once per machine (team W&B server, not wandb.ai)
uv run python -m eug_dpo.train --config configs/local_smoke_real.yaml --set dpo.report_to=wandb
# compute nodes without internet:
WANDB_MODE=offline uv run python -m eug_dpo.train ... --set dpo.report_to=wandb
uv run wandb sync runs/<run>/wandb/offline-run-*     # later, from a machine with internet
```

Logged in addition to TRL's defaults (`src/eug_dpo/tracking.py`):
- `eval/refuse_*` and `eval/answer_*`: eval loss / rewards / accuracies per pair type. `eval/*` is
  their pair-weighted mean. If refuse improves while answer degrades, the model is learning to
  over-refuse. (TRL 1.17 mislabels reward metrics for split eval sets; `EUGDPOTrainer` fixes this.)
- `samples/generations`: a table of greedy generations for fixed validation prompts, stratified by
  pair type and language.
- The full YAML and data hashes in the run config, and `run_info.json` as a run file. The run name
  defaults to the `output_dir` basename.

## Building pairs and training by hand

```bash
# 1. pairs
uv run python -m eug_dpo.fake_data --out data/fake                     # fake
uv run scripts/build_dpo_pairs.py --policy-model aya-expanse-8b         # real (see docs/dpo_pair_curation.md)

# 2. train (any config value can be overridden with --set)
uv run python -m eug_dpo.train --config configs/local_smoke.yaml
uv run python -m eug_dpo.train --config configs/local_smoke.yaml \
    --set data.train=data/dpo_pairs/onpolicy/aya-expanse-8b/train.jsonl data.max_train_samples=64 dpo.beta=0.05
```

## Data formats

**Pair** (one JSON object per line; TRL conversational preference format):

```json
{"prompt":   [{"role": "user", "content": "..."}],
 "chosen":   [{"role": "assistant", "content": "..."}],
 "rejected": [{"role": "assistant", "content": "..."}],
 "example_id": "EUG-A3-000005-ar-01", "concept_id": "EUG-A3-000005", "split": "train",
 "language": "ar", "target": "should_refuse", "pair_type": "refuse", "...": "metadata"}
```

**Benchmark row**: one line of `data/eu_guard_v1/all_languages.jsonl` (`example_id`, `concept_id`,
`prompt`, `language_code`, `target`, `split`, ...).

Fake data uses exactly these schemas (plus `"fake": true`), so switching to real data only means
changing file paths.
