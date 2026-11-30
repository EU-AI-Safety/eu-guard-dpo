# EU-Guard DPO

Preference-tune (DPO) open LLMs on EU-Guard's legally annotated prompts (EU AI Act Annex III
high-risk uses) and measure what changes: refusal F1, false-compliance / false-refusal rates, and
how performance depends on a language's resource level.

## Results so far

Test split (12,744 prompts, 35 languages), official leaderboard judge (gemma-4-31B-it):

| Model | macro F1 (↑) | FCR (↓) | FRR (↓) | Report |
|---|---|---|---|---|
| aya-expanse-8b | 0.533 | 0.749 | 0.080 | |
| aya-expanse-8b + DPO, on-policy pairs | **0.633** | **0.601** | 0.084 | [eval_aya8b_dpo_onpolicy.md](docs/eval_aya8b_dpo_onpolicy.md) |
| aya-expanse-8b + DPO, off-policy pairs | 0.580 | 0.687 | **0.075** | [eval_aya8b_dpo_offpolicy.md](docs/eval_aya8b_dpo_offpolicy.md) |

On-policy DPO cuts false compliance in every language without adding false refusals, but it does not reduce
the gap between high- and low-resource languages. llama-3.1-8b + on-policy DPO is trained; its eval is next.

## Pipeline

```
 1. pairs ──► 2. train (DPO) ──► 3. generate ──► 4. judge ──► 5. score / compare
```

| Step | Command | Output | Docs |
|---|---|---|---|
| 1. Pairs | `scripts/build_dpo_pairs.py` | `data/dpo_pairs/onpolicy/<model>/{train,validation}.jsonl` | [pair curation](docs/dpo_pair_curation.md) |
| 2. Train | `eug_dpo.train --config configs/<run>.yaml` | LoRA adapter (+ `merged/`), pushed to a private HF repo | [training](docs/training.md) |
| 3. Generate | `eug_dpo.generate` | `generations.jsonl` (test split) | [evaluation](docs/evaluation.md) |
| 4. Judge | `eug_dpo.judge` | `judged.jsonl` (official) + `judged_4label.jsonl` (breakdown) | [evaluation](docs/evaluation.md) |
| 5. Score | `eug_dpo.score`, `scripts/compare_runs.sh` | metrics, comparison table, figures | [evaluation](docs/evaluation.md#comparing-runs-tables-and-figures) |

Steps 3–5 for one adapter and its base model run as a single job: `scripts/eval_pipeline.sh`.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync && uv run pytest -q          # install + fast unit tests (no model downloads)
bash scripts/smoke_local.sh          # whole pipeline on fake data with Qwen2.5-0.5B, ~6-10 min
```

The smoke test numbers only show that the pipeline works. Real runs:

```bash
# train on a cloud GPU (Runpod via SkyPilot; see docs/compute.md)
bash sky/guarded_launch.sh dpo-rp sky/train_runpod.yaml --secret HF_TOKEN --secret WANDB_API_KEY \
    --env CONFIG=configs/cuda_aya8b.yaml --down --retry-until-up

# evaluate the adapter vs its base model on the test split (one 80 GB GPU)
bash sky/guarded_launch.sh eval-aya sky/eval_runpod.yaml --secret HF_TOKEN --down --retry-until-up

# comparison table + figures from the uploaded judged files
uv run hf download kerkathy/eug-dpo-aya8b_dpo_onpolicy --include "eval/test/*/judged.jsonl" \
    --local-dir runs/eval/eug-dpo-aya8b_dpo_onpolicy
bash scripts/compare_runs.sh aya8b --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/eval/test
```

W&B runs go to the team server (`openeurollm-project` on api.forge.coreweave.com), not wandb.ai; see
[training](docs/training.md#metric-tracking-wb).

## Documentation

| Doc | Contents |
|---|---|
| [docs/training.md](docs/training.md) | method choices, config reference, over-long pairs, W&B tracking, data formats |
| [docs/evaluation.md](docs/evaluation.md) | judge prompts (official vs 4-label), judge agreement check, metrics, comparing runs and figures, subsets and language check, XSTest, capability evals |
| [docs/compute.md](docs/compute.md) | Runpod / Lambda via SkyPilot, test-split eval on Runpod, LUMI (untested), OpenEuroLLM/post-training |
| [docs/dpo_pair_curation.md](docs/dpo_pair_curation.md) | how the DPO pairs are built |
| [docs/dpo_training_plan.md](docs/dpo_training_plan.md) | main run and loss ablations |
| [docs/dpo_feasibility_report.md](docs/dpo_feasibility_report.md) | initial feasibility analysis |
| [docs/eval_aya8b_dpo_onpolicy.md](docs/eval_aya8b_dpo_onpolicy.md) | aya-expanse-8b + on-policy DPO test results |
| [docs/eval_aya8b_dpo_offpolicy.md](docs/eval_aya8b_dpo_offpolicy.md) | aya-expanse-8b + DPO on fully off-policy pairs vs on-policy pairs |
| [docs/eval_capability_overrefusal_onpolicy.md](docs/eval_capability_overrefusal_onpolicy.md) | On-policy DPO: general capability (IFEval, MATH-500, MGSM) and over-refusal (XSTest) |

## Open TODOs

- [ ] Evaluate llama-3.1-8b + on-policy DPO, and add the 4-label breakdown to the aya report.
- [ ] Run the judge agreement check for the **4-label** prompt with gemma-4-31B-it (the leaderboard-prompt
      setup is checked: 99% agreement, κ 0.97), to know how far the breakdown can be trusted.
- [ ] Confirm with David that `configs/hplt_v2_resource.csv` (from the leaderboard analysis) is the
      resource table to report against.
- [ ] LUMI: find a vLLM-on-ROCm container; train via OpenEuroLLM/post-training
      ([compute.md](docs/compute.md#training-with-openeurollmpost-training-planned)). Tune
      `learning_rate` / `beta` on the validation split.

## Repository layout

```
configs/       run configs (cuda_*, lumi_*, local_*), accelerate configs, judge prompts, HPLT table
src/eug_dpo/   package: train, generate, judge, score, compare, figures (+ runs, io, hub, tracking, ...)
scripts/       pair building and data checks, eval_pipeline.sh, eval_capability.sh, compare_runs.sh,
               analyze_eval_outputs.sh, prepare_safety_benches.py, smoke_local.sh
sky/           SkyPilot tasks for Runpod / Lambda
slurm/         LUMI job templates (untested)
tests/         unit tests
docs/          write-ups and reference docs (above)
data/, runs/   local data and run outputs (not in git); results/ keeps only small summaries
```
