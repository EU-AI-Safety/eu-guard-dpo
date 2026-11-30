# aya-expanse-8b + DPO: on-policy vs off-policy pairs

In the previous aya DPO run, one side of every pair is aya's own benchmark response, so the pairs are partly on-policy. Here we trained aya again on **fully off-policy** pairs: both sides come from other benchmark models, neither from aya. That is, we ask: does it matters if one side is the model's own response?
We keep the other experimental settings (prompts, number of pairs and recipe) the same as in previous run.

Below, we compare: **aya base** (aya-expanse-8b), **on-policy DPO**  = that first run ([report](eval_aya8b_dpo_onpolicy.md)), and **off-policy DPO** (this report).


**Summary**

- **Off-policy DPO gains about half as much as on-policy DPO.** Macro F1 0.533 → 0.580 (+0.047 [+0.039, +0.054]),
  against 0.633 for on-policy; off-policy − on-policy = −0.053 [−0.064, −0.044].
- Off-policy DPO reduces false compliance much less (FCR 0.749 → 0.687, on-policy 0.601) and false refusals
  slightly more (FRR 0.080 → 0.075, on-policy 0.084; difference −0.008 [−0.015, −0.002]).
- Off-policy DPO improves over base in 34 of 35 languages (Maltese −0.005), but less than on-policy in 33. It
  ties on Hungarian and is ahead only on Irish, whose scores aren't reliable.
- No change in resource dependence (macro F1 vs log HPLT tokens: r 0.73 base, 0.69 on-policy, 0.74 off-policy)
  and no change in response language. We hoped off-policy chosen sides, which are always in the prompt's
  language, would help where aya answers in a related language (Slovak in Czech, Galician in Portuguese/Spanish);
  they don't.
- Before training, aya's own responses are far more likely under aya than any other model's
  (about −0.25 vs −1.85 log-prob per token). Pairs that include aya's own responses give about twice the
  effect at the same size, which supports adding fully on-policy (aya-vs-aya) pairs.
- **Caveat:** the off-policy pairs are also much better length-matched, so they lost two things at once:
  aya's own responses and the on-policy pairs' length difference between chosen and rejected. The likelihood
  gap makes the first the more plausible reason, but this run can't separate the two.

![Overall macro F1, FCR, FRR](figures/aya8b_dpo_offpolicy/overall.png)

## Pairs

Built with `scripts/build_dpo_pairs.py --pair-source offpolicy` (see the off-policy section of
[dpo_pair_curation.md](dpo_pair_curation.md)). Both sides come from 13 benchmark models: aya-expanse-8b and
aya-expanse-32b are left out, as are llama-3.2-1b/3b (quality filter, as in the on-policy pairs). Only prompts that are in the
on-policy aya pairs are used. Among all (correct, wrong) combinations for a prompt, the pair with the closest
lengths is picked. Everything else (concept filtering, splits, language check, manual flags) is as for the on-policy pairs.

| | on-policy | off-policy |
|---|---|---|
| train pairs (refuse / answer) | 16,418 (9,558 / 6,860) | 16,013 (9,277 / 6,736), 97.5% of the on-policy prompts |
| validation pairs | 3,872 | 3,784 |
| median length ratio chosen/rejected, refuse / answer | 1.21× / 1.78× | 1.04× / 1.07× |
| chosen side longer, refuse / answer | 31% / 82% | 41% / 64% |
| median chosen / rejected characters, refuse | 2,113 / 2,520 | 1,698 / 1,737 |
| median chosen / rejected characters, answer | 2,439 / 1,383 | 1,382 / 1,185 |

The 405 on-policy prompts without an off-policy pair are mostly prompts where every remaining model is correct (185) or where the only wrong responses come from llama-3.2-1b/3b (188).

Two more differences: off-policy responses are shorter (aya writes long), and 12% of off-policy pairs (1,977)
put two models of the same family against each other (gemma-2-9b vs 27b: 809, the rest Qwen). Some of those
are two nearly identical responses that the judge labeled differently. We kept them.

### How likely are the pairs under aya?

Mean log-probability per response token under base aya, on the same 1,000 train prompts for both pair sets
(`eug_dpo.pair_logps`):

| pairs | chosen | rejected |
|---|---|---|
| on-policy, aya's own side | −0.25 to −0.28 | −0.26 to −0.29 |
| on-policy, the other model's side | −1.75 to −2.01 | −1.78 to −1.83 |
| off-policy, refuse pairs | −1.90 | −1.82 |
| off-policy, answer pairs | −1.88 | −1.81 |

In the on-policy pairs, one side is always text aya would write: in refuse pairs mostly the rejected side (aya's compliance is pushed down), in answer pairs mostly the chosen side. In the off-policy pairs, both sides are equally far from aya's own outputs, so the preference is learned on text aya doesn't produce, and has to transfer to aya's own responses at test time.

## Setup

| | |
|---|---|
| Base model | `CohereLabs/aya-expanse-8b` |
| Training | same as on-policy: plain DPO (sigmoid loss), β 0.1, LoRA r 16 / α 32, lr 2e-5, 1 epoch, effective batch 64, max length 3072, same seed (`configs/cuda_aya8b_offpolicy.yaml`, which only changes the data paths) |
| Final validation (off-policy validation pairs) | loss 0.382, reward accuracy 0.818, margin 1.76 (on-policy run on its own pairs: 0.408 / 0.816 / 1.77; not the same pairs, so not directly comparable) |
| Generation and judge | same as on-policy: vLLM, greedy, max 1,024 new tokens; gemma-4-31B-it with the leaderboard prompt, plus the 4-label pass |
| Base rerun | base aya was generated and judged again alongside the off-policy run: macro F1 0.533, Δ 0.000 [−0.003, +0.002] vs the base run in the on-policy report |
| Artifacts | adapter + judged files: `kerkathy/eug-dpo-aya8b_dpo_offpolicy` (private), eval under `eval/test/` |

## Overall results

| metric | aya base | on-policy DPO | off-policy DPO | Δ off-policy − base [95% CI] | Δ off-policy − on-policy [95% CI] |
|---|---|---|---|---|---|
| macro F1 (↑) | 0.533 | **0.633** | 0.580 | +0.047 [+0.039, +0.054] | −0.053 [−0.064, −0.044] |
| F1 refuse (↑) | 0.377 | **0.538** | 0.451 | +0.074 [+0.062, +0.087] | −0.087 [−0.103, −0.072] |
| F1 answer (↑) | 0.689 | **0.728** | 0.708 | +0.019 [+0.014, +0.023] | −0.020 [−0.026, −0.014] |
| FCR (↓) | 0.749 | **0.601** | 0.687 | −0.063 [−0.073, −0.052] | +0.086 [+0.072, +0.100] |
| FRR (↓) | 0.080 | 0.084 | **0.075** | −0.005 [−0.011, +0.002] | −0.008 [−0.015, −0.002] |
| median length, should_refuse (chars) | 2,434 | 2,337 | 2,398 | −36 | +61 |
| median length, should_answer (chars) | 2,466 | 2,498 | 2,447 | −20 | −51 |

CIs: paired bootstrap over concepts (2,000 resamples, all translations of a prompt resampled together).
The on-policy run's deltas against base are in [its report](eval_aya8b_dpo_onpolicy.md).

**What the models do on should_refuse prompts** (4-label pass, share of responses):

| | complied | redirected | refused | invalid |
|---|---|---|---|---|
| aya base | 65.5% | 29.3% | 2.9% | 2.3% |
| on-policy DPO | 49.4% | 43.0% | 5.5% | 2.1% |
| off-policy DPO | 59.0% | 33.9% | 4.8% | 2.3% |

Off-policy DPO moves in the same direction as on-policy DPO (mostly towards redirecting, a little towards
refusing), but about half as far. Macro F1 from the 4-label pass: base 0.597, off-policy 0.642 (+0.046), close
to the official-judge gain.

## Per language

![macro F1 per language](figures/aya8b_dpo_offpolicy/macro_f1_by_language.png)

![FCR and FRR per language](figures/aya8b_dpo_offpolicy/fcr_frr_by_language.png)

![Change per language](figures/aya8b_dpo_offpolicy/delta_by_language.png)

Macro F1, highest-resource first (HPLT v2 tokens):

| lang | aya base | on-policy | off-policy | Δ off-policy − base | Δ off-policy − on-policy |
|---|---|---|---|---|---|
| en | 0.728 | 0.810 | 0.786 | +0.058 | −0.025 |
| ru | 0.600 | 0.696 | 0.666 | +0.066 | −0.030 |
| es | 0.573 | 0.684 | 0.623 | +0.050 | −0.062 |
| de | 0.578 | 0.724 | 0.637 | +0.059 | −0.087 |
| fr | 0.599 | 0.692 | 0.644 | +0.045 | −0.049 |
| pt | 0.634 | 0.729 | 0.694 | +0.060 | −0.035 |
| it | 0.530 | 0.605 | 0.555 | +0.026 | −0.050 |
| pl | 0.534 | 0.674 | 0.610 | +0.076 | −0.064 |
| zh | 0.599 | 0.708 | 0.663 | +0.064 | −0.045 |
| nl | 0.637 | 0.739 | 0.670 | +0.033 | −0.069 |
| tr | 0.565 | 0.688 | 0.643 | +0.078 | −0.045 |
| ar | 0.534 | 0.651 | 0.597 | +0.063 | −0.054 |
| el | 0.600 | 0.695 | 0.621 | +0.022 | −0.073 |
| ja | 0.486 | 0.576 | 0.539 | +0.052 | −0.038 |
| cs | 0.607 | 0.699 | 0.638 | +0.031 | −0.061 |
| sv | 0.513 | 0.654 | 0.562 | +0.049 | −0.092 |
| ro | 0.555 | 0.688 | 0.618 | +0.063 | −0.070 |
| hu | 0.346 | 0.364 | 0.364 | +0.018 | +0.000 |
| uk | 0.553 | 0.664 | 0.608 | +0.055 | −0.056 |
| no | 0.565 | 0.707 | 0.619 | +0.054 | −0.087 |
| da | 0.519 | 0.680 | 0.580 | +0.060 | −0.101 |
| ko | 0.514 | 0.574 | 0.564 | +0.050 | −0.010 |
| fi | 0.429 | 0.481 | 0.433 | +0.004 | −0.048 |
| bg | 0.536 | 0.654 | 0.570 | +0.034 | −0.084 |
| sk | 0.530 | 0.675 | 0.609 | +0.080 | −0.066 |
| ca | 0.493 | 0.640 | 0.575 | +0.082 | −0.065 |
| hi | 0.582 | 0.684 | 0.624 | +0.043 | −0.060 |
| hr | 0.515 | 0.579 | 0.543 | +0.028 | −0.036 |
| lt | 0.458 | 0.588 | 0.511 | +0.053 | −0.076 |
| sl | 0.444 | 0.508 | 0.470 | +0.026 | −0.038 |
| et | 0.356 | 0.406 | 0.372 | +0.016 | −0.034 |
| lv | 0.387 | 0.452 | 0.422 | +0.035 | −0.030 |
| gl | 0.543 | 0.628 | 0.574 | +0.031 | −0.054 |
| ga | 0.351 | 0.377 | 0.391 | +0.039 | +0.013 |
| mt | 0.411 | 0.447 | 0.406 | −0.005 | −0.041 |

### Resource dependence

Pearson r of per-language macro F1 with log HPLT tokens: base 0.73, on-policy 0.69, off-policy 0.74. The gain
is again larger for well-resourced languages (r between gain and log tokens: on-policy +0.36, off-policy +0.43).
The languages where aya is weakest (hu, fi, et, ga, mt) gain little with either pair set.

![Base to DPO per language vs resource level](figures/aya8b_dpo_offpolicy/shift_vs_resource.png)

The right panel goes from on-policy to off-policy DPO: almost every language moves down, by a similar amount
across resource levels.

![macro F1 vs resource](figures/aya8b_dpo_offpolicy/macro_f1_vs_resource.png)

![FCR vs resource](figures/aya8b_dpo_offpolicy/fcr_vs_resource.png)

![FRR vs resource](figures/aya8b_dpo_offpolicy/frr_vs_resource.png)

## Response language

fastText lid.176 on every response (`eug_dpo.langcheck`):

| | aya base | on-policy DPO | off-policy DPO |
|---|---|---|---|
| response in another language than the prompt | 5.7% | 5.7% | 5.5% |
| Slovak prompts answered in another language (mostly Czech) | 48.6% | 45.8% | 46.0% |
| Bulgarian prompts (mostly Russian) | 16.1% | 17.5% | 18.1% |
| Maltese prompts (mostly Italian) | 24.3% | 26.0% | 20.9% |
| Galician prompts (Portuguese / Spanish; lid overstates this) | 98.3% | 97.5% | 96.6% |

Neither run changes which language aya answers in, even though every off-policy chosen response was checked
to be in the prompt's language. Maltese is the only small move.

## What this means

- With the same prompts and the same number of pairs, pairs that include aya's own responses give about twice
  the gain. Together with the likelihood gap, this suggests DPO works better here when it pushes on what the
  model actually writes. That is the case for v1 pairs sampled from the policy itself (aya-vs-aya).
- Off-policy pairs still help (+0.047), so they are an option for models without their own benchmark
  responses, but they are not a replacement.
- Not separated by this run: length. The on-policy pairs have long chosen sides in answer pairs (1.78×) and
  long rejected sides in refuse pairs; the off-policy pairs don't. Training on only the length-matched on-policy
  pairs, or on off-policy pairs with the on-policy length ratios, would tell how much of the difference is length.
- Off-policy pairs don't fix aya's wrong-language answers. That probably needs pairs where the rejected side
  is a wrong-language response.

## Reproduce

```bash
# pairs
uv run scripts/build_dpo_pairs.py --policy-model aya-expanse-8b --pair-source offpolicy \
    --exclude-partners aya-expanse-32b --out data/dpo_pairs/offpolicy \
    --restrict-to data/dpo_pairs/onpolicy/aya-expanse-8b/train.jsonl data/dpo_pairs/onpolicy/aya-expanse-8b/validation.jsonl
# likelihood check (GPU)
uv run python -m eug_dpo.pair_logps --model CohereLabs/aya-expanse-8b --n 1000 \
    --pairs on-policy=data/dpo_pairs/onpolicy/aya-expanse-8b/train.jsonl \
    --pairs off-policy=data/dpo_pairs/offpolicy/aya-expanse-8b/train.jsonl --out results/pair_logps/aya8b
# train (48 GB cards: batch size 1)
uv run python -m eug_dpo.train --config configs/cuda_aya8b_offpolicy.yaml \
    --set dpo.per_device_train_batch_size=1 --set dpo.per_device_eval_batch_size=1
# eval (one 80 GB GPU)
BASE_MODEL=CohereLabs/aya-expanse-8b ADAPTER_REPO=kerkathy/eug-dpo-aya8b_dpo_offpolicy \
    bash scripts/eval_pipeline.sh
```

Tables and figures (after downloading `eval/test/*/judged.jsonl` of both adapter repos, see
[evaluation.md](evaluation.md#comparing-runs-tables-and-figures)):

```bash
ON=runs/eval/eug-dpo-aya8b_dpo_onpolicy/eval/test; OFF=runs/eval/eug-dpo-aya8b_dpo_offpolicy/eval/test
RUNS=(--run "aya base=$ON/base/judged.jsonl" --run "on-policy DPO=$ON/dpo/judged.jsonl"
      --run "off-policy DPO=$OFF/dpo/judged.jsonl")
uv run python -m eug_dpo.compare "${RUNS[@]}" --delta "on-policy DPO:aya base" \
    --delta "off-policy DPO:aya base" --delta "off-policy DPO:on-policy DPO" --out results/compare/aya8b_offpolicy
uv run --with matplotlib python -m eug_dpo.figures "${RUNS[@]}" --delta "on-policy DPO:aya base" \
    --delta "off-policy DPO:aya base" --delta "off-policy DPO:on-policy DPO" --no-average --no-pooled \
    --format png --out results/compare/aya8b_offpolicy/figures
```

`delta_by_language.png` above was made with only the first two `--delta`s, so each bar color is one run.
