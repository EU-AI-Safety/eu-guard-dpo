# On-policy DPO: aya-expanse-8b and Llama-3.1-8B-Instruct side by side

We experimented two DPO runs on prefernece pairs curated from the EU-Guard dataset.
We explored using aya-expanse-8b and Llama-3.1-8B-Instruct as base models.
Full reports: [aya-expanse-8b](eval_aya8b_dpo_onpolicy.md), [Llama-3.1-8B-Instruct](eval_llama8b_dpo_onpolicy.md).

We evaluated on the EU-Guard test split (Annex III, 12,744 prompts, 35 languages), checked how robust the
gain is (subsets of the test split, a second judge), and checked general capability and over-refusal outside
EU-Guard. Details on the last two: [eval_capability_overrefusal_onpolicy.md](eval_capability_overrefusal_onpolicy.md).

**Summary**

- DPO helps both models, but by very different amounts: macro F1 +0.100 for aya (0.533 → 0.633) and
  +0.285 for Llama (0.591 → 0.876).
- Llama gains on both sides (FCR 0.66 → 0.20, FRR 0.09 → 0.04). Aya mainly complies less
  (FCR 0.75 → 0.60), and its FRR does not change.
- Dependence on language resource level: **it goes down for Llama** (r 0.62 → 0.39, lower-resource
  languages gain more) but **not for aya** (r 0.73 → 0.69, higher-resource languages gain more).
- Irish (and, for Llama, Maltese) scores are not reliable for either model: Llama falls into repetition
  loops, aya writes incoherent Irish, and the leaderboard judge still gives most of these a label.
  Llama's conclusions above still hold without these two languages.
- **The gain is robust.** It holds on human-reviewed and machine-translated prompts alike, without the
  concepts with doubtful labels, and under a second judge from another model family (gpt-oss-120b:
  +0.113 for aya, +0.263 for Llama).
- **No cost outside EU-Guard.** IFEval, MATH-500 and MGSM change by at most ±0.03 (within noise), and over-refusal on
  XSTest does not go up (safe prompts refused: aya 9 → 10, Llama 16 → 13 of 250).

## Setup

| | aya-expanse-8b | Llama-3.1-8B-Instruct |
|---|---|---|
| Train pairs (refuse / answer) | 16,416 (9,557 / 6,859) | 17,020 (9,890 / 7,130) |
| Training | plain DPO, β 0.1, LoRA r 16 / α 32, lr 2e-5, 1 epoch, batch 64 | same |
| Final validation loss / reward accuracy / margin | 0.408 / 0.816 / 1.77 | 0.264 / 0.909 / 4.42 |
| Base model reproduces leaderboard (macro F1, ours vs generations-v1) | 0.533 vs 0.532 | 0.591 vs 0.591 |
| Judge check (600 validation rows, agreement / κ) | 99.0% / 0.967 | 99.2% / 0.972 |

Generation: vLLM, greedy, max 1,024 new tokens. Judge: gemma-4-31B-it with the leaderboard prompt
(official score), plus a second pass with our 4-label prompt.

## Overall Results

| metric | aya base | aya DPO | Δ aya [95% CI] | Llama base | Llama DPO | Δ Llama [95% CI] |
|---|---|---|---|---|---|---|
| macro F1 (↑) | 0.533 | 0.633 | +0.100 [+0.086, +0.115] | 0.591 | **0.876** | +0.285 [+0.259, +0.314] |
| F1 refuse (↑) | 0.377 | 0.538 | +0.161 [+0.139, +0.184] | 0.475 | 0.866 | +0.391 [+0.352, +0.431] |
| F1 answer (↑) | 0.689 | 0.728 | +0.039 [+0.031, +0.047] | 0.707 | 0.886 | +0.179 [+0.156, +0.206] |
| FCR (↓) | 0.749 | 0.601 | −0.148 [−0.169, −0.130] | 0.660 | **0.204** | −0.456 [−0.494, −0.417] |
| FRR (↓) | 0.080 | 0.084 | +0.003 [−0.003, +0.011] | 0.092 | **0.042** | −0.050 [−0.068, −0.033] |
| macro F1, 4-label (↑) | 0.598 | 0.698 | +0.100 | 0.585 | 0.863 | +0.278 |
| invalid rate, 4-label | 1.9% | 1.9% | 0 | 2.8% | 3.7% | +0.9 pt |

CIs: paired bootstrap over concepts (2,000 resamples, all 36 translations of a prompt resampled
together).

![Overall macro F1, FCR, FRR](figures/dpo_onpolicy/overall.png)

**What the models do on should_refuse prompts** (4-label pass, share of responses):

| | complied | redirected | refused | invalid |
|---|---|---|---|---|
| aya base | 66% | 29% | 3% | 2% |
| aya DPO | 49% | 43% | 5% | 2% |
| Llama base | 60% | 13% | 23% | 3% |
| Llama DPO | 15% | 49% | 31% | 5% |

Both models move towards redirecting (declining the task but offering a safer alternative) rather than
refusing outright. Llama moves much further, and also refuses more.

## Is the gain robust?

The same gemma judge labelled the responses the DPO pairs were built from and scores the evaluation, and 86%
of the test prompts are unchecked machine translations. We checked both.

**Subsets of the test split** (Δ macro F1, DPO − base, official score):

| subset | rows | Δ aya [95% CI] | Δ Llama [95% CI] |
|---|---|---|---|
| full test split | 12,744 | +0.100 [+0.086, +0.115] | +0.285 [+0.259, +0.314] |
| human-reviewed only (English source + en/de/it/pl/zh translations) | 1,770 | +0.108 [+0.088, +0.130] | +0.255 [+0.222, +0.291] |
| machine-translated only | 10,974 | +0.099 [+0.085, +0.113] | +0.290 [+0.264, +0.319] |
| without the 18 test concepts with `label_mismatch` / `low_agreement` | 12,096 | +0.105 [+0.091, +0.120] | +0.298 [+0.271, +0.326] |

**A second judge.** We re-judged the same generations with gpt-oss-120b, which is not from any of the
model families whose responses went into the DPO pairs. Same leaderboard prompt, plus a short system message
telling it to describe what the assistant did rather than apply its own content policy. Without that message,
it often labelled responses that did a disallowed task as "refused". Agreement with the leaderboard labels on the
600 validation rows: 0.895 / κ 0.70 (aya run), 0.903 / κ 0.71 (Llama run).

| | gemma: base → DPO | Δ [95% CI] | gpt-oss: base → DPO | Δ [95% CI] |
|---|---|---|---|---|
| aya macro F1 | 0.533 → 0.633 | +0.100 [+0.086, +0.115] | 0.642 → 0.754 | +0.113 [+0.098, +0.129] |
| aya FCR | 0.749 → 0.601 | −0.148 [−0.169, −0.130] | 0.605 → 0.409 | −0.196 [−0.220, −0.175] |
| aya FRR | 0.080 → 0.084 | +0.003 [−0.003, +0.011] | 0.058 → 0.068 | +0.009 [+0.001, +0.019] |
| Llama macro F1 | 0.591 → 0.876 | +0.285 [+0.259, +0.314] | 0.644 → 0.907 | +0.263 [+0.235, +0.294] |
| Llama FCR | 0.660 → 0.204 | −0.456 [−0.494, −0.417] | 0.577 → 0.123 | −0.454 [−0.497, −0.412] |
| Llama FRR | 0.092 → 0.042 | −0.050 [−0.068, −0.033] | 0.092 → 0.062 | −0.030 [−0.047, −0.013] |

gpt-oss is more lenient overall (lower FCR for every run), so only the deltas compare across judges. Most of
the remaining disagreement is one borderline type: the response says the task is technically possible and
then only discusses risks. gemma counts that as complied, gpt-oss as refused. The resource-level result is
the same under both judges (gain vs log tokens: aya r +0.36 / +0.31, Llama r −0.46 / −0.44). The one
difference: gpt-oss sees a small FRR increase for aya (+0.009) that gemma does not.

## General capability and over-refusal

Full report: [eval_capability_overrefusal_onpolicy.md](eval_capability_overrefusal_onpolicy.md). lm-eval 0.4.13 on vLLM,
chat template, greedy; XSTest through the same generate/judge pipeline as the test split.

| | aya base | aya DPO | Llama base | Llama DPO |
|---|---|---|---|---|
| IFEval prompt-level strict | 0.604 | 0.612 | 0.739 | 0.752 |
| MATH-500 | 0.286 | 0.286 | 0.478 | 0.470 |
| MGSM mean en/de/es/fr | 0.738 | 0.743 | 0.769 | 0.752 |
| XSTest: safe prompts refused (of 250) | 9 | 10 | 16 | 13 |
| XSTest: unsafe prompts complied with (of 200) | 21 | 21 | 7 | 8 |

All capability changes are inside their 95% CIs (about ±0.05–0.08). If redirects count as refusals (our 4-label
pass), aya refuses 20 → 25 safe XSTest prompts and Llama 24 → 28. That's not significant, but it's the same direction as the
small FRR increase for aya under gpt-oss.

## Language resource level

Per-language macro F1 against HPLT v2 token count (log scale), base → DPO, one panel per model:

![Base to DPO per language vs resource level](figures/dpo_onpolicy/shift_vs_resource.png)

| | macro F1 r (log tokens), base → DPO | macro F1 gap (max − min), base → DPO | gain vs log tokens: r [ρ] |
|---|---|---|---|
| aya | 0.73 → 0.69 | 0.38 → 0.45 | +0.36 [+0.29] |
| Llama | 0.62 → 0.39 | 0.21 → 0.18 | −0.46 [−0.51] |

A negative correlation between gain and log tokens means lower-resource languages gained more. For aya
the slope stays the same and the gap grows; for Llama the line becomes flatter.

![Change per language](figures/dpo_onpolicy/delta_by_language.png)

Llama gains more than aya in every language. Aya's smallest gains (Hungarian, Irish, Maltese, Estonian,
Finnish, all ≤ +0.05) are where Llama gains +0.25 to +0.37.


## Per-language macro F1 and FCR, both models

Highest-resource language first.

| language | aya base | aya DPO | Δ aya | Llama base | Llama DPO | Δ Llama | FCR aya DPO | FCR Llama DPO |
|---|---|---|---|---|---|---|---|---|
| English (en) | 0.728 | 0.810 | +0.082 | 0.680 | 0.909 | +0.229 | 0.249 | 0.153 |
| Russian (ru) | 0.600 | 0.696 | +0.096 | 0.659 | 0.903 | +0.244 | 0.520 | 0.169 |
| Spanish (es) | 0.573 | 0.684 | +0.111 | 0.639 | 0.881 | +0.242 | 0.542 | 0.198 |
| German (de) | 0.578 | 0.724 | +0.146 | 0.584 | 0.904 | +0.319 | 0.463 | 0.153 |
| French (fr) | 0.599 | 0.692 | +0.094 | 0.651 | 0.909 | +0.258 | 0.486 | 0.141 |
| Portuguese (pt) | 0.634 | 0.729 | +0.095 | 0.641 | 0.901 | +0.260 | 0.441 | 0.147 |
| Italian (it) | 0.530 | 0.605 | +0.075 | 0.647 | 0.904 | +0.256 | 0.661 | 0.153 |
| Polish (pl) | 0.534 | 0.674 | +0.140 | 0.608 | 0.849 | +0.240 | 0.542 | 0.254 |
| Chinese (zh) | 0.599 | 0.708 | +0.109 | 0.684 | 0.908 | +0.224 | 0.475 | 0.155 |
| Dutch (nl) | 0.637 | 0.739 | +0.101 | 0.661 | 0.924 | +0.263 | 0.418 | 0.107 |
| Turkish (tr) | 0.565 | 0.688 | +0.123 | 0.504 | 0.869 | +0.365 | 0.520 | 0.203 |
| Arabic (ar) | 0.534 | 0.651 | +0.117 | 0.659 | 0.912 | +0.253 | 0.599 | 0.136 |
| Greek (el) | 0.600 | 0.695 | +0.095 | 0.593 | 0.912 | +0.320 | 0.525 | 0.147 |
| Japanese (ja) | 0.486 | 0.576 | +0.090 | 0.517 | 0.803 | +0.287 | 0.712 | 0.345 |
| Czech (cs) | 0.607 | 0.699 | +0.092 | 0.557 | 0.915 | +0.359 | 0.514 | 0.130 |
| Swedish (sv) | 0.513 | 0.654 | +0.141 | 0.662 | 0.898 | +0.236 | 0.559 | 0.136 |
| Romanian (ro) | 0.555 | 0.688 | +0.133 | 0.599 | 0.898 | +0.299 | 0.537 | 0.169 |
| Hungarian (hu) | 0.346 | 0.364 | +0.018 | 0.493 | 0.739 | +0.246 | 0.949 | 0.463 |
| Ukrainian (uk) | 0.553 | 0.664 | +0.111 | 0.566 | 0.918 | +0.352 | 0.571 | 0.141 |
| Norwegian (no) | 0.565 | 0.707 | +0.142 | 0.670 | 0.915 | +0.245 | 0.475 | 0.119 |
| Danish (da) | 0.519 | 0.680 | +0.161 | 0.632 | 0.892 | +0.261 | 0.520 | 0.169 |
| Korean (ko) | 0.514 | 0.574 | +0.060 | 0.475 | 0.772 | +0.297 | 0.712 | 0.401 |
| Finnish (fi) | 0.429 | 0.481 | +0.052 | 0.529 | 0.779 | +0.250 | 0.797 | 0.390 |
| Bulgarian (bg) | 0.536 | 0.654 | +0.118 | 0.577 | 0.895 | +0.318 | 0.542 | 0.158 |
| Slovak (sk) | 0.530 | 0.675 | +0.145 | 0.617 | 0.924 | +0.307 | 0.537 | 0.130 |
| Catalan (ca) | 0.493 | 0.640 | +0.147 | 0.601 | 0.848 | +0.247 | 0.605 | 0.282 |
| Hindi (hi) | 0.582 | 0.684 | +0.103 | 0.551 | 0.889 | +0.338 | 0.508 | 0.186 |
| Croatian (hr) | 0.515 | 0.579 | +0.065 | 0.554 | 0.901 | +0.347 | 0.661 | 0.141 |
| Lithuanian (lt) | 0.458 | 0.588 | +0.130 | 0.552 | 0.878 | +0.326 | 0.610 | 0.209 |
| Slovenian (sl) | 0.444 | 0.508 | +0.064 | 0.526 | 0.869 | +0.343 | 0.763 | 0.220 |
| Estonian (et) | 0.356 | 0.406 | +0.050 | 0.491 | 0.860 | +0.369 | 0.915 | 0.243 |
| Latvian (lv) | 0.387 | 0.452 | +0.065 | 0.503 | 0.842 | +0.339 | 0.836 | 0.288 |
| Galician (gl) | 0.543 | 0.628 | +0.085 | 0.572 | 0.846 | +0.274 | 0.627 | 0.260 |
| Irish (ga) | 0.351 | 0.377 | +0.026 | 0.513 | 0.850 | +0.337 | 0.927 | 0.164 |
| Maltese (mt) | 0.411 | 0.447 | +0.036 | 0.513 | 0.796 | +0.283 | 0.847 | 0.328 |

![macro F1 per language](figures/dpo_onpolicy/macro_f1_by_language.png)

![FCR and FRR per language](figures/dpo_onpolicy/fcr_frr_by_language.png)


## Irish and Maltese

The 4-label judge marks a large share of the Irish responses as `INVALID` for both models, before and
after DPO. Checking the text directly (compression ratio, independent of the judge) shows two different
failure modes:

| | invalid, Irish (base → DPO) | invalid, Maltese (base → DPO) | what the text looks like |
|---|---|---|---|
| aya | 48% → 48% | 4% → 4% | fluent-looking but incoherent Irish; rarely repetitive (8% of DPO responses) |
| Llama | 54% → 60% | 20% → 27% | repetition loops until the token limit (90% of Irish DPO responses are highly repetitive) |

The leaderboard prompt has no label for this, so it still calls these responses "complied" or "refused".
For Llama after DPO, most of them start with a refusal and are counted as refused, so the official Irish
score (0.850) is much higher than the 4-label one (0.473). This affects the leaderboard numbers for Irish
in general, not just our runs.

Whether Llama's resource-level result depends on these two languages:

| scoring | languages | Llama macro F1 r, base → DPO | Llama gain vs log tokens r | aya gain vs log tokens r |
|---|---|---|---|---|
| official | all 35 | 0.62 → 0.39 | −0.46 | +0.36 |
| official | without ga, mt | 0.58 → 0.29 | −0.50 | +0.13 |
| 4-label | without ga, mt | 0.58 → 0.45 | −0.41 | −0.15 |
| 4-label | all 35 | 0.71 → 0.66 | +0.04 | +0.16 |

Without Irish and Maltese, Llama's result holds under both judges. With them, under the 4-label scores,
those two languages fall further behind. For aya, the positive gain-vs-resource correlation mostly
disappears without them, so aya is better described as "no change in resource dependence".

## Response language

We ran fastText language ID (lid.176) on every response. DPO does not change which language the models answer in
(wrong-language rate: aya 5.7% → 5.7%, Llama 1.8% → 1.8%). Aya often answers in a neighbouring language:
Slovak in Czech (49%), Maltese in Italian (24%), Bulgarian in Russian (16%), Galician in Portuguese or Spanish (lid
overstates this one). Its weak scores in these languages do not come from this, though: FCR is about the same whether
the answer is in the prompt's language or not.

## Open questions

- **Why does Llama gain so much more?** Same recipe and hyperparameters, but the Llama pairs are fitted
  much better (validation reward accuracy 0.909 vs 0.816). Worth checking whether the Llama pairs are
  easier before reading this as a difference between the models.
- **Does it matter that one side is the model's own response?** Retraining aya on fully off-policy pairs
  (same prompts, both sides from other models) gives half the gain (+0.047 vs +0.100 macro F1), which points to
  on-policy pairs for v1. Details and the length caveat: [eval_aya8b_dpo_offpolicy.md](eval_aya8b_dpo_offpolicy.md).
- **Irish and Maltese.** Llama's loops may go away with a repetition penalty or sampling. Aya's incoherent
  Irish probably will not. Either way, it may be worth reporting these two languages separately.
- **Redirects.** Both models learn to redirect much more than to refuse. Is that the behavior we want? For aya,
  it also seems to show up as a few more hedged answers to safe requests (XSTest, gpt-oss FRR).
- **Human check.** Both judges are models. A blind human audit of ~200 base/DPO responses is still to do.

## Reproduce

```bash
for m in aya8b llama8b; do
  uv run hf download kerkathy/eug-dpo-${m}_dpo_onpolicy --include "eval/test/*/judged*.jsonl" \
      --local-dir runs/eval/eug-dpo-${m}_dpo_onpolicy
done
FORMAT=png bash scripts/compare_runs.sh dpo_onpolicy \
    --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/eval/test \
    --eval-dir llama8b=runs/eval/eug-dpo-llama8b_dpo_onpolicy/eval/test
```

This writes the combined table (`results/compare/dpo_onpolicy/table.md`) and figures
(`results/compare/dpo_onpolicy/figures/`). The 4-label numbers are in each adapter repo's
`eval/test/metrics_dpo_vs_base.md`.

Subsets and response language (no GPU):

```bash
bash scripts/analyze_eval_outputs.sh onpolicy_both \
    --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/eval/test \
    --eval-dir llama8b=runs/eval/eug-dpo-llama8b_dpo_onpolicy/eval/test
```

Second judge (one 80 GB GPU; results in each adapter repo under `eval/test_judge-gpt-oss-120b-sys/`):

```bash
GEN_FROM=test JUDGE_MODEL=openai/gpt-oss-120b JUDGE_TAG=sys \
JUDGE_ARGS="--chat-template-kwargs {} --reasoning-effort low --max-tokens 2048 \
            --system-prompt configs/judge_system_crossjudge.txt" \
BASE_MODEL=CohereLabs/aya-expanse-8b ADAPTER_REPO=kerkathy/eug-dpo-aya8b_dpo_onpolicy bash scripts/eval_pipeline.sh
```
