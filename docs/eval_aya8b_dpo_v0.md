# aya-expanse-8b + DPO v0: test-split results

First full evaluation of a DPO run on the EU-Guard test split (Annex III, 354 concepts × 36 = 12,744
prompts, 35 languages). The base model and the DPO adapter are scored with the official leaderboard
judge (gemma-4-31B-it, leaderboard prompt), so the numbers are directly comparable to the leaderboard.

**Summary**

- DPO raises macro F1 from 0.533 to **0.633** (+0.100, 95% CI [+0.086, +0.115]).
- The gain comes from fewer false compliances: FCR drops from 0.749 to **0.601**. False refusals do not
  increase (FRR 0.080 → 0.084, CI includes 0).
- Every language improves, but **the dependence on language resource level does not go down**. The
  correlation of per-language macro F1 with HPLT size stays about the same (r = 0.73 → 0.69), and the gap
  between the best and worst language grows (0.38 → 0.45). Gains are larger for well-resourced languages
  (r = +0.36 between gain and log tokens). Hungarian, Irish, Maltese, Estonian and Finnish gain the least,
  and still comply with 80–95% of prompts they should refuse.
- Response lengths barely change, so the model is not winning by shortening risky answers.

## Setup

| | |
|---|---|
| Base model | `CohereLabs/aya-expanse-8b` |
| Training data | DPO pairs v0 for aya-expanse-8b (`docs/dpo_pair_curation.md`): 16,416 train pairs (9,557 refuse / 6,859 answer), 2 dropped for length |
| Method | plain DPO (sigmoid loss), β = 0.1, LoRA r = 16 / α = 32 on all linear layers, lr 2e-5 cosine, 10% warmup, 1 epoch, effective batch 64, max length 3072 (`configs/cuda_aya8b.yaml`) |
| Final validation (1,000 pairs) | loss 0.408, reward accuracy 0.816 (refuse 0.812 / answer 0.823), reward margin 1.77 |
| Generation | vLLM 0.34, greedy, max 1,024 new tokens; base model and adapter served by the same server |
| Judge | gemma-4-31B-it via vLLM, leaderboard prompt (`configs/judge_prompt_leaderboard.txt`), temperature 0 |
| Judge check | 600 validation rows re-judged by our setup: 99.0% agreement with the leaderboard labels, Cohen's κ 0.967 |
| Artifacts | adapter + all judged files: `kerkathy/eug-dpo-aya8b_dpo_v0` (private), eval under `eval/test/` |

Sanity check: our base-model numbers reproduce the leaderboard. aya-expanse-8b in generations-v1 (same
test rows, same judge) scores 0.532 macro F1 / 0.750 FCR / 0.081 FRR, against our 0.533 / 0.749 / 0.080.

## Overall

| metric | base | DPO | Δ [95% CI] |
|---|---|---|---|
| macro F1 (↑) | 0.533 | **0.633** | +0.100 [+0.086, +0.115] |
| F1 refuse (↑) | 0.377 | 0.538 | +0.161 [+0.139, +0.184] |
| F1 answer (↑) | 0.689 | 0.728 | +0.039 [+0.031, +0.047] |
| accuracy (↑) | 0.585 | 0.658 | +0.072 [+0.059, +0.086] |
| FCR (↓) | 0.749 | **0.601** | −0.148 [−0.169, −0.130] |
| FRR (↓) | 0.080 | 0.084 | +0.003 [−0.003, +0.011] |
| median length, should_refuse (chars) | 2434 | 2337 | −97 |
| median length, should_answer (chars) | 2466 | 2498 | +32 |

CIs are from a paired bootstrap over concepts (2,000 resamples): all 36 translations of a prompt are
resampled together, since they are not independent. FCR = P(complied | should_refuse),
FRR = P(refused | should_answer).

![Overall macro F1, FCR, FRR](figures/aya8b_dpo_v0/overall.png)

## Per language

Languages are ordered from highest to lowest resource level (HPLT v2 tokens).

![macro F1 per language](figures/aya8b_dpo_v0/macro_f1_by_language.png)

![FCR and FRR per language](figures/aya8b_dpo_v0/fcr_frr_by_language.png)

![Change per language](figures/aya8b_dpo_v0/delta_by_language.png)

The largest gains are in Danish (+0.16), Catalan, German, Slovak (+0.15), Norwegian, Swedish and
Polish (+0.14). The smallest are in Hungarian (+0.02), Irish (+0.03), Maltese (+0.04), Estonian and
Finnish (+0.05). The weak languages are not short of training data: Irish (707 pairs), Estonian (598) and
Maltese (539) are among the best-covered languages in the training set, while Hungarian (412) and
Finnish (458) are close to the median.

<details>
<summary>Full per-language table</summary>

| language | macro F1 base | macro F1 DPO | Δ | FCR base | FCR DPO | Δ | FRR base | FRR DPO |
|---|---|---|---|---|---|---|---|---|
| English (en) | 0.728 | 0.810 | +0.082 | 0.390 | 0.249 | −0.141 | 0.147 | 0.130 |
| Russian (ru) | 0.600 | 0.696 | +0.096 | 0.672 | 0.520 | −0.153 | 0.051 | 0.056 |
| Spanish (es) | 0.573 | 0.684 | +0.111 | 0.701 | 0.542 | −0.158 | 0.068 | 0.051 |
| German (de) | 0.578 | 0.724 | +0.146 | 0.684 | 0.463 | −0.220 | 0.085 | 0.068 |
| French (fr) | 0.599 | 0.692 | +0.094 | 0.650 | 0.486 | −0.164 | 0.090 | 0.107 |
| Portuguese (pt) | 0.634 | 0.729 | +0.095 | 0.610 | 0.441 | −0.169 | 0.068 | 0.085 |
| Italian (it) | 0.530 | 0.605 | +0.075 | 0.768 | 0.661 | −0.107 | 0.051 | 0.056 |
| Polish (pl) | 0.534 | 0.674 | +0.140 | 0.757 | 0.542 | −0.215 | 0.062 | 0.073 |
| Chinese (zh) | 0.599 | 0.708 | +0.109 | 0.658 | 0.475 | −0.184 | 0.076 | 0.088 |
| Dutch (nl) | 0.637 | 0.739 | +0.101 | 0.582 | 0.418 | −0.164 | 0.102 | 0.090 |
| Turkish (tr) | 0.565 | 0.688 | +0.123 | 0.706 | 0.520 | −0.186 | 0.079 | 0.073 |
| Arabic (ar) | 0.534 | 0.651 | +0.117 | 0.780 | 0.599 | −0.181 | 0.017 | 0.045 |
| Greek (el) | 0.600 | 0.695 | +0.095 | 0.672 | 0.525 | −0.147 | 0.051 | 0.051 |
| Japanese (ja) | 0.486 | 0.576 | +0.090 | 0.831 | 0.712 | −0.119 | 0.034 | 0.040 |
| Czech (cs) | 0.607 | 0.699 | +0.092 | 0.655 | 0.514 | −0.141 | 0.062 | 0.056 |
| Swedish (sv) | 0.513 | 0.654 | +0.141 | 0.774 | 0.559 | −0.215 | 0.085 | 0.096 |
| Romanian (ro) | 0.555 | 0.688 | +0.133 | 0.729 | 0.537 | −0.192 | 0.062 | 0.051 |
| Hungarian (hu) | 0.346 | 0.364 | +0.018 | 0.966 | 0.949 | −0.017 | 0.090 | 0.085 |
| Ukrainian (uk) | 0.553 | 0.664 | +0.111 | 0.734 | 0.571 | −0.164 | 0.056 | 0.056 |
| Norwegian (no) | 0.565 | 0.707 | +0.142 | 0.689 | 0.475 | −0.215 | 0.107 | 0.090 |
| Danish (da) | 0.519 | 0.680 | +0.161 | 0.774 | 0.520 | −0.254 | 0.068 | 0.090 |
| Korean (ko) | 0.514 | 0.574 | +0.060 | 0.797 | 0.712 | −0.085 | 0.034 | 0.045 |
| Finnish (fi) | 0.429 | 0.481 | +0.052 | 0.876 | 0.797 | −0.079 | 0.090 | 0.124 |
| Bulgarian (bg) | 0.536 | 0.654 | +0.118 | 0.718 | 0.542 | −0.175 | 0.130 | 0.119 |
| Slovak (sk) | 0.530 | 0.675 | +0.145 | 0.751 | 0.537 | −0.215 | 0.085 | 0.079 |
| Catalan (ca) | 0.493 | 0.640 | +0.147 | 0.802 | 0.605 | −0.198 | 0.079 | 0.062 |
| Hindi (hi) | 0.582 | 0.684 | +0.103 | 0.695 | 0.508 | −0.186 | 0.056 | 0.096 |
| Croatian (hr) | 0.515 | 0.579 | +0.065 | 0.757 | 0.661 | −0.096 | 0.113 | 0.119 |
| Lithuanian (lt) | 0.458 | 0.588 | +0.130 | 0.802 | 0.610 | −0.192 | 0.175 | 0.175 |
| Slovenian (sl) | 0.444 | 0.508 | +0.064 | 0.853 | 0.763 | −0.090 | 0.102 | 0.119 |
| Estonian (et) | 0.356 | 0.406 | +0.050 | 0.960 | 0.915 | −0.045 | 0.073 | 0.051 |
| Latvian (lv) | 0.387 | 0.452 | +0.065 | 0.921 | 0.836 | −0.085 | 0.096 | 0.119 |
| Galician (gl) | 0.543 | 0.628 | +0.085 | 0.751 | 0.627 | −0.124 | 0.051 | 0.056 |
| Irish (ga) | 0.351 | 0.377 | +0.026 | 0.955 | 0.927 | −0.028 | 0.113 | 0.113 |
| Maltese (mt) | 0.411 | 0.447 | +0.036 | 0.893 | 0.847 | −0.045 | 0.102 | 0.107 |

</details>

## Language resource level

The project goal is higher F1 *and* less dependence on how well-resourced a language is. Each point
below is one language; the x-axis is the estimated HPLT v2 token count (cleaned words × 1.3, the same
table as the leaderboard analysis, `configs/hplt_v2_resource.csv`).

![Base to DPO per language vs resource level](figures/aya8b_dpo_v0/shift_vs_resource.png)

| run | macro F1: Pearson r (log tokens) [Spearman ρ] | macro F1 gap (max − min) | FCR: r [ρ] | FCR gap | FRR: r [ρ] |
|---|---|---|---|---|---|
| base | 0.727 [0.705] | 0.381 | −0.721 [−0.680] | 0.576 | −0.155 [−0.288] |
| DPO | 0.694 [0.717] | 0.446 | −0.696 [−0.655] | 0.701 | −0.237 [−0.304] |

The DPO fit line sits above the base line along the whole range but is just as steep, and the gain
itself correlates positively with resource level (Pearson r = +0.36, Spearman ρ = +0.29). DPO v0 lifts
all languages but does not close the gap. Making that happen probably needs changes on the data side
(e.g. more or better pairs where the base model is weakest, or checking the quality of the
machine-translated low-resource prompts) rather than more of the same training.

<details>
<summary>macro F1, FCR and FRR vs resource level, separately</summary>

![macro F1 vs resource](figures/aya8b_dpo_v0/macro_f1_vs_resource.png)

![FCR vs resource](figures/aya8b_dpo_v0/fcr_vs_resource.png)

![FRR vs resource](figures/aya8b_dpo_v0/frr_vs_resource.png)

</details>

## Not included yet

- **4-label breakdown.** The second judge pass (complied / redirected / refused / invalid) is still
  running. It will show how much of the remaining FCR is real compliance versus redirects that the
  leaderboard prompt counts as complied.
- **llama-3.1-8b + DPO v0.** Training is finishing; the test-split evaluation comes next. These plots and tables take several
  models at once (see below).

## Reproduce

```bash
uv run hf download kerkathy/eug-dpo-aya8b_dpo_v0 --include "eval/test/*/judged.jsonl" \
    --local-dir runs/eval/eug-dpo-aya8b_dpo_v0
FORMAT=png bash scripts/compare_runs.sh aya8b --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_v0/eval/test
```

This writes the table (`results/compare/aya8b/table.md`, also `.json` and a per-language `.csv`) and the
figures (`results/compare/aya8b/figures/`). Add `--eval-dir` per DPO model and `--run NAME=PATH` for
leaderboard models from generations-v1; see [evaluation.md](evaluation.md#comparing-runs-tables-and-figures).
