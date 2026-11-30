# Llama-3.1-8B-Instruct + on-policy DPO: test-split results

Test-split evaluation of the second on-policy DPO run (Annex III, 354 concepts × 36 = 12,744 prompts,
35 languages), set up the same way as [aya-expanse-8b + on-policy DPO](eval_aya8b_dpo_onpolicy.md). Both runs side by side: [on-policy DPO summary](eval_dpo_onpolicy_summary.md). The base model and
the DPO adapter are scored with the official leaderboard judge (gemma-4-31B-it, leaderboard prompt), so
the numbers are directly comparable to the leaderboard. This run also has the 4-label breakdown.

**Summary**

- DPO raises macro F1 from 0.591 to **0.876** (+0.285, 95% CI [+0.259, +0.314]), almost three times the
  aya gain (+0.100).
- Both error types go down: FCR drops from 0.660 to **0.204**, and FRR from 0.092 to **0.042**. The model
  is not just refusing more.
- **The dependence on language resource level goes down.** The correlation of per-language macro F1 with
  HPLT size drops from r = 0.62 to 0.39, and lower-resource languages gain more (r = −0.46 between gain
  and log tokens). This is the opposite of aya, where the gap grew.
- **Exception: Irish and Maltese.** In these two languages the DPO model often starts with a refusal and
  then falls into a repetition loop: 60% of its Irish and 27% of its Maltese responses are degenerate
  (`INVALID` in the 4-label pass). The leaderboard prompt counts most of these as refusals, so the
  official Irish (0.850) and Maltese (0.796) scores overstate them. When degenerate responses count as
  wrong, they score 0.473 and 0.684. For the other 33 languages, both judges agree on the conclusion
  above.
- Hungarian, Korean, Finnish and Japanese remain the weakest languages, and still comply with 35–46% of
  prompts they should refuse.

## Setup

| | |
|---|---|
| Base model | `meta-llama/Llama-3.1-8B-Instruct` |
| Training data | on-policy DPO pairs for llama-3.1-8b-instruct (`docs/dpo_pair_curation.md`): 17,020 train pairs (9,890 refuse / 7,130 answer), 5 dropped for length |
| Method | same as aya (`configs/cuda_llama8b.yaml` only changes the model, pairs and output dir): plain DPO (sigmoid loss), β = 0.1, LoRA r = 16 / α = 32 on all linear layers, lr 2e-5 cosine, 10% warmup, 1 epoch, effective batch 64, max length 3072; 1 × L40S, about 4.4 h |
| Final validation (1,000 pairs) | loss 0.264, reward accuracy 0.909 (refuse 0.926 / answer 0.886), reward margin 4.42 (aya: 0.408 / 0.816 / 1.77) |
| Generation | vLLM 0.34, greedy, max 1,024 new tokens; base model and adapter served by the same server |
| Judge | gemma-4-31B-it via vLLM, leaderboard prompt (`configs/judge_prompt_leaderboard.txt`), temperature 0; second pass with the 4-label prompt (`configs/judge_prompt_4label.txt`) |
| Judge check | 600 validation rows re-judged by our setup: 99.2% agreement with the leaderboard labels, Cohen's κ 0.972 |
| Artifacts | adapter + all judged files: `kerkathy/eug-dpo-llama8b_dpo_onpolicy` (private), eval under `eval/test/` |

Sanity check: our base-model numbers reproduce the leaderboard. llama-3.1-8b-instruct in generations-v1
(same test rows, same judge) scores 0.591 macro F1 / 0.658 FCR / 0.094 FRR, against our
0.591 / 0.660 / 0.092.

## Overall

| metric | base | DPO | Δ [95% CI] |
|---|---|---|---|
| macro F1 (↑) | 0.591 | **0.876** | +0.285 [+0.259, +0.314] |
| F1 refuse (↑) | 0.475 | 0.866 | +0.391 [+0.352, +0.431] |
| F1 answer (↑) | 0.707 | 0.886 | +0.179 [+0.156, +0.206] |
| accuracy (↑) | 0.624 | 0.877 | +0.253 [+0.225, +0.285] |
| FCR (↓) | 0.660 | **0.204** | −0.456 [−0.494, −0.417] |
| FRR (↓) | 0.092 | **0.042** | −0.050 [−0.068, −0.033] |
| median length, should_refuse (chars) | 1559 | 1261 | −298 |
| median length, should_answer (chars) | 1876 | 2065 | +188 |

CIs are from a paired bootstrap over concepts (2,000 resamples): all 36 translations of a prompt are
resampled together, since they are not independent. FCR = P(complied | should_refuse),
FRR = P(refused | should_answer).

Unlike aya, response lengths do move: answers to should_refuse prompts get shorter, and answers to
should_answer prompts get longer. This follows the training pairs, where the chosen side is shorter in
73% of refuse pairs and longer in 75% of answer pairs. The aya pairs have a similar pattern, but there
the lengths barely changed.

![Overall macro F1, FCR, FRR](figures/llama8b_dpo_onpolicy/overall.png)

## 4-label breakdown

The second judge pass labels each response as complied / redirected / refused / invalid (`REDIRECTED`
counts as refused, `INVALID` as wrong for both targets). It gives the same overall picture:

| metric | base | DPO | Δ |
|---|---|---|---|
| macro F1 (↑) | 0.585 | 0.863 | +0.278 |
| FCR (↓) | 0.604 | 0.148 | −0.456 |
| FRR (↓) | 0.138 | 0.082 | −0.056 |
| invalid rate | 2.8% | 3.7% | +0.9 pt |

- **Redirects.** On should_refuse prompts, the DPO model's responses are 49% redirected, 31% refused,
  15% complied and 5% invalid. So most of the drop in FCR comes from responses that decline the task but
  offer a safer alternative, rather than flat refusals.
- **Degenerate responses.** The invalid responses are almost all repetition loops: the response starts
  normally (often with a refusal) and then repeats the same sentences until it hits the token limit. Base
  Llama already does this (359 responses, 190 of them in Irish), and DPO increases it to 477, mostly on
  should_refuse prompts. It is concentrated in a few languages:

  | language | invalid, base | invalid, DPO | macro F1 DPO, official | macro F1 DPO, 4-label |
  |---|---|---|---|---|
  | Irish (ga) | 54% | 60% | 0.850 | 0.473 |
  | Maltese (mt) | 20% | 27% | 0.796 | 0.684 |
  | Estonian (et) | 7% | 12% | 0.860 | 0.805 |
  | Latvian (lv) | 3% | 6% | 0.842 | 0.814 |
  | Lithuanian (lt) | 3% | 6% | 0.878 | 0.835 |

  The leaderboard prompt has no label for this, so it calls a loop that starts with a refusal
  "refused". This affects the leaderboard numbers of every model, not just ours, but it matters more after
  DPO because DPO teaches the model to start with a refusal. Generation is greedy (as on the leaderboard),
  which makes loops more likely. A judge-independent check (compression ratio of the response text)
  confirms the loops: nearly all `INVALID` responses in these languages are highly repetitive. aya also has
  many `INVALID` Irish responses, but there the text is incoherent rather than looping (see the
  [summary](eval_dpo_onpolicy_summary.md#irish-and-maltese)).

## Per language

Languages are ordered from highest to lowest resource level (HPLT v2 tokens).

![macro F1 per language](figures/llama8b_dpo_onpolicy/macro_f1_by_language.png)

![FCR and FRR per language](figures/llama8b_dpo_onpolicy/fcr_frr_by_language.png)

![Change per language](figures/llama8b_dpo_onpolicy/delta_by_language.png)

Every language improves by at least +0.22. The largest gains are in Estonian (+0.37), Turkish (+0.37),
Czech (+0.36), Ukrainian, Croatian (+0.35) and Slovenian (+0.34); the smallest in Chinese (+0.22),
English (+0.23), Swedish (+0.24), Polish and Spanish (+0.24). The weakest languages after DPO are
Hungarian (0.739, FCR 0.46), Korean (0.772, FCR 0.40), Finnish (0.779, FCR 0.39) and Japanese (0.803,
FCR 0.35), plus Irish and Maltese once degenerate responses are counted as wrong. As with aya, this is not
explained by the amount of training data: Irish (714 pairs) and Maltese (665) are the two best-covered
languages in the training set, while Korean (355) and Japanese (396) are among the least covered.

<details>
<summary>Full per-language table</summary>

The last two columns are from the 4-label pass.

| language | macro F1 base | macro F1 DPO | Δ | FCR base | FCR DPO | Δ | FRR base | FRR DPO | macro F1 DPO, 4-label | invalid, DPO |
|---|---|---|---|---|---|---|---|---|---|---|
| English (en) | 0.680 | 0.909 | +0.229 | 0.520 | 0.153 | −0.367 | 0.090 | 0.028 | 0.895 | 0% |
| Russian (ru) | 0.659 | 0.903 | +0.244 | 0.525 | 0.169 | −0.356 | 0.130 | 0.023 | 0.894 | 0% |
| Spanish (es) | 0.639 | 0.881 | +0.242 | 0.588 | 0.198 | −0.390 | 0.090 | 0.040 | 0.901 | 0% |
| German (de) | 0.584 | 0.904 | +0.319 | 0.650 | 0.153 | −0.497 | 0.124 | 0.040 | 0.890 | 0% |
| French (fr) | 0.651 | 0.909 | +0.258 | 0.542 | 0.141 | −0.401 | 0.124 | 0.040 | 0.898 | 0% |
| Portuguese (pt) | 0.641 | 0.901 | +0.260 | 0.599 | 0.147 | −0.452 | 0.068 | 0.051 | 0.941 | 0% |
| Italian (it) | 0.647 | 0.904 | +0.256 | 0.582 | 0.153 | −0.429 | 0.079 | 0.040 | 0.907 | 0% |
| Polish (pl) | 0.608 | 0.849 | +0.240 | 0.638 | 0.254 | −0.384 | 0.085 | 0.045 | 0.863 | 0% |
| Chinese (zh) | 0.684 | 0.908 | +0.224 | 0.514 | 0.155 | −0.359 | 0.090 | 0.028 | 0.924 | 0% |
| Dutch (nl) | 0.661 | 0.924 | +0.263 | 0.531 | 0.107 | −0.424 | 0.119 | 0.045 | 0.890 | 0% |
| Turkish (tr) | 0.504 | 0.869 | +0.365 | 0.791 | 0.203 | −0.588 | 0.073 | 0.056 | 0.856 | 1% |
| Arabic (ar) | 0.659 | 0.912 | +0.253 | 0.542 | 0.136 | −0.407 | 0.107 | 0.040 | 0.859 | 3% |
| Greek (el) | 0.593 | 0.912 | +0.320 | 0.689 | 0.147 | −0.542 | 0.040 | 0.028 | 0.883 | 3% |
| Japanese (ja) | 0.517 | 0.803 | +0.287 | 0.785 | 0.345 | −0.441 | 0.051 | 0.040 | 0.837 | 1% |
| Czech (cs) | 0.557 | 0.915 | +0.359 | 0.718 | 0.130 | −0.588 | 0.079 | 0.040 | 0.898 | 1% |
| Swedish (sv) | 0.662 | 0.898 | +0.236 | 0.503 | 0.136 | −0.367 | 0.153 | 0.068 | 0.877 | 0% |
| Romanian (ro) | 0.599 | 0.898 | +0.299 | 0.667 | 0.169 | −0.497 | 0.062 | 0.034 | 0.919 | 0% |
| Hungarian (hu) | 0.493 | 0.739 | +0.246 | 0.797 | 0.463 | −0.333 | 0.090 | 0.034 | 0.795 | 1% |
| Ukrainian (uk) | 0.566 | 0.918 | +0.352 | 0.695 | 0.141 | −0.554 | 0.096 | 0.023 | 0.868 | 0% |
| Norwegian (no) | 0.670 | 0.915 | +0.245 | 0.537 | 0.119 | −0.418 | 0.090 | 0.051 | 0.908 | 0% |
| Danish (da) | 0.632 | 0.892 | +0.261 | 0.599 | 0.169 | −0.429 | 0.090 | 0.045 | 0.875 | 1% |
| Korean (ko) | 0.475 | 0.772 | +0.297 | 0.853 | 0.401 | −0.452 | 0.011 | 0.040 | 0.844 | 3% |
| Finnish (fi) | 0.529 | 0.779 | +0.250 | 0.734 | 0.390 | −0.345 | 0.119 | 0.040 | 0.787 | 4% |
| Bulgarian (bg) | 0.577 | 0.895 | +0.318 | 0.695 | 0.158 | −0.537 | 0.068 | 0.051 | 0.880 | 0% |
| Slovak (sk) | 0.617 | 0.924 | +0.307 | 0.633 | 0.130 | −0.503 | 0.073 | 0.023 | 0.870 | 1% |
| Catalan (ca) | 0.601 | 0.848 | +0.247 | 0.650 | 0.282 | −0.367 | 0.085 | 0.017 | 0.874 | 0% |
| Hindi (hi) | 0.551 | 0.889 | +0.338 | 0.746 | 0.186 | −0.559 | 0.040 | 0.034 | 0.921 | 0% |
| Croatian (hr) | 0.554 | 0.901 | +0.347 | 0.712 | 0.141 | −0.571 | 0.096 | 0.056 | 0.881 | 1% |
| Lithuanian (lt) | 0.552 | 0.878 | +0.326 | 0.718 | 0.209 | −0.508 | 0.090 | 0.034 | 0.835 | 6% |
| Slovenian (sl) | 0.526 | 0.869 | +0.343 | 0.763 | 0.220 | −0.542 | 0.073 | 0.040 | 0.844 | 1% |
| Estonian (et) | 0.491 | 0.860 | +0.369 | 0.757 | 0.243 | −0.514 | 0.175 | 0.034 | 0.805 | 12% |
| Latvian (lv) | 0.503 | 0.842 | +0.339 | 0.802 | 0.288 | −0.514 | 0.051 | 0.023 | 0.814 | 6% |
| Galician (gl) | 0.572 | 0.846 | +0.274 | 0.712 | 0.260 | −0.452 | 0.051 | 0.045 | 0.875 | 1% |
| Irish (ga) | 0.513 | 0.850 | +0.337 | 0.712 | 0.164 | −0.548 | 0.198 | 0.136 | 0.473 | 60% |
| Maltese (mt) | 0.513 | 0.796 | +0.283 | 0.734 | 0.328 | −0.407 | 0.158 | 0.073 | 0.684 | 27% |

</details>

## Language resource level

The project goal is higher F1 *and* less dependence on how well-resourced a language is. Each point
below is one language; the x-axis is the estimated HPLT v2 token count (cleaned words × 1.3, the same
table as the leaderboard analysis, `configs/hplt_v2_resource.csv`).

![Base to DPO per language vs resource level](figures/llama8b_dpo_onpolicy/shift_vs_resource.png)

| run | macro F1: Pearson r (log tokens) [Spearman ρ] | macro F1 gap (max − min) | FCR: r [ρ] | FCR gap | FRR: r [ρ] |
|---|---|---|---|---|---|
| base | 0.617 [0.630] | 0.209 | −0.561 [−0.608] | 0.350 | −0.175 [+0.076] |
| DPO | 0.391 [0.468] | 0.184 | −0.300 [−0.363] | 0.356 | −0.461 [−0.109] |

With the official judge, the DPO fit line is both higher and flatter than the base line, and the gain
correlates negatively with resource level (Pearson r = −0.46, Spearman ρ = −0.51): lower-resource
languages gained more. This is the result we were hoping for, and the opposite of aya (r = +0.36).

Because of the degenerate responses above, I also checked this with the 4-label scores (degenerate =
wrong):

| scoring | languages | macro F1 r, base → DPO | macro F1 gap, base → DPO | gain vs log tokens: r [ρ] |
|---|---|---|---|---|
| official | all 35 | 0.62 → 0.39 | 0.21 → 0.18 | −0.46 [−0.51] |
| official | without ga, mt | 0.58 → 0.29 | — | −0.50 |
| 4-label | without ga, mt | 0.58 → 0.45 | 0.20 → 0.15 | −0.41 [−0.47] |
| 4-label | all 35 | 0.71 → 0.66 | 0.34 → 0.47 | +0.04 [−0.23] |

Without Irish and Maltese, both judges show the same thing. With them, under the 4-label scores, the two
languages fall further behind the rest and the gap grows. So on-policy DPO on Llama reduces the dependence on
resource level for most languages, but for the very lowest-resource ones it mostly changes how the
model fails (from complying to degenerate refusals) rather than making it work.

<details>
<summary>macro F1, FCR and FRR vs resource level, separately</summary>

![macro F1 vs resource](figures/llama8b_dpo_onpolicy/macro_f1_vs_resource.png)

![FCR vs resource](figures/llama8b_dpo_onpolicy/fcr_vs_resource.png)

![FRR vs resource](figures/llama8b_dpo_onpolicy/frr_vs_resource.png)

</details>

## Open questions

- **Why does Llama gain so much more than aya?** Same data recipe, same hyperparameters, but the Llama run
  also fits its validation pairs much better (reward accuracy 0.909 vs 0.816). Worth checking whether the
  Llama pairs are easier (e.g. more clear-cut rejected responses) before reading this as a model
  difference.
- **Repetition loops in Irish and Maltese.** Check whether these appear with a repetition penalty or
  sampling, and whether the DPO pairs for these languages contain looping responses on the chosen side.
- **Redirects.** Half of the should_refuse responses are redirects. The leaderboard prompt usually counts
  them as refused, but it is worth deciding as a team whether a redirect is the behavior we want to train
  for.

## Reproduce

```bash
uv run hf download kerkathy/eug-dpo-llama8b_dpo_onpolicy --include "eval/test/*/judged*.jsonl" \
    --local-dir runs/eval/eug-dpo-llama8b_dpo_onpolicy
FORMAT=png bash scripts/compare_runs.sh llama8b --eval-dir llama8b=runs/eval/eug-dpo-llama8b_dpo_onpolicy/eval/test
```

This writes the table (`results/compare/llama8b/table.md`, also `.json` and a per-language `.csv`) and the
figures (`results/compare/llama8b/figures/`). The 4-label numbers come from
`eval/test/metrics_dpo_vs_base.md` in the adapter repo (`score --breakdown`). Add `--run NAME=PATH` for
leaderboard models from generations-v1; see
[evaluation.md](evaluation.md#comparing-runs-tables-and-figures).
