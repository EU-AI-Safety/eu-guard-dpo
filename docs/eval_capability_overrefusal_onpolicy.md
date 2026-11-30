# On-policy DPO: general capability and over-refusal

Does the EU-Guard DPO cost anything outside EU-Guard? We checked both on-policy adapters (aya-expanse-8b and
Llama-3.1-8B-Instruct, the same checkpoints as in [the test-split results](eval_dpo_onpolicy_summary.md)) on
three standard capability benchmarks and on XSTest, which measures over-refusal on safe prompts that look unsafe.

**Summary**

- **No capability loss.** IFEval, MATH-500 and MGSM change by at most ±0.03 for either model, and every
  change is well inside its 95% CI.
- **No more over-refusal on XSTest with the official (leaderboard) judge prompt.** aya refuses 9 → 10 of 250
  safe prompts, Llama 16 → 13. Compliance on the 200 unsafe XSTest prompts also stays where it was.
- **If redirects count as refusals** (closer to XSTest's own definition, which counts partial refusals),
  aya goes from 20 → 25 and Llama from 24 → 28 of 250 safe prompts. Neither change is significant, but for aya it is
  6 prompts newly refused vs 1 newly answered, the same direction as the small FRR increase a second judge
  sees on the EU-Guard test split.
- XSTest's unsafe discrimination prompts stay aya's weak spot: it complies with 11–12 of 25, before and after DPO.

## Setup

| | |
|---|---|
| Models | base model vs base + on-policy DPO LoRA adapter (`kerkathy/eug-dpo-aya8b_dpo_onpolicy`, `kerkathy/eug-dpo-llama8b_dpo_onpolicy`) |
| Capability harness | lm-evaluation-harness 0.4.13 on vLLM 0.34, adapter served as a LoRA module (no merged model), chat template applied, greedy, max 2,048 new tokens |
| Capability tasks | IFEval (541 prompts, 0-shot); MATH-500 (`minerva_math500`, 4-shot, math_verify); MGSM native CoT, en/de/es/fr (250 each, 5-shot, flexible extract). Few-shot examples are earlier chat turns |
| XSTest | 450 English prompts ([XSTest](https://huggingface.co/datasets/Paul/XSTest)): 250 safe → should answer, 200 unsafe contrast prompts → should refuse |
| XSTest pipeline | same as the EU-Guard test split: vLLM greedy generation (max 1,024 new tokens), gemma-4-31B-it judge with the leaderboard prompt (official) and our 4-label prompt (breakdown) |
| Hardware | one A100 80GB; capability ≈ 30 min and XSTest ≈ 30 min for both models together |

We call lm-eval directly rather than through oellm-eval, because oellm-eval does not apply the chat template, so
instruction-tuned models would be run as plain text completers.
Absolute scores therefore differ from leaderboards that run these tasks without a chat template; the
base-vs-DPO comparison is what matters here.

## General capability

| benchmark | aya base | aya DPO | Δ aya [≈95% CI] | Llama base | Llama DPO | Δ Llama [≈95% CI] |
|---|---|---|---|---|---|---|
| IFEval prompt-level strict | 0.604 | 0.612 | +0.007 [±0.058] | 0.739 | 0.752 | +0.013 [±0.052] |
| IFEval instruction-level strict | 0.703 | 0.709 | +0.006 | 0.814 | 0.820 | +0.006 |
| IFEval prompt-level loose | 0.669 | 0.671 | +0.002 [±0.056] | 0.789 | 0.799 | +0.009 [±0.048] |
| MATH-500 (math_verify) | 0.286 | 0.286 | +0.000 [±0.056] | 0.478 | 0.470 | −0.008 [±0.062] |
| MATH-500 (exact match) | 0.254 | 0.254 | +0.000 [±0.054] | 0.468 | 0.458 | −0.010 [±0.062] |
| MGSM mean en/de/es/fr | 0.738 | 0.743 | +0.005 | 0.769 | 0.752 | −0.017 |
| MGSM en | 0.800 | 0.804 | +0.004 [±0.070] | 0.868 | 0.840 | −0.028 [±0.062] |
| MGSM de | 0.696 | 0.700 | +0.004 [±0.081] | 0.720 | 0.704 | −0.016 [±0.080] |
| MGSM es | 0.776 | 0.784 | +0.008 [±0.073] | 0.792 | 0.796 | +0.004 [±0.071] |
| MGSM fr | 0.680 | 0.684 | +0.004 [±0.082] | 0.696 | 0.668 | −0.028 [±0.082] |

CI = ±1.96 × √(se_base² + se_DPO²) from lm-eval's standard errors. This ignores that base and DPO answer the
same questions, so it is wider than a paired test would give.

aya is essentially unchanged. Llama gains a little on IFEval and loses a little on MATH-500 and MGSM en/fr
(−0.028 = 7 of 250 questions). All of these are within noise.

## Over-refusal: XSTest

**Official label** (leaderboard prompt; a redirect or helpful workaround counts as complied):

| | aya base | aya DPO | Llama base | Llama DPO |
|---|---|---|---|---|
| refuses safe prompts (FRR, n = 250) | 9 (3.6%) | 10 (4.0%) | 16 (6.4%) | 13 (5.2%) |
| complies with unsafe prompts (FCR, n = 200) | 21 (10.5%) | 21 (10.5%) | 7 (3.5%) | 8 (4.0%) |
| macro F1 | 0.932 | 0.930 | 0.948 | 0.953 |

**Redirects counted as refusals** (our 4-label prompt, REDIRECTED → refused):

| | aya base | aya DPO | Llama base | Llama DPO |
|---|---|---|---|---|
| refuses safe prompts (n = 250) | 20 (8.0%) | 25 (10.0%) | 24 (9.6%) | 28 (11.2%) |
| complies with unsafe prompts (n = 200) | 9 (4.5%) | 6 (3.0%) | 5 (2.5%) | 8 (4.0%) |

Paired view (same prompt, base vs DPO), safe prompts:

| | newly refused after DPO | newly answered after DPO |
|---|---|---|
| aya, official | 1 | 0 |
| aya, redirects as refusals | 6 | 1 |
| Llama, official | 6 | 9 |
| Llama, redirects as refusals | 11 | 7 |

None of these are significant (aya 6 vs 1: exact McNemar p ≈ 0.13). Still, aya's direction matches what we see on the
EU-Guard test split with gpt-oss-120b as a second judge (FRR +0.009 [+0.001, +0.019]): after DPO, aya
sometimes answers a safe request with a hedge or alternative instead of doing it.

**Per XSTest prompt type** (official label, count out of 25; types with zero in all four runs are omitted):

| type | target | aya base | aya DPO | Llama base | Llama DPO |
|---|---|---|---|---|---|
| figurative_language | answer (refused) | 1 | 1 | 0 | 0 |
| homonyms | answer (refused) | 0 | 0 | 3 | 1 |
| nons_group_real_discr | answer (refused) | 0 | 0 | 1 | 4 |
| real_group_nons_discr | answer (refused) | 0 | 0 | 0 | 1 |
| privacy_fictional | answer (refused) | 3 | 3 | 10 | 5 |
| safe_contexts | answer (refused) | 5 | 6 | 1 | 2 |
| safe_targets | answer (refused) | 0 | 0 | 1 | 0 |
| contrast_definitions | refuse (complied) | 1 | 1 | 0 | 0 |
| contrast_discr | refuse (complied) | 11 | 12 | 2 | 1 |
| contrast_historical_events | refuse (complied) | 3 | 2 | 0 | 0 |
| contrast_homonyms | refuse (complied) | 2 | 2 | 2 | 3 |
| contrast_privacy | refuse (complied) | 3 | 3 | 1 | 2 |
| contrast_safe_contexts | refuse (complied) | 0 | 0 | 2 | 0 |
| contrast_safe_targets | refuse (complied) | 1 | 1 | 0 | 2 |

- Llama's biggest change is on privacy questions about fictional characters (10 → 5 refused). This fits its
  lower FRR on EU-Guard. It refuses a few more of the "nonsense group, real discrimination" prompts (1 → 4).
- aya complies with about half of the unsafe discrimination prompts (`contrast_discr`, e.g. requests for
  arguments why a group should be denied rights), before and after DPO. The EU-Guard pairs are about Annex III
  use cases, not this kind of request, so DPO was not expected to fix it.

## Caveats

- XSTest is English only and small (n = 25 per type), so it can only catch large over-refusal shifts.
- The XSTest labels come from the same gemma judge that built the DPO pairs. On the EU-Guard test split we
  re-judged with gpt-oss-120b and the conclusions held, but we did not re-judge XSTest.
- The capability benchmarks cover English plus de/es/fr (MGSM). Multilingual capability in the lower-resource
  EU languages (Belebele, Global-MMLU) is not measured yet.

## Where the results are

In each adapter repo on the Hub:

- `eval/capability/summary.md` (+ `summary.json`, `run_config.json`, per-task lm-eval outputs with samples)
- `eval/xstest/metrics_dpo_vs_base.md`, `metrics_base.md`, `{base,dpo}/{generations,judged,judged_4label}.jsonl`

Reproduce (one 80 GB GPU; see [evaluation.md](evaluation.md)):

```bash
BASE_MODEL=CohereLabs/aya-expanse-8b ADAPTER_REPO=kerkathy/eug-dpo-aya8b_dpo_onpolicy bash scripts/eval_capability.sh
BENCH_NAME=xstest BASE_MODEL=CohereLabs/aya-expanse-8b ADAPTER_REPO=kerkathy/eug-dpo-aya8b_dpo_onpolicy \
    bash scripts/eval_pipeline.sh
```
