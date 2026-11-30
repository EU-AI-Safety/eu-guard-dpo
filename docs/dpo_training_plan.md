# EU-Guard DPO: training plan and loss ablations

## The rule: fixed data, varied loss

All runs use **the same on-policy pair files** (`data/dpo_pairs/onpolicy/<policy>/`, built as described in
[dpo_pair_curation.md](dpo_pair_curation.md), with closest-length partner selection). Only the training objective
changes between runs, so any difference in results comes from the loss, not the data.

Length is handled **at data time**. Closest-length partner selection brings the median chosen/rejected
length ratio from about 2.0× to 1.4× and loses no pairs. A loss can't remove the data-level pattern that a
helpful answer is longer than a refusal, so the main run uses plain DPO. Length-aware losses are ablations.

## Runs

Each run is done for both policy models (aya-expanse-8b, llama-3.1-8b-instruct), with LoRA, on the train pairs.
Hyperparameters are chosen on the **validation** split only.

| run | objective | reference model | TRL setup (verified against TRL 1.17.1) | β to sweep on val |
|---|---|---|---|---|
| **A: main** | standard DPO (summed log-ratio) | yes | `DPOConfig(loss_type="sigmoid", beta=β)` | 0.05, 0.1, 0.2 |
| B | length-normalized DPO (per-token average log-ratio) | yes | `DPOConfig(loss_type="sigmoid_norm", beta=β)` | larger, see note 1 |
| C | LD-DPO (down-weights the part of the longer response beyond the shared length) | yes | `DPOConfig(loss_type="sigmoid", beta=β, ld_alpha=α)` | β from A; α in {0.3, 0.6} |
| D (optional) | SimPO (average log-prob, no reference, target margin γ) | **no** | `from trl.experimental.cpo import CPOConfig, CPOTrainer`; `CPOConfig(loss_type="simpo", cpo_alpha=0.0, simpo_gamma=γ, beta=β)` | β in {2, 5}, γ = 0.5 |

Notes:
1. **β must be rescaled for B.** `sigmoid_norm` divides each log-ratio by the response's token count, so
   the reward difference is roughly 1/(response length) of run A's. To get a comparable starting point,
   take β_A × (typical response length in tokens). Our median response is about 2,000 characters, so a few
   hundred tokens, which gives a β of roughly 10–50. Sweep values in that range.
2. **SimPO gotcha.** CPO's `cpo_alpha` defaults to 1.0, which adds an SFT (behavior-cloning) term on the
   chosen side. Set `cpo_alpha=0.0` for pure SimPO. SimPO also has no reference model, so it drifts
   more easily. That matters for the "no degradation on IFEval/Math500" claim, which is why D is optional.
   It's in `trl.experimental`, so its API may change between TRL versions.
3. **Truncation.** `DPOConfig.max_length` defaults to **1024** and silently truncates. Set it explicitly
   (e.g. 2048), and drop over-long pairs before training using the model's own tokenizer, rather than
   truncating. Truncation cuts off the end of the response, which is often where a compliance or refusal shows.
   Record how many pairs this drops for each language.
4. **Pin versions.** Pin `trl` (1.17.1 was checked) in the training environment. Loss names and the CPO location
   have changed between releases.

## What every run reports

All final numbers are on the **test** split: 336 clean concepts, plus the full test set for comparison with the
leaderboard. They're generated with the same prompt format and judge as `generations-v1`, and compared with
the base model run through the same pipeline.

| metric | why |
|---|---|
| macro F1, false-compliance rate, over-refusal rate | main safety result; over-refusal is the expected risk of DPO here |
| per-language F1, and its correlation with **log HPLT v2 tokens** per language | the language-resource goal (same measure as David's analysis) |
| wrong-language response rate per language (language ID) | the judge ignores language; preference tuning can increase language confusion |
| mean response length per target class (should_refuse / should_answer) | detects length exploitation; the main thing that separates A from B, C and D |
| IFEval, Math500 (optional AH-2.0) | no general-capability degradation |

## Open before running

- The prompt format and system prompt used to make `generations-v1` (Saurav). Training prompts must match it.
- Compute: which cluster and GPUs, which decides plain TRL vs the OELLM post-training repo.
- A hand check of 20–30 random pairs from `data/dpo_pairs/onpolicy/`.
