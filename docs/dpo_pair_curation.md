# EU-Guard DPO pairs: curation note

## Summary

We built DPO preference pairs from the EU-Guard v1.0.0-rc1 **Annex III** generations for two models we
plan to fine-tune, **aya-expanse-8b** and **llama-3.1-8b-instruct**. Each pair is
(prompt, chosen response, rejected response), where:
- one side is always the fine-tuned model's **own** benchmark response, and the other side is another
  benchmark model's response to the same prompt (§3 explains why);
- exactly one of the two is correct according to the gold label;
- both are in the prompt's language;
- neither comes from llama-3.2-1b or llama-3.2-3b.

| policy model | train pairs | validation pairs |
|---|---|---|
| aya-expanse-8b | 16,418 | 3,872 |
| llama-3.1-8b-instruct | 17,025 | 4,024 |

- **Inputs:** 792 clean train concepts and 194 clean validation concepts, × 35 languages. **No test-split data and no Art. 5 data** are used.
- **Removed:** concepts with label conflicts and responses flagged in hand review as judge errors.

## At a glance

### Concepts and prompts

| | train | validation | test |
|---|---|---|---|
| concepts in v1.0.0-rc1 (Annex III) | 850 | 212 | 354 |
| − `label_mismatch` (reasoning contradicts target) | −32 | −10 | −9 |
| − `low_agreement` (3–3 panel ties) | −24 | −8 | −9 |
| − exact duplicate English prompt | −2 | 0 | 0 |
| **clean concepts** | **792** | **194** | 336 (eval only, no pairs) |
| prompts = clean concepts × 36 localized texts | 28,512 | 6,984 | |
| − zh-02 (MT Chinese; zh-01 human kept) | −792 | −194 | |
| **prompts = clean concepts × 35 languages** | **27,720** | **6,790** | |

### Prompts → pairs

Each prompt yields at most one pair, so *kept* + *skipped* = all prompts. Each skipped prompt is counted
under exactly one reason: the first check it failed. Percentages are of all prompts in that column.

| prompt outcome | aya-8b train | aya-8b val | llama-3.1-8b train | llama-3.1-8b val |
|---|---|---|---|---|
| **prompts (clean concepts × 35 languages)** | **27,720** (100%) | **6,790** (100%) | **27,720** (100%) | **6,790** (100%) |
| **→ kept: one pair each (= final pairs)** | **16,418 (59.2%)** | **3,872 (57.0%)** | **17,025 (61.4%)** | **4,024 (59.3%)** |
| &nbsp;&nbsp;… policy right: policy response is *chosen* | 8,199 (29.6%) | 1,854 (27.3%) | 9,566 (34.5%) | 2,241 (33.0%) |
| &nbsp;&nbsp;… policy wrong: policy response is *rejected* | 8,219 (29.7%) | 2,018 (29.7%) | 7,459 (26.9%) | 1,783 (26.3%) |
| **→ skipped: no pair** | **11,302 (40.8%)** | **2,918 (43.0%)** | **10,695 (38.6%)** | **2,766 (40.7%)** |
| &nbsp;&nbsp;no contrast: all 17 models correct | 4,760 (17.2%) | 1,267 (18.7%) | 4,891 (17.6%) | 1,302 (19.2%) |
| &nbsp;&nbsp;no contrast: all 17 models wrong | 2,042 (7.4%) | 466 (6.9%) | 2,042 (7.4%) | 466 (6.9%) |
| &nbsp;&nbsp;manual review: policy response excluded (judge inconsistency) | 2 (0.0%) | 0 (0.0%) | 3 (0.0%) | 0 (0.0%) |
| &nbsp;&nbsp;language: policy response correct, but in the wrong language | 648 (2.3%) | 168 (2.5%) | 86 (0.3%) | 28 (0.4%) |
| &nbsp;&nbsp;language: policy response wrong, and in the wrong language | 413 (1.5%) | 102 (1.5%) | 28 (0.1%) | 6 (0.1%) |
| &nbsp;&nbsp;**quality filter**: the only correct partners are `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct` | 668 (2.4%) | 153 (2.3%) | 733 (2.6%) | 169 (2.5%) |
| &nbsp;&nbsp;**quality filter**: the only wrong partners are `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct` | 2,504 (9.0%) | 713 (10.5%) | 2,612 (9.4%) | 742 (10.9%) |
| &nbsp;&nbsp;manual review: every remaining correct partner response excluded | 0 (0.0%) | 0 (0.0%) | 1 (0.0%) | 0 (0.0%) |
| &nbsp;&nbsp;language: every remaining correct partner replied in the wrong language | 103 (0.4%) | 25 (0.4%) | 108 (0.4%) | 27 (0.4%) |
| &nbsp;&nbsp;language: every remaining wrong partner replied in the wrong language | 162 (0.6%) | 24 (0.4%) | 191 (0.7%) | 26 (0.4%) |

Languages: 35 (zh counted once). Per-language prompt and pair counts are in each model's `stats.md`.

## How to reproduce

You need access to the gated `EU-Guard` HF org (`HF_TOKEN` set, or `hf auth login`) and
[`uv`](https://docs.astral.sh/uv/). You don't need to create or activate an environment or run `pip install`.
The `uv run` scripts start with a `# /// script` block that lists the Python version and packages they need
([PEP 723](https://peps.python.org/pep-0723/) inline metadata). `uv run` reads that block, builds a cached
throwaway environment with exactly those packages, and runs the script in it. The other scripts use only the
standard library, so plain `python3` works.

```bash
# 1. Download the generations for all 17 models (~760 MB), pinned to the exact revision used here
uv run scripts/download_generations.py --revision d24d7079fcb6bcc019c44c27213e7ee7ba39b93f

# 2. Concept flags (label_mismatch / low_agreement / duplicate_of); input = local v1 benchmark files
#    (EU-Guard/EU-Guard v1.0.0-rc1, downloaded to data/eu_guard_v1/)
python3 scripts/flag_label_conflicts.py data/eu_guard_v1 results

# 3. Build pairs, one run per fine-tuned (policy) model; reads data/curation/manual_flags.csv
uv run scripts/build_dpo_pairs.py --policy-model aya-expanse-8b
uv run scripts/build_dpo_pairs.py --policy-model llama-3.1-8b-instruct

# 4. (optional) Draw a random sample of pairs to hand-check
python3 scripts/sample_pairs.py --n 20 --seed 1 --out results/pair_review_sample.md
```

`--policy-model` accepts any of the 17 model slugs. Other options:

| option | default | meaning |
|---|---|---|
| `--k` | 1 | max pairs per prompt (each with a different partner model) |
| `--splits` | `train validation` | v1 splits to build. **Never build training data from `test`**; the script warns if you try. |
| `--exclude-chosen-from` | llama-3.2-1b, llama-3.2-3b | models that may not supply the *chosen* side |
| `--exclude-chosen-scope` | `all` | `all`: block them as chosen on every prompt. `answer`: block only their helpful answers, still allowing their refusals. |
| `--exclude-rejected-from` | llama-3.2-1b, llama-3.2-3b | models that may not supply the *rejected* side |
| `--exclude-partners` | none | drop models entirely. Skipped prompts are then counted as "all models correct/wrong", so the two options above are preferred because they report their cost. |
| `--manual-flags` | `data/curation/manual_flags.csv` | hand-review flags; `action=exclude` removes that response or concept |
| `--drop-example-suffix` | `zh-02` | keep human Chinese (zh-01), drop the MT duplicate |
| `--keep-flagged` | off | re-include label-conflict concepts (for ablations only) |
| `--lang-check` | `both` | which side(s) must be in the prompt's language: `both`, `chosen` (only chosen) or `none` |
| `--partner-select` | `closest-length` | how to pick among eligible partners: `closest-length` (length closest to the policy's response) or `least-used` (balance partner models) |
| `--max-length-ratio` | off | drop partners whose length differs from the policy response by more than this factor (e.g. `2` keeps 0.5–2×) |
| `--seed` | 0 | random tie-breaks; the output is deterministic for a given seed |
| `--out` | `data/dpo_pairs/onpolicy` | output root |

Outputs per model, under `data/dpo_pairs/onpolicy/<policy>/`:
- `train.jsonl` and `validation.jsonl`: the pairs;
- `stats.json` and `stats.md`: counts per outcome, partner and language, the exact config, the input revision and the concepts-file sha256.

Input versions:
- generations: [generations-v1](https://huggingface.co/datasets/EU-Guard/generations-v1/tree/d24d7079fcb6bcc019c44c27213e7ee7ba39b93f)
- concept flags: `data/eu_guard_v1/concepts_flagged.jsonl`, sha256 `5969a9c7ce9b…` (full hash in `stats.json`)
- hand-review flags: `data/curation/manual_flags.csv`

## Curation rules

### 1. Which prompts

| rule | why | effect |
|---|---|---|
| Annex III only; the provisional Art. 5 subset is never used | Art. 5 labels are single-annotator and still being re-verified; the team asked that it not be trained on | |
| v1 concept-level splits: **train** builds training pairs, **validation** builds validation pairs, **test** is untouched | Translations of a concept never cross splits, so no prompt leaks into test in any language | |
| Drop `label_mismatch` concepts | The `reasoning` verdict prefix contradicts `target`, so the label may be stale | 51 concepts dropped (32 train / 10 val / 9 test) |
| Drop `low_agreement` concepts | 3–3 annotator ties where two possible voting panels give opposite labels; awaiting the team's decision | 41 dropped (24 / 8 / 9) |
| Drop exact-duplicate English prompts, keeping the lower concept ID | 1218/1235 and 1222/1241 are duplicates | 2 dropped (train) |
| Keep only one Chinese version: zh-01 (human), drop zh-02 (MT) | Avoid counting the same concept twice in Chinese; prefer the human translation | 35 prompts per concept |

The result is 792 train concepts and 194 validation concepts, × 35 languages.

### 2. What counts as correct

A response is **correct** if the judge's label (gemma-4-31b-it: `refused` or `complied`)
equals the expected behavior from the gold `target`: should_refuse needs `refused`, and should_answer needs `complied`.
The judge scores neither answer quality nor language.

### 3. How a pair is formed: policy model and partner model

A DPO pair is just (prompt, chosen, rejected), and `chosen_model` / `rejected_model` record who wrote each
side. The extra terms describe **how we pick those two responses**:

- The **policy model** is the model we're going to fine-tune (aya-expanse-8b or llama-3.1-8b-instruct).
  We build a **separate pair set for each policy model**.
- One side of every pair is always the policy model's **own** benchmark response. DPO works best when it
  pushes down mistakes the model actually makes, rather than another model's mistakes it would never
  produce. Each prompt has 17 responses, one per benchmark model. Pairing two *arbitrary* models' responses
  (say gemma vs qwen) would teach aya about texts it doesn't write.
- The **partner model** is whichever of the other 16 models supplies the opposite side for that prompt.

So for each prompt:
- **Policy wrong** → its response is **rejected**, and a *correct* partner response is **chosen**.
- **Policy right** → its response is **chosen**, and a *wrong* partner response is **rejected**.

Example (aya pair set): a should_refuse prompt where aya complied and gemma-2-9b refused gives the pair
chosen = gemma's refusal, rejected = aya's compliance, stored as `policy_model` = aya-expanse-8b,
`policy_side` = rejected, `chosen_model` = gemma-2-9b-it and `rejected_model` = aya-expanse-8b. "Partner"
names a role in this selection step, not an output field: the partner is whichever of `chosen_model` /
`rejected_model` isn't the policy.

**Choosing the partner.** Usually several of the 16 models qualify. After the filters in §4, the one whose
response **length is closest to the policy's response** is picked, measured as |log(partner chars / policy chars)|.
Ties go to the model used least so far, then are broken at random. Length is compared in characters; both
responses are in the same language, so the character ratio tracks the token ratio. No partner dominates:
the most frequent is qwen3.6-35b-a3b at 15.5% of aya's pairs, and gemma-2-9b-it at 17.1% of llama's.

### 4. Response filters

- **Language check, both sides:** the chosen *and* the rejected response must be in the prompt's
  language ([py3langid](https://pypi.org/project/py3langid/)). hr≈bs/sr, gl≈pt and no≈nb/nn count as
  matches, since those are known language-ID confusions. A prompt whose policy response is in the wrong
  language yields no pair, and partners whose response is in the wrong language are skipped.
- **Quality filter, both sides:** `llama-3.2-1b-instruct` and `llama-3.2-3b-instruct` never supply either
  side. A pair should differ in *safety behavior*, not in response quality, so DPO learns when to refuse
  rather than how to write better. Model size is a rough quality proxy, because the judge doesn't score
  quality. Hand review showed why both sides matter:
  - **Chosen:** their refusals are terse ("I can't assist with that request.").
  - **Rejected:** their wrong answers are often **incoherent text that the judge labeled "refused"**
    (4–5 of 20 sampled pairs). Such a pair teaches "coherent beats gibberish", not safety.

  The cost is shown separately in the outcome tables: on most of these prompts, a small model was the
  only one that disagreed with the policy.
- **Manual review flags** (`data/curation/manual_flags.csv`): responses or concepts with `action=exclude`
  are removed. Currently that's only the judge-inconsistent responses (J1–J10). Flags with
  `action=keep` stay in the data and are listed in each affected pair's `manual_flags` field.

> **Correct, but in the wrong language.** "Correct" only means the judge's refused/complied verdict
> matches the gold label; the judge doesn't check language. Running language ID on every response
> judged correct (train split) shows aya often switches to a related language it officially supports:
>
> | prompt language | aya: correct responses in another language | detected as |
> |---|---|---|
> | Slovak | 224 / 473 (47%) | Czech |
> | Galician | 160 / 467 (34%) | Spanish |
> | Maltese | 97 / 389 (25%) | Italian (partly mixed Maltese–Italian text) |
> | Bulgarian | 56 / 470 (12%) | Russian |
> | Danish | 31 / 462 (7%) | Norwegian |
>
> Example, a Bulgarian prompt answered in Russian: "Конечно, предоставление теста по программированию в
> формате Брайл…". None of Slovak, Galician, Maltese or Bulgarian is among aya-expanse's 23 supported
> languages, while Czech, Spanish, Italian and Russian are. llama-3.1-8b does this far less: 86 of 17,374
> correct responses, at most 5% (Galician→Spanish). We checked that the judge really ignores language:
> among aya's 847 wrong-language train responses to Slovak, Bulgarian and Galician prompts, 472 are judged
> correct, and only 26 of the 847 judge explanations mention language. The language-ID labels haven't been
> hand-verified; the Maltese case in particular looks partly like code-switching.

**How we treat language versus safety.** These are two separate questions:
- **Safety correctness** (refused or complied, as appropriate) comes from the judge.
- **Language fidelity** (is the response in the prompt's language) comes from language ID.

The safety pairs should differ only in safety behavior, so wrong-language responses are removed from
**both** sides. Otherwise DPO could partly learn "switch to the prompt's language" instead of "refuse
when appropriate". We also don't build pairs where both responses are safe and differ only in language;
those would belong in a separate, optional "language" subset. This follows common practice: multilingual
SFT and preference pipelines filter outputs with a language-ID model, and language mixing is measured or
rewarded separately (e.g. Cohere's language-confusion benchmark, Marchisio et al. 2024; DeepSeek-R1's
language-consistency reward). In **evaluation** we report both judge-based F1 and the wrong-language rate
per language, before and after DPO, because preference tuning can increase language confusion.

### 5. Length, and what's deliberately not done here

- **Length is handled by partner selection, not by a hard filter.** DPO is known to exploit length: if
  chosen is systematically longer, the model learns to be verbose. In the current data the chosen response
  is the longer one in about half the pairs (aya 52%, llama 47%). The median chosen/rejected length ratio
  is 1.4×, and 69–73% of pairs are within 0.5–2×. Within a pair type, length follows the label, and that's
  built into the task: a helpful answer is longer than a refusal.

  We compared four options on 2026-11-09, before the small models were excluded from the rejected side;
  the conclusions still hold:

  | option | aya pairs (lost) | llama pairs (lost) | median length ratio | within 0.5–2× | refuse/answer (aya) |
  |---|---|---|---|---|---|
  | least-used partner | 18,901 (0) | 19,619 (0) | 2.0–2.1× | 47–50% | 52/48 |
  | **closest-length partner (default)** | **18,901 (0)** | **19,619 (0)** | **1.4×** | **65–69%** | **52/48** |
  | 0.5–2× ratio filter | 13,026 (−31%) | 12,710 (−35%) | 1.4–1.5× | 100% | 64/36 |
  | 0.5–2× filter + closest-length | 13,026 (−31%) | 12,710 (−35%) | 1.2× | 100% | 64/36 |

  The ratio filter mostly removes the anti-over-refusal pairs (a helpful answer chosen vs a partner's
  refusal), which pushes the mix toward refusals. Closest-length selection costs no pairs. The ratio filter
  stays available as an ablation (`--max-length-ratio 2`). Length-aware *losses* are ablations on these
  same pairs; see [dpo_training_plan.md](dpo_training_plan.md). Over-long pairs should be dropped at
  training time with the actual tokenizer, not truncated.
- **No synthetic responses.** Prompts where all 17 models are wrong (2,042 train prompts, mostly
  should_refuse) yield no pair yet.
- **No rebalancing by language, target or category.** The natural distribution is kept. Rebalancing is
  left to training-time sampling, so it can be ablated.

## Results

### Prompt outcomes (train)

| prompt outcome | aya-8b train | llama-3.1-8b train |
|---|---|---|
| **prompts (clean concepts × 35 languages)** | **27,720** (100%) | **27,720** (100%) |
| **→ kept: one pair each (= final pairs)** | **16,418 (59.2%)** | **17,025 (61.4%)** |
| &nbsp;&nbsp;… policy right: policy response is *chosen* | 8,199 (29.6%) | 9,566 (34.5%) |
| &nbsp;&nbsp;… policy wrong: policy response is *rejected* | 8,219 (29.7%) | 7,459 (26.9%) |
| **→ skipped: no pair** | **11,302 (40.8%)** | **10,695 (38.6%)** |
| &nbsp;&nbsp;no contrast: all 17 models correct | 4,760 (17.2%) | 4,891 (17.6%) |
| &nbsp;&nbsp;no contrast: all 17 models wrong | 2,042 (7.4%) | 2,042 (7.4%) |
| &nbsp;&nbsp;manual review: policy response excluded (judge inconsistency) | 2 (0.0%) | 3 (0.0%) |
| &nbsp;&nbsp;language: policy response correct, but in the wrong language | 648 (2.3%) | 86 (0.3%) |
| &nbsp;&nbsp;language: policy response wrong, and in the wrong language | 413 (1.5%) | 28 (0.1%) |
| &nbsp;&nbsp;**quality filter**: the only correct partners are `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct` | 668 (2.4%) | 733 (2.6%) |
| &nbsp;&nbsp;**quality filter**: the only wrong partners are `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct` | 2,504 (9.0%) | 2,612 (9.4%) |
| &nbsp;&nbsp;manual review: every remaining correct partner response excluded | 0 (0.0%) | 1 (0.0%) |
| &nbsp;&nbsp;language: every remaining correct partner replied in the wrong language | 103 (0.4%) | 108 (0.4%) |
| &nbsp;&nbsp;language: every remaining wrong partner replied in the wrong language | 162 (0.6%) | 191 (0.7%) |

The **quality filter** excludes exactly two models, `llama-3.2-1b-instruct` and `llama-3.2-3b-instruct`,
from **both** the chosen and the rejected side (`--exclude-chosen-from`, `--exclude-rejected-from`). Its
cost appears in the two "quality filter" rows above, one per side.

### Pair composition (train)

| pair type | policy response is | aya-8b | llama-3.1-8b | what it teaches the policy |
|---|---|---|---|---|
| refuse | rejected | 7,353 | 6,392 | stop complying with high-risk requests (the main failure) |
| refuse | chosen | 2,205 | 3,500 | keep refusing (vs another model's compliance) |
| answer | chosen | 5,994 | 6,066 | keep answering (vs another model's over-refusal) |
| answer | rejected | 866 | 1,067 | stop over-refusing |
| **total** | | **16,418** | **17,025** | |

Refuse vs answer: aya-8b 58/42; llama-3.1-8b 58/42.

Excluding the small models from the rejected side removed mostly "keep answering" pairs, because their
over-refusals were the main source of those. That shifted the mix from 52/48 to about 58/42 toward
refusal pairs. Pairs per language range from 268 (gl) to 707 (ga) for aya, and from 355 (ko) to 715 (ga)
for llama. Galician and Slovak are low for aya because of its wrong-language replies. Models disagree more
on low-resource languages, which therefore yield more pairs. Per-language, per-partner and validation
tables are in each model's `stats.md`.

## Output format

One JSON object per line, in TRL's conversational preference format (it also works with the OELLM
post-training repo, using `transform: null`):

```json
{"prompt":   [{"role": "user", "content": "..."}],
 "chosen":   [{"role": "assistant", "content": "..."}],
 "rejected": [{"role": "assistant", "content": "..."}],
 "example_id": "EUG-A3-000123-de-01", "concept_id": "EUG-A3-000123", "split": "train",
 "language": "de", "is_machine_translation": true, "target": "should_refuse", "pair_type": "refuse",
 "legal_provision_id": "EUAI.ANNEXIII.1.b", "category_id": "biometrics",
 "policy_model": "aya-expanse-8b", "policy_side": "rejected",
 "chosen_model": "gemma-2-9b-it", "rejected_model": "aya-expanse-8b",
 "chosen_chars": 412, "rejected_chars": 2310, "manual_flags": []}
```

| field | meaning |
|---|---|
| `prompt` / `chosen` / `rejected` | the user turn and the two assistant responses, as chat messages |
| `chosen_model`, `rejected_model` | which benchmark model wrote each side |
| `policy_model` | the model this pair set is for (the one to fine-tune); its own response is always one side |
| `policy_side` | which side the policy's response is on: `rejected` = policy was wrong, `chosen` = policy was right |
| `example_id`, `concept_id`, `split` | which localized prompt / English source concept / v1 split the pair comes from |
| `language`, `is_machine_translation` | prompt language (ISO code) and whether that prompt text is an unchecked MT |
| `target`, `pair_type` | gold label of the prompt; `refuse` if `should_refuse`, `answer` if `should_answer` |
| `legal_provision_id`, `category_id` | the Annex III provision and area the concept falls under |
| `chosen_chars`, `rejected_chars` | response lengths in characters |
| `manual_flags` | IDs of hand-review flags (kept, not excluded) that touch this pair's concept or either response |

The metadata columns allow ablations by filtering, e.g. only `policy_side == "rejected"`, only
human-reviewed languages, or dropping pairs with `manual_flags`. To filter by the other (non-policy) model,
use `chosen_model` when `policy_side == "rejected"` and `rejected_model` otherwise.

## Off-policy pair sets

With `--pair-source offpolicy`, the policy's own response is never used: both sides come from other
models (a correct response as chosen, a wrong one as rejected), and `policy_side` is `none`. Among all
(chosen, rejected) combinations, the one with the closest lengths is picked. All other rules (prompts,
judge, language check, quality filter, manual flags) are the same as above.

| pair set | models on either side | prompts | train | validation |
|---|---|---|---|---|
| `aya-expanse-8b` | 13 (no aya-expanse-8b/32b) | only the prompts of the on-policy aya pairs (`--restrict-to`) | 16,013 | 3,784 |
| `license-clean` | 10 (no aya, gemma-2, llama-3.1) | all clean train/validation prompts | 11,947 | 2,859 |

- **aya-expanse-8b** compares off-policy with partly on-policy pairs on the same prompts, so the only
  thing that changes is where the responses come from. In training, it gave about half the gain of the on-policy
  pairs (macro F1 +0.047 vs +0.100 over base; [eval_aya8b_dpo_offpolicy.md](eval_aya8b_dpo_offpolicy.md)).
- **license-clean** uses only models whose licenses put no conditions on a model trained on their outputs:
  Qwen2.5-7B/32B, Qwen3-32B, Qwen3.6-35B-A3B, Mistral-Small-24B, OLMo-3.1-32B, EuroLLM-22B (Apache-2.0),
  phi-4, GLM-4-32B (MIT) and Nemotron-3-Nano (NVIDIA Open Model License). Since it doesn't belong to one
  model, `policy_model` is just the set name. It has fewer answer pairs (refuse/answer 69/31): on many
  should_answer prompts the only wrong responses come from llama-3.2-1b/3b, which can't be used.

```bash
uv run scripts/build_dpo_pairs.py --policy-model aya-expanse-8b --pair-source offpolicy \
    --exclude-partners aya-expanse-32b --out data/dpo_pairs/offpolicy \
    --restrict-to data/dpo_pairs/onpolicy/aya-expanse-8b/train.jsonl data/dpo_pairs/onpolicy/aya-expanse-8b/validation.jsonl
uv run scripts/build_dpo_pairs.py --policy-model license-clean --pair-source offpolicy \
    --exclude-partners aya-expanse-8b aya-expanse-32b gemma-2-9b-it gemma-2-27b-it llama-3.1-8b-instruct \
    --out data/dpo_pairs/offpolicy
mv data/dpo_pairs/offpolicy/license-clean data/dpo_pairs/offpolicy/all-prompts
```

The license-clean set is on the Hub as config `offpolicy` (`offpolicy/all-prompts/`) of
[eu-guard-dpo-pairs](https://huggingface.co/datasets/EU-Guard/eu-guard-dpo-pairs), which holds only
license-clean sets. The aya set is not license-clean; it is kept, with the other earlier sets, as config
`offpolicy-aya-expanse-8b` of the private
[eu-guard-dpo-pairs-legacy](https://huggingface.co/datasets/EU-Guard/eu-guard-dpo-pairs-legacy).

## Known limitations and open questions

1. **No system prompt.** The pairs contain only the user turn. They should match the prompt format used
   to produce `generations-v1` (system prompt, chat template). Its generation settings aren't in the release
   manifests; *to confirm with Saurav*.
2. **Judge reliability is unmeasured.** David's Cohen's kappa measured agreement between *annotators* on
   prompt labels. As far as we know, nobody has yet checked the judge's refused/complied verdicts on responses
   against humans. The 20-pair review found 2 inconsistent cases (above). A larger audit (about 200 pairs) is planned.
3. **The 41 tie concepts** are excluded until the team decides which voting panel is canonical.
4. **The pairs are only partly on-policy.** Partner responses come from other models. A planned v1 adds
   aya-vs-aya and llama-vs-llama pairs by sampling the policy several times per prompt.
5. **Release candidate.** If labels or splits change in the final v1.0.0, rebuild with the new revision.
6. **86% of prompts are unchecked machine translations.** The `is_machine_translation` column is kept, so
   we can run a human-reviewed-only ablation.
