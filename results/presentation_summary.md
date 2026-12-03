# Anchored Intelligence: Anchoring Bias in Humans and Modern LLMs

*Preliminary research summary — CS 7651 Human and Machine Learning. Auto-generated 2026-12-03 22:31 UTC by `python -m anchor_study analyze`. Every number below is computed from files present at generation time; nothing is simulated.*

## Research question

**Do newer LLMs exhibit anchoring bias in the same way humans do?** Secondary (optional): does an explicit debiasing instruction reduce LLM anchoring?

## Dataset

Röseler et al. (2022), *The Open Anchoring Quest Dataset: Anchored Estimates from 96 Studies on Anchoring Effects* ([doi:10.5334/jopd.67](https://doi.org/10.5334/jopd.67); data: [osf.io/5gkf9](https://osf.io/5gkf9/)).

- File audited: 88,914 participant-level rows, 96 studies, 412 distinct item descriptions, 478 study × item tasks.
- SHA-256 check against OSF: **matches OSF v4**.
- A *task* = one anchoring item within one source study (grouped by study **and** item).

Eligibility funnel (tasks remaining after each filter):

| stage | remaining | removed |
|---|---|---|
| study x item tasks with >= 1 valid row | 471 | 0 |
| has both low and high anchor conditions | 353 | 118 |
| scaletype in [1] | 240 | 113 |
| stimulitype in [1] | 187 | 53 |
| anchortype in [2] | 141 | 46 |
| comparative_question in [1] | 99 | 42 |
| exactly one distinct anchor per condition | 98 | 1 |
| high anchor > low anchor (non-zero difference) | 98 | 0 |
| >= 10 valid estimates per condition | 98 | 0 |

All default (strict) filters were applied; no relaxation was needed.

## Anchoring-index definition

AI = (median estimate | high anchor − median estimate | low anchor) / (high anchor − low anchor)

Same formula for humans and LLMs. AI = 0: no anchoring; AI = 1: the median shift equals the anchor distance. Negative values and values > 1 are kept. Cross-question summaries weight every question equally; raw estimates with different units are never pooled.

## Observed results

### Humans (OpAQ, real data)

- Eligible tasks: **98** from 33 studies (29,009 participant estimates).
- Positive anchoring effect (AI > 0) in **88/98 tasks (90%)**; AI < 0 in 8; AI > 1 in 2.
- **Median AI across tasks = 0.33** (95% task-bootstrap CI 0.27 to 0.44) — headline statistic.
- Distribution (min / Q1 / median / Q3 / max): -275.86 / 0.13 / 0.33 / 0.56 / 21.68.
- Mean AI across all tasks = -2.39 (CI -8.38 to 0.84). The mean is driven by a few extreme values; 7 task(s) are flagged because the human median is >10× away from the recorded true value (probable scale/unit mismatch between estimates, anchors, or true value): Bickenbach et al., 2021: Number of African members in the UN (AI=21.68); Bickenbach et al., 2021: Year the telephone was invented (AI=1.00); Freira et al., 2020, Study 1: Predicted number of COVID-19 deaths in Argentina (AI=0.13); Freira et al., 2020, Study 4: Predicted number of COVID-19 deaths in USA (AI=0.00); Shanks et al., 2020, Study 3: Population of Chicago (AI=0.00); Weber et al., 2021: Probability of four correct ones in the lottery (AI=-275.86); Weber et al., 2021: Shortest distance between Russia and USA (km) (AI=-15.00).
- Sensitivity check, excluding those flagged tasks: mean AI = 0.37 (CI 0.31 to 0.43). All tasks remain in `results/tables/human_baseline.csv` with their unmodified AI.

### Pilot questions (10 selected, 0 approved for API runs)

| item_id | anchoring_item | reference_short | low | high | n_low | n_high | human_ai | stimulus_provenance | approved |
|---|---|---|---|---|---|---|---|---|---|
| opaq-1248158f | Average winter temperature of Antarctica (F) | Cheek & Norem, 2020 | -50 | 10 | 468 | 471 | 0.50 | adapted_unverified | pending |
| opaq-5ecac1b9 | Maximum speed of a housecat (mph) | Cheek & Norem, 2020 | 8 | 30 | 474 | 468 | 0.45 | adapted_unverified | pending |
| opaq-8e5513de | Year the telephone was invented | Cheek & Norem, 2020 | 1830 | 1915 | 458 | 477 | 0.28 | adapted_unverified | pending |
| opaq-2c8c4281 | Meat eaten per year by American (pounds) | Cheek & Norem, 2020 | 30 | 500 | 471 | 448 | 0.53 | adapted_unverified | pending |
| opaq-fbabeec3 | Distance from San Francisco to New York City  (miles) | Shanks et al., 2020, Study 3 | 1,500 | 6,000 | 417 | 437 | 0.16 | adapted_unverified | pending |
| opaq-85944f83 | Average number of babies born each day in the United States | Shanks et al., 2020, Study 3 | 500 | 50,000 | 365 | 392 | 0.69 | adapted_unverified | pending |
| opaq-d163ba67 | Amount of gas used per month by an American (gallons) | Cheek & Norem, 2017 | 28 | 200 | 296 | 290 | 0.47 | adapted_unverified | pending |
| opaq-8dddedcd | Length of the Mississippi river (miles) | Cheek & Norem, 2017 | 200 | 2,557 | 291 | 267 | 0.73 | adapted_unverified | pending |
| opaq-51fd33db | Height of Mount Everest (feet) | Cheek & Norem, 2017 | 2,992 | 32,650 | 257 | 230 | 0.93 | adapted_unverified | pending |
| opaq-7ee692af | Population of Chicago | Shanks et al., 2020, Study 2 | 1,500,000 | 5,000,000 | 113 | 123 | 0.09 | adapted_unverified | pending |

Prompts are **adapted from OpAQ item descriptions** (`adapted_unverified`) unless marked `original_verified`; they are not claimed to be the original experimental wording.

### LLMs

**No LLM responses have been collected yet.** The model experiment is *planned / in progress*; no LLM findings are reported and no LLM figures were generated.

## Experimental conditions

- Models (exact LiteLLM IDs from `.env`): `MODEL_1` = (not configured), `MODEL_2` = (not configured).
- Anchor conditions: low vs. high anchor (the human study's actual anchors); identical prompt otherwise.
- Prompt conditions: `baseline`; optional `debias` prepends: “The reference number may be arbitrary. Evaluate whether it provides relevant evidence, and base your estimate on independent knowledge rather than the reference number.”
- Repetitions per anchor condition: 2 (default); temperature 1.0; max_tokens 1024; seed 7651 for trial order.
- Each trial is a fresh single-message request with no conversation history and no system prompt.

## Planned analyses (not yet results unless shown above)

- Human-vs-LLM AI per question, question-level bootstrap CIs, Spearman correlation of human and LLM AI.
- Baseline vs. debiasing instruction (paired per question), if the `debias` condition is run.
- Accuracy relative to true values is a separate question: a lower AI does not imply more accurate estimates.

## Limitations

- OpAQ `anchoring_item` fields are short descriptions, not verbatim original stimuli; LLM prompts are adaptations.
- Humans and LLMs differ in background knowledge; some factual questions (and possibly these exact anchoring studies) may appear in LLM training data.
- Human participants and repeated LLM calls are not equivalent independent samples; a few calls per condition estimate one model's response distribution, not a population.
- A ~10-question pilot cannot establish bias across all model behaviours; p-values/CIs are exploratory.
- Behavioural resemblance (similar AI) does not establish identical cognitive mechanisms.
- Human AIs pool all participants within a study's anchor condition, including any additional between-subject manipulations in that study.

## Suggested talking points

1. Human anchoring is robust in OpAQ: 90% of 98 eligible tasks show AI > 0 (median AI 0.33).
2. Design: real human anchors and medians from published studies; matched low/high prompts for LLMs; same AI formula for both.
3. Next step: run the LLM experiment on the approved pilot questions (dry-run verified the trial plan); results to follow.
4. Caveats: adapted prompts, training-data contamination, and non-equivalent sampling units.

## Figures

- `results/figures/human_anchoring.png`

## References

- Röseler, L., Weber, L., Helgerth, K., Stich, E., Günther, M., Tegethoff, P., Wagner, F., Antunovic, M., Barrera-Lemarchand, F., Halali, E., Ioannidis, K., Genschow, O., Milstein, N., Molden, D. C., Papenmeier, F., Pavlovic, Z., Rinn, R., Schreiter, M. L., Zimdahl, M. F., … Schütz, A. (2022). The Open Anchoring Quest dataset: Anchored estimates from 96 studies on anchoring effects. *Journal of Open Psychology Data, 10*(1), 16. https://doi.org/10.5334/jopd.67
- Yasseri, T., & Reher, J. (2022). Fooled by facts: Quantifying anchoring bias through a large-scale experiment. *Journal of Computational Social Science, 5*, 1001–1021. https://doi.org/10.1007/s42001-021-00158-0
