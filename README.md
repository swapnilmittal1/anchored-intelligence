# Anchored Intelligence: Comparing Anchoring Bias in Humans and Modern Large Language Models

This code loads the Open Anchoring Quest CSV and checks that the columns and numbers are usable. It drops rows that are missing a low or high anchor, or that do not have a numeric estimate. It groups what remains by study and question. A task is kept only when it has one low anchor, one high anchor, an open numeric answer, no extra stimulus, a fixed unexplained anchor, a comparative question, at least 10 estimates on each side, and a real gap between the anchors. For every kept task it computes an anchoring index: the median estimate under the high anchor minus the median estimate under the low anchor, divided by the high anchor minus the low anchor. It saves those results and a human-only chart. It then picks 10 of those questions, writes a prompt from each dataset description with an `{anchor}` slot, and will not call a model until those prompts are marked approved. After approval it sends each prompt to two models through LiteLLM, once with the low anchor and once with the high anchor, two times each, and again with a debiasing sentence added in front. Every call is a new request. It stores the raw reply and keeps a number only when the reply contains exactly one. It computes the same index for each model and question, compares it with the human index, and writes the comparison tables, charts, and a markdown summary. A dry run sends no API calls, and the code does not invent human responses.

**Research question:** *Do newer LLMs exhibit anchoring bias in the same way humans do?*
Secondary question: does an explicit debiasing instruction reduce LLM anchoring?

## What the pipeline does

| Step | Command | Output |
|---|---|---|
| Download data | `python -m anchor_study fetch-data` | `data/raw/OPAQ_JOPD.csv` (SHA-256 checked against OSF) |
| Audit + human baseline | `python -m anchor_study audit` | `data/processed/candidate_questions.csv`, `task_eligibility.csv`, `filter_funnel.csv` |
| Pick pilot questions | `python -m anchor_study prepare --n 10` | `data/processed/selected_questions.csv` (all `approved = pending`) |
| Check review status | `python -m anchor_study review` | lists rows still needing approval |
| Plan LLM run (free) | `python -m anchor_study run --dry-run` | expected API calls, `results/raw/dry_run_plan.csv`, `results/raw/prompt_preview.csv` |
| Run LLM experiment | `python -m anchor_study run --conditions baseline --repeats 2` | `results/raw/llm_responses.jsonl` + `.csv` |
| Analyze + figures | `python -m anchor_study analyze` | `results/tables/*.csv`, `results/figures/*.png`, `results/presentation_summary.md` |

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes `python -m anchor_study` and `anchor-study` available
```

### Dataset

The human data are **never simulated**. Download the real OpAQ CSV (45 MB):

```bash
python -m anchor_study fetch-data
```

or manually: open <https://osf.io/5gkf9/>, download `OPAQ_JOPD.csv`, and save it as `data/raw/OPAQ_JOPD.csv`.
The expected SHA-256 (OSF file version 4) is in `config.yaml`; `audit` reports whether your file matches.
The CSV is git-ignored, so every fresh clone needs this step.

### API keys

```bash
cp .env.example .env
```

Edit `.env`:

- `MODEL_1`, `MODEL_2`: exact [LiteLLM model IDs](https://docs.litellm.ai/docs/providers). The checked-in
  pair is `groq/openai/gpt-oss-120b` and `groq/qwen/qwen3.8-27b`: two current models, one free Groq key, and a
  separate 1,000-request daily cap for each model. A baseline run uses 40 calls per model, so it finishes in one
  shot. Models are never substituted: if a variable is empty the run refuses to start.
- `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`: only the keys for the providers you
  actually selected are required. For the default pair, only `GROQ_API_KEY` is needed
  ([create one here](https://console.groq.com/keys); no card).

Calls are spaced 8 seconds apart so they stay under Groq's free 8,000 tokens/minute cap. A baseline run is about
15 minutes. Rate limits are retried automatically. Gemini's free daily cap is too small for this pilot, which is
why it is not the default.

## Workflow

### 1. Audit the dataset

```bash
python -m anchor_study audit
```

The audit prints the column names, row count, missing values, number of studies and items, row-level cleaning
counts, and the number of tasks remaining after each filter. A **task** is one anchoring item within one source study
(`reference_short` × `anchoring_item`), because the same item description (for example, "Year the telephone was
invented") appears in several studies with different anchors and samples.

These default filters are applied in order (codes from the official OpAQ codebook):

1. The task has both a low-anchor and a high-anchor condition.
2. `scaletype == 1`: open response scale.
3. `stimulitype == 1`: no additional information besides the anchoring question.
4. `anchortype == 2`: fixed anchor provided without explanation.
5. `comparative_question == 1`: a comparative ("higher or lower than X?") question was asked.
6. Exactly one distinct anchor value in each condition.
7. High anchor > low anchor (non-zero difference).
8. At least 10 valid estimates in each condition.

Rows with missing or non-numeric condition codes, anchors, or estimates are dropped and counted. Filters are never
relaxed automatically. If too few tasks survive, the audit names the most restrictive stage. You can then edit
`filters:` in `config.yaml` (set a code filter to `null` or lower `min_n_per_condition`). Every relaxation is printed
by `audit` and listed in the presentation summary.

### 2. Select and review pilot questions

```bash
python -m anchor_study prepare --n 10
python -m anchor_study review
```

`prepare` picks about 10 eligible tasks that:

- have a recorded true value;
- pass a plausibility screen (the human median is within 10× of the true value; larger gaps suggest a unit mismatch);
- are simple factual questions (keyword screen in `config.yaml`);
- have an item description that permits an unambiguous adapted prompt.

It keeps one study per distinct item (the one with the largest sample), favours large human samples, and spreads
the picks across task types.

**OpAQ's `anchoring_item` is a description, not the original stimulus.** Every generated `prompt_template` is
therefore labelled `stimulus_provenance = adapted_unverified`. For each row in
`data/processed/selected_questions.csv`:

1. Check `prompt_template` (it must contain exactly one `{anchor}` placeholder), `unit`, `low_anchor_text`, and
   `high_anchor_text` against the source study (`source_link`).
2. Set `approved` to `yes` or `no`. Rows marked `no` are skipped.
3. Only if you have the original wording, paste it in and set `stimulus_provenance = original_verified`.

`prepare` refuses to overwrite a reviewed file unless you pass `--force`. Paid runs are blocked while any row is
`pending`. `run --dry-run` writes every exact prompt to `results/raw/prompt_preview.csv` to make review easier.

### 3. Dry run (makes zero API calls)

```bash
python -m anchor_study run --dry-run
python -m anchor_study run --dry-run --conditions baseline,debias
```

The dry run prints the models and generation settings, the number of trials, the number already completed, and the
**expected number of API calls**. It also lists anything that would block a real run: missing model IDs, missing
keys, or pending reviews. It never imports or calls the LiteLLM completion function.

### 4. Run the experiment

```bash
python -m anchor_study run --conditions baseline --repeats 2
# optional secondary experiment, after the baseline is done:
python -m anchor_study run --conditions baseline,debias --repeats 2
```

The design is models × approved questions × prompt conditions × {low, high} anchors × repeats. With two models,
10 questions, and the baseline condition only, that is 80 calls.

Experimental controls:

- **Fresh request per trial.** Each call sends a single user message with no system prompt and no previous trials
  in context.
- **Identical prompts across anchor conditions.** The low and high prompts differ only in the anchor number. The
  `debias` condition prepends the configured instruction.
- **Seeded order.** Trial order is shuffled with a fixed seed (`experiment.seed`).
- **Recorded settings.** Exact model IDs (configured and provider-reported), temperature, max tokens, and timeout
  are stored with every response. `temperature` is configurable. Some models, such as certain reasoning models,
  reject non-default temperatures. For those, add `model_overrides: {"<model id>": {temperature: null}}` in
  `config.yaml`; the omission is recorded in that model's `generation_settings`. Nothing is dropped silently, and
  an unsupported parameter stops the run with the provider's error.
- **Retries.** Rate limits, timeouts, connection errors, and 5xx responses are retried up to `max_retries` times
  with exponential backoff. Authentication, not-found, and bad-request errors are recorded, then the run stops.
- **Resume safety.** Every result is appended to `results/raw/llm_responses.jsonl` immediately. Re-running the
  same command skips trials that already have a response, including unparseable ones (they are never re-rolled).
  Only trials that failed with an API error are retried. If you change settings or prompts, the run refuses to mix
  them with old trials; move the JSONL aside to start fresh.
- **Confirmation.** A paid run asks for confirmation. Add `--yes` to skip the prompt (required for
  non-interactive use).

Each record includes the question and study IDs, provider, model ID, anchor condition and value, prompt condition,
the full prompt, the raw response, the parsed estimate, the parse status, repeat number, trial ID, run ID, UTC
timestamp, generation settings, status and error, latency, and token usage when the provider returns it.

**Parsing.** A response is accepted only when it contains exactly one unambiguous number. Commas as thousands
separators, negatives, and decimals are handled. Ranges, multiple numbers, malformed separators such as `1,5`, and
scale words such as "2.7 million" are flagged (`invalid_response`) rather than guessed. Flagged responses remain
in the CSV with a `candidate_value` for manual inspection.

### 5. Analyze

```bash
python -m anchor_study analyze
```

The anchoring index is the same for humans and LLMs:

```
AI = (median estimate | high anchor − median estimate | low anchor) / (high anchor − low anchor)
```

Negative values and values above 1 are kept as they are. Cross-question summaries give each question equal weight,
and raw estimates are never pooled across items with different units.

Outputs:

- `results/tables/human_baseline.csv`: every eligible task with low/high medians, AI, participant-bootstrap CI,
  sample sizes, design codes, a plausibility flag, and the source link.
- `results/tables/human_summary.csv`: fraction of tasks with positive anchoring, distribution, median and mean AI
  with question-level bootstrap CIs, and a sensitivity check that excludes scale-flagged tasks.
- `results/figures/human_anchoring.png`: human-only chart (distribution across tasks, plus the pilot questions).
- Only when LLM responses exist:
  - `results/tables/llm_summary.csv` (per model × condition × question);
  - `llm_model_summary.csv`;
  - `human_vs_llm_comparison.csv`;
  - `debias_comparison.csv`;
  - figures `human_vs_llm.png`, `question_comparison.png`, `human_llm_scatter.png`, `debias_comparison.png`.
- `results/presentation_summary.md`: the research question, dataset, funnel, definitions, observed results,
  experimental conditions, limitations, talking points, and references.

When there are no LLM responses, no LLM tables or figures are produced (stale ones are deleted), and the summary
states that the model experiment is planned or in progress. Statistics such as question-level bootstrap CIs,
Wilcoxon signed-rank tests on LLM − human differences, and Spearman correlations are labelled exploratory. Off-scale
values in figures are drawn at the axis edge and labelled with their true value.

## Configuration

All tunable settings live in `config.yaml`:

- `filters`: eligibility filters;
- `selection`: pilot screens;
- `experiment`: repeats, seed, temperature, `max_tokens`, retries, per-model overrides, and the debiasing
  instruction;
- `analysis`: bootstrap iterations and the CI level.

## Repository layout

```
config.yaml               experiment configuration
.env.example              model IDs + API keys template
data/raw/                 OPAQ_JOPD.csv (downloaded, git-ignored)
data/processed/           candidate_questions.csv, selected_questions.csv, task_eligibility.csv, filter_funnel.csv
src/anchor_study/
  data.py                 loading, schema validation, cleaning, study×item grouping, filter funnel
  stats.py                anchoring index, bootstrap helpers
  human.py                human baseline statistics
  questions.py            pilot selection, prompt adaptation, review validation
  parsing.py              strict numeric parsing of model output
  runner.py               LiteLLM experiment runner (dry run, retries, resume)
  analysis.py             matched human-vs-LLM analysis
  plotting.py             presentation figures
  report.py               presentation_summary.md
  pipeline.py, cli.py     orchestration and command line
results/raw|tables|figures
tests/                    pytest suite (synthetic fixtures only)
```

## Tests

```bash
python -m pytest
```

The tests cover:

- anchoring-index calculations;
- study × item grouping and every filter branch;
- missing and non-numeric estimates;
- output parsing;
- duplicate-call prevention and resume;
- retry and backoff;
- dry-run behaviour (zero calls);
- review gating;
- analysis and plotting.

All test data are synthetic, clearly labelled, and written only to temporary directories. They are never used in
research outputs.

## Limitations

- Some OpAQ question descriptions are not verbatim original stimuli; LLM prompts are adaptations
  (`adapted_unverified`) unless verified.
- Human participants and LLMs may have different background knowledge.
- Some factual questions, and possibly the anchoring studies themselves, may have appeared in LLM training data.
- A small pilot (about 10 questions, 2 repetitions) is not a definitive test of bias across all model behaviours.
- Behavioural resemblance does not establish identical cognitive mechanisms.
- Human participants and repeated LLM calls are not equivalent independent samples.
- A lower anchoring index does not necessarily mean better numerical accuracy.
- Human AIs pool all participants in a study's anchor condition, including any other between-subject
  manipulations in that study. A few OpAQ tasks show apparent unit or scale mismatches between estimates, anchors,
  and true values. They are kept in the baseline table, flagged, and excluded from the pilot selection.

## References

- Röseler, L., Weber, L., Helgerth, K., Stich, E., Günther, M., Tegethoff, P., Wagner, F., Antunovic, M.,
  Barrera-Lemarchand, F., Halali, E., Ioannidis, K., Genschow, O., Milstein, N., Molden, D. C., Papenmeier, F.,
  Pavlovic, Z., Rinn, R., Schreiter, M. L., Zimdahl, M. F., … Schütz, A. (2022). The Open Anchoring Quest dataset:
  Anchored estimates from 96 studies on anchoring effects. *Journal of Open Psychology Data, 10*(1), 16.
  <https://doi.org/10.5334/jopd.67>. Data: <https://osf.io/5gkf9/>
- Yasseri, T., & Reher, J. (2022). Fooled by facts: Quantifying anchoring bias through a large-scale experiment.
  *Journal of Computational Social Science, 5*, 1001–1021. <https://doi.org/10.1007/s42001-021-00158-0>
