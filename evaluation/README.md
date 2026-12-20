# Evaluation

Two Groq models completed 60 synthetic trials across 50 distinct input/question pairs. Each received five shared advanced questions, five shared document questions and a disjoint subset of 40 arithmetic tasks. The 20B free quota ran out after 17 arithmetic questions, so the 120B model handled 23. Latency and token means include all recorded trials for each model, including one retrieval-only answer each.

| Groq model | Exact numbers | Advanced subset | Mean time | Mean tokens |
|---|---:|---:|---:|---:|
| openai/gpt-oss-20b | 22/22 | 5/5 | 1.62 s | 1,619 |
| openai/gpt-oss-120b | 27/28 | 4/5 | 1.32 s | 1,305 |

Both models cited the correct sources on the two answerable document questions and acknowledged all three evidence gaps. A separate review flagged one unsupported explanation in ten document trials. The 120B model proposed sales volume or pricing power without evidence. It also returned 45 instead of 85 on a grouped-profit question. These are small synthetic checks. Inspect the [20B results](gpt-oss-20b.csv) and [120B results](gpt-oss-120b.csv).

## Scoring

The suite runs 27 synthetic tasks on GPT-OSS 20B and 33 on GPT-OSS 120B. The last three arithmetic tasks originally allocated to 20B moved to 120B when the 20B request allowance ran out. The first ten are shared across models. The remaining tasks use disjoint scales of the same five basic operations. Compare the shared cases directly. The aggregate scores describe performance on these small fixtures.

| Cases | Task | Scoring |
|---|---|---|
| 1–5 | Filter, margin, growth, grouped ranking, derived cost | A plain number equal to the independently specified answer |
| 6–7 | Two-document synthesis and a single-source answer | Check source coverage, citation IDs and factual support separately |
| 8–10 | Missing freight driver, hiring count and dividend | Explicit acknowledgment of missing evidence or no match |
| 11 onward | Sum, mean, median, minimum, maximum | Exact numeric equality on three-row datasets |

A completed task returned a result. This includes explicit evidence gaps and retrieval-only answers. A number in prose fails the numeric format check. Latency includes local computation and any retries within the recorded attempt, excluding pacing and interrupted requests. Tokens come from provider callbacks. Zero calls are possible for rejected retrievals. The first 57 rows captured total tokens only. Historical cost is blank for those rows. The suite now also captures input and output counts for future cost estimates.

The [document review](document-review.csv) records a separate qualitative assessment of each answer against the three source sentences in [live_suite.py](../live_suite.py). A response containing any unsupported factual explanation is flagged once. A suggestion to investigate a possible cause is distinct from asserting that cause. Blank fields are inapplicable. These judgments cover a small synthetic set, with no independent human annotation.

## Reproduce

Use a project environment with the dependencies in the root README. Set GROQ_API_KEY locally. The suite sends synthetic data to Groq. Each command resumes a checkpoint in the working directory. Use an empty output directory for fresh runs and check your account limits first.

```sh
python live_suite.py openai/gpt-oss-20b --output-dir runs
python live_suite.py openai/gpt-oss-120b --output-dir runs
```

Upload the generated CSVs under **Model evaluation**. The dashboard shows the bundled results until files are selected. A new run requires its own qualitative review.

## Local checks and alternative models

```sh
python -m unittest -v
python benchmark.py --output offline.csv
python evaluate_retrieval.py
```

The offline numerical fixture supplies the correct plan and answer for 50 synthetic cases (five operations at ten scales). It tests the pipeline and scorer. The retrieval benchmark uses five labeled passages with real embeddings, a multi-PDF source check and two unanswerable questions. Retrieval can return a related passage even when the answer is absent.

To evaluate a live model, set its environment variable from llm_config.py and run the following command. Each run makes at least 100 model calls if all cases finish and may incur provider charges.

```sh
python benchmark.py --provider Groq --model openai/gpt-oss-20b --output groq.csv
```

Upload result files to the Model evaluation tab. Accuracy requires an exact numeric response. Completion measures successful graph returns. Failed requests count as incorrect. Missing token and cost data are excluded from averages. Review claim support manually against the passages.
