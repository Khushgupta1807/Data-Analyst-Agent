# Live evaluation protocol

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
