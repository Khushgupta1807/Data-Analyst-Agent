# Data Analyst Agent

Streamlit dashboard for CSV analysis, PDF questions and combined reports. Choose a configured Groq, OpenAI, Gemini or Anthropic model and enter its key in the sidebar. Provider availability and charges depend on the selected account and model.

[Live evaluation protocol](evaluation/README.md) · [Sample business CSV](sample_business.csv) · [Document review](evaluation/document-review.csv)

## Live benchmark

Two Groq models completed 60 synthetic trials across 50 distinct input/question pairs. Each received five shared advanced questions, five shared document questions and a disjoint subset of 40 arithmetic tasks. The 20B free quota ran out after 17 arithmetic questions, so the 120B model handled 23. Latency and token means include all recorded trials for each model, including one retrieval-only answer each.

| Groq model | Exact numbers | Advanced subset | Mean time | Mean tokens |
|---|---:|---:|---:|---:|
| openai/gpt-oss-20b | 22/22 | 5/5 | 1.62 s | 1,619 |
| openai/gpt-oss-120b | 27/28 | 4/5 | 1.32 s | 1,305 |

Both models cited the correct sources on the two answerable document questions and acknowledged all three evidence gaps. A separate review flagged one unsupported explanation in ten document trials. The 120B model proposed sales volume or pricing power without evidence. It also returned 45 instead of 85 on a grouped-profit question. These are small synthetic checks. Inspect the [20B results](evaluation/gpt-oss-20b.csv), [120B results](evaluation/gpt-oss-120b.csv) and [scoring protocol](evaluation/README.md).

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV, text-based PDFs, or both. Try “Average Profit by Region”. The first PDF request downloads MiniLM weights via FastEmbed. Embeddings and the FAISS index run locally. The selected chat provider receives dataset previews, statistics and relevant document excerpts.

## Example walkthrough

1. Choose Groq and GPT-OSS 20B, enter a key, and upload the sample CSV.
2. Ask “Which region had the highest total revenue?” The North region leads with 7,049.26 in revenue.
3. Ask “Which five products earned the least total profit?” Granola Mix ranks lowest at 44.90. Check the remaining products before downloading the Markdown report and CSV.
4. Clear the CSV and upload the [sales](output/pdf/sales.pdf) and [cost](output/pdf/cost.pdf) PDFs for a separate scenario. Ask “Why did revenue grow while profit fell?” Inspect the exact page excerpts before relying on a claim.
5. Open **Model evaluation** to compare the bundled live trials. No API key is needed to inspect saved results.

## Workflow

```mermaid
flowchart TD
    Input[CSV or PDFs] --> Route{Supervisor}
    Route -->|CSV| Clean[Clean if needed]
    Clean --> Plan[Plan operations]
    Plan --> Check{Validate and calculate}
    Check -->|Invalid, up to two retries| Plan
    Check -->|Valid| Charts[Results and charts]
    Charts -->|CSV only| Write[Write report]
    Charts -->|With PDFs| Search[Hybrid retrieval]
    Route -->|PDF only| Search
    Search --> Write
    Write -->|Document claims| Review{Check cited evidence}
    Review -->|One correction| Write
    Review --> Answer[Report or evidence gap]
    Write -->|CSV only| Answer
```


- LangGraph routes by input type and missing values. Cleaning removes entirely empty rows and columns. Aggregations ignore missing values.
- The planner and report writer use separate prompts on the selected model. The planner returns a structured plan. Python validates column names and operations and runs the calculations. Invalid plans get up to two retries.
- Pandas computes the results. Plotly creates up to seven charts according to the columns available. Streamlit keeps charts in memory. CLI calls return temporary file paths.
- For document questions, LangGraph retrieves relevant passages, drafts an answer and checks the cited evidence. Expand a citation to see its PDF, page and excerpt.
- The workflow panel shows the path, validation feedback and calculated evidence. Compression compares previews only. Token counts may be estimated, and costs use uncached list rates for [Groq 20B](https://console.groq.com/docs/model/openai/gpt-oss-20b) and [Groq 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b), with approximate provider rates for other models. These are estimates, independent of free allowances.

## Document analysis

Upload one or more text PDFs and ask a question such as “Why did revenue grow while profit fell?” Leave the question blank for an overview. Scans require OCR. Give different files distinct names.

1. PyMuPDF extracts each page in reading order. Chunks preserve sentence boundaries where possible, with an 800-character maximum and up to 120 characters of overlap. Page numbers start at one.
2. MiniLM embeds batches of 64 passages. A session stores the eight most recently used document indexes in memory. Changing file contents invalidates reuse. Removing all PDFs clears the session cache. Python callers can reuse a `retrieval.DocumentCache` by passing `cache=cache` to `run_agent`.
3. BM25Plus and FAISS cosine rankings are combined by reciprocal rank fusion. The initial cosine cutoff is 0.38. Generic overviews and exact identifier matches bypass it. Up to six passages are selected, prioritizing coverage across relevant files. Broad summaries sample the document.
4. A PDF-only query with no relevant passages skips generation. CSV calculations remain available if PDF evidence is missing. For cited answers, a separate call to the selected model checks support and may trigger one rewrite. A rejected claim can yield `INSUFFICIENT EVIDENCE`. Model review can miss errors and uses extra tokens.

## Code layout

- `app.py` launches Streamlit. `ui/` contains dashboard views and styles.
- `agent.py` runs the analysis. `workflow.py` defines routing and retries.
- `analytics_engine.py` and `charts.py` handle calculations and visualizations.
- `rag/` contains extraction, hybrid search, caching and evidence review. `retrieval.py` exposes the public helpers.
- `llm_config.py` and `token_tracker.py` handle providers and usage.
- `tests/` contains offline regression tests. The benchmark scripts run separately.

## Analytical questions

Enter a question in **Analysis focus**. Check the calculated results table alongside the report. Expand the workflow to inspect the selected columns and filters.

| Example question | Calculation |
|---|---|
| Which region had the highest revenue growth and largest profit margin decline from 2024 to 2025? | Year-over-year totals by region, percentage growth and percentage-point changes |
| Show monthly revenue and cost for online orders over 100 | Combined filters and calendar aggregation |
| Which five products have the lowest total profit? | Ascending grouped ranking after calculating revenue minus cost |
| How strongly are quantity and discount correlated? | Pearson correlation using pairwise complete observations |
| Which transactions have unusually high or low revenue within each region? | Values outside Q1 − 1.5 × IQR or Q3 + 1.5 × IQR |
| Show unit profit for each order | Ordered arithmetic calculations with column names or numeric constants |

One aggregation applies to all selected metrics. Margin is 100 × total profit / total revenue using rows with both values. Growth is 100 × (current − baseline) / baseline. A zero denominator gives an undefined result. Comparisons use matched periods only. Daily, monthly, quarterly and annual periods support previous period, year-over-year and first-to-last comparisons. Use ISO dates or four-digit years. Ranking returns up to N records, breaking ties in table order. Record numbers start at one for the first data row.

The writer sees the first 40 result rows plus growth and margin-change extremes. The Streamlit table contains the full calculated result. A plan can be structurally valid and still misinterpret a question. Check the grouping, date range and formulas in the workflow panel.

## Evaluation

```sh
python -m unittest -v
python benchmark.py --output offline.csv
python evaluate_retrieval.py
```

The offline numerical fixture supplies the correct plan and answer for 50 synthetic cases (five operations at ten scales). It tests the pipeline and scorer. The separate retrieval benchmark uses five labeled passages with real embeddings, a multi-PDF source check and two unanswerable questions. Retrieval can return a related passage even when the answer is absent.

To evaluate a live model, set its environment variable from llm_config.py and run the following command. Each run makes at least 100 model calls if all cases finish and may incur provider charges.

```sh
python benchmark.py --provider Groq --model openai/gpt-oss-20b --output groq.csv
```

Upload result files to the Model evaluation tab. Accuracy requires an exact numeric response. Completion measures successful graph returns. Failed requests count as incorrect. Missing token and cost data are excluded from averages. Review claim support manually against the passages.

At revision 3f0a29e a scripted response generating no charts returned seven pre-existing chart paths. The sample_business.csv preview estimate was 966 tokens before compression and 805 after. This is an offline regression baseline. Live before-and-after accuracy has yet to be measured.
