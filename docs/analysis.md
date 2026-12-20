# How an answer is built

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

## Source files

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
