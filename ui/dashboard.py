"""Reusable Streamlit views for inputs, analysis results and evaluations."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def cards(kind, values):
    for column, (label, value) in zip(st.columns(len(values)), values.items()):
        column.markdown(
            f'<div class="{kind}-card"><div class="{kind}-value">{value}</div>'
            f'<div class="{kind}-label">{label}</div></div>',
            unsafe_allow_html=True,
        )


def preview(df):
    cards(
        "kpi",
        {
            "Rows": f"{len(df):,}",
            "Columns": len(df.columns),
            "Numeric": len(df.select_dtypes(include="number").columns),
            "Categorical": len(
                df.select_dtypes(include=["object", "category", "string"]).columns
            ),
            "Missing": f"{df.isna().mean().mean():.1%}",
        },
    )
    st.subheader("Data preview")
    st.dataframe(df.head(), width="stretch", height=200)


def results(result, df, provider):
    st.subheader("Insight report")
    st.write(result["output"])
    labels = [step["node"].title() for step in result["intermediate_steps"]]
    st.caption(" → ".join(labels))
    report = ["# Analysis report", result["llm_name"], result["output"]]
    for number, (name, page, excerpt) in enumerate(result["sources"], 1):
        title = f"[{number}] {name} · page {page}"
        with st.expander(title):
            st.text(excerpt)
        report.extend([title, excerpt])
    if result["table"] is not None:
        report.extend(
            ["## Calculated results", "```csv\n" + result["table"].to_csv() + "```"]
        )
    st.download_button(
        "Download report", "\n\n".join(report), "analysis.md", "text/markdown"
    )
    usage = result["token_stats"]
    compression = result["compression"]
    values = {}
    if df is not None:
        values.update(
            {
                "Before": compression["raw_context_tokens"],
                "After": compression["compressed_context_tokens"],
                "Saved": f"{compression['compression_pct']}%",
            }
        )
    values.update(
        {
            "Input tokens": usage["total_input_tokens"],
            "Output tokens": usage["total_output_tokens"],
            f"Est. cost ({provider})": f"${usage['estimated_cost_usd']:.4f}",
        }
    )
    st.subheader("Token usage")
    cards("token", values)
    with st.expander(f"Per-step breakdown ({usage['num_llm_calls']} LLM calls)"):
        if usage["per_step"]:
            st.dataframe(pd.DataFrame(usage["per_step"]), width="stretch")

    if result["table"] is not None:
        st.subheader("Calculated results")
        st.dataframe(result["table"], width="stretch")
        st.download_button(
            "Download calculated results",
            result["table"].to_csv(),
            "results.csv",
            "text/csv",
        )
    charts = result["charts"]
    if charts:
        st.subheader("Visualizations")
    for index in range(0, len(charts), 2):
        pair = charts[index : index + 2]
        for column, html in zip(st.columns(len(pair)), pair):
            with column:
                st.iframe(html, height=450)
    if df is not None:
        st.subheader("Dataset summary")
        st.dataframe(df.describe(include="all").T, width="stretch", height=300)
    with st.expander("LangGraph workflow"):
        for step in result["intermediate_steps"]:
            st.write(step["node"].title())
            st.json(step)


def evaluation():
    st.subheader("Model comparison")
    files = st.file_uploader(
        "Compare benchmark CSVs", type="csv", accept_multiple_files=True
    )
    paths = sorted(
        (Path(__file__).resolve().parents[1] / "evaluation").glob("gpt-oss-*.csv")
    )
    if not files and not paths:
        st.info("Upload a benchmark CSV to compare runs.")
        return
    try:
        scores = pd.concat(
            [pd.read_csv(file) for file in files or paths], ignore_index=True
        )
        if "kind" in scores:
            kind = st.selectbox(
                "Question group", ["All", *scores.kind.dropna().unique()]
            )
            if kind != "All":
                scores = scores[scores.kind == kind]
        for key in ["completed", "correct"]:
            scores[key] = (
                scores[key].astype(str).str.lower().replace({"true": "1", "false": "0"})
            )
            scores[key] = pd.to_numeric(scores[key], errors="coerce")
        summary = scores.groupby("model").agg(
            Cases=("completed", "size"),
            Completion=("completed", "mean"),
            Scored=("correct", "count"),
            Accuracy=("correct", "mean"),
            Seconds=("seconds", "mean"),
            Tokens=("tokens", "mean"),
        )
        if "cost" in scores and scores.cost.notna().all():
            summary["Estimated USD"] = scores.groupby("model").cost.mean()
    except (ValueError, KeyError, TypeError):
        st.error("Choose results exported by benchmark.py or live_suite.py.")
        return
    if not files:
        st.caption(
            "Groq live runs on synthetic inputs. Both models received the same advanced and document questions. Basic numerical cases use different scales. Only numerical answers count toward accuracy."
        )
    st.dataframe(
        summary,
        width="stretch",
        column_config={
            name: st.column_config.ProgressColumn(
                name, min_value=0.0, max_value=1.0, format="percent"
            )
            for name in ["Completion", "Accuracy"]
        },
    )
    left, right = st.columns(2)
    for column, metric, title in [
        (left, "Seconds", "Mean latency (seconds)"),
        (right, "Tokens", "Mean tokens per question"),
    ]:
        chart = px.bar(
            summary.reset_index(),
            x="model",
            y=metric,
            color="model",
            title=title,
            text_auto=".3g",
        )
        chart.update_layout(
            showlegend=False, height=310, xaxis_title=None, yaxis_title=None
        )
        column.plotly_chart(chart, width="stretch")
    if not files and kind in ("All", "documents"):
        st.subheader("Document evidence review")
        audit = pd.read_csv(paths[0].parent / "document-review.csv")
        st.caption(
            "Separate review of the bundled answers. Unsupported answers contain at least one factual explanation missing from the sources. Blank checks do not apply."
        )
        st.dataframe(
            audit.groupby("model").agg(
                Reviewed=("case", "size"),
                Unsupported=("unsupported_answer", "sum"),
                Correct_citations=("correct_core_citations", "sum"),
                Gaps_acknowledged=("evidence_gap_acknowledged", "sum"),
            ),
            width="stretch",
        )
        with st.expander("Review notes"):
            st.dataframe(
                audit[["model", "case", "review"]], hide_index=True, width="stretch"
            )
    if st.checkbox("Show failed runs or incorrect numbers only"):
        scores = scores[(scores.completed == 0) | (scores.correct == 0)]
    st.dataframe(scores, width="stretch", hide_index=True)
    st.download_button(
        "Download comparison", scores.to_csv(index=False), "comparison.csv", "text/csv"
    )
