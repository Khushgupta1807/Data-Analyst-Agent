"""CSV analysis entry point and context compression."""

import io
import os
import tempfile
from pathlib import Path

import pandas as pd

from token_tracker import TokenTracker, count_tokens
from workflow import build_graph

# --- prompt compression ---

MAX_HEAD_ROWS = 3
MAX_COLS_IN_DESCRIBE = 12
MAX_STR_COL_WIDTH = 30
MAX_INFO_LINES = 25


def compress_head(df):
    """Limit preview rows and truncate long strings."""
    sample = df.head(MAX_HEAD_ROWS).copy()
    for col in sample.select_dtypes(include=["object", "string"]):
        sample[col] = sample[col].astype(str).str[:MAX_STR_COL_WIDTH]
    return sample.to_string()


def compress_info(df):
    """Compact version of df.info() — just dtypes and null counts."""
    buf = io.StringIO()
    df.info(buf=buf)
    lines = buf.getvalue().split("\n")
    if len(lines) > MAX_INFO_LINES:
        kept = lines[:5] + lines[5 : MAX_INFO_LINES - 2] + ["...", lines[-2]]
        return "\n".join(kept)
    return "\n".join(lines)


def compress_describe(df):
    """If too many columns, only describe the most interesting ones."""
    if df.shape[1] > MAX_COLS_IN_DESCRIBE:
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        keep = (num_cols + cat_cols)[:MAX_COLS_IN_DESCRIBE]
        desc = (
            df[keep or list(df.columns[:MAX_COLS_IN_DESCRIBE])]
            .describe(include="all")
            .to_string()
        )
        return f"(showing {len(keep)}/{df.shape[1]} columns)\n{desc}"
    return df.describe(include="all").to_string()


def run_agent(
    csv_path,
    df,
    llm,
    llm_name,
    provider="Groq",
    question="",
    *,
    inline=False,
    documents=(),
    cache=None,
    on_step=None,
):
    """Run the graph with isolated state and optional in-memory charts."""
    raw_tokens = comp_tokens = 0
    comp_context = ""
    if df is None and not documents:
        raise ValueError("Upload a CSV or PDF.")
    if df is not None:
        # raw context (before compression) for comparison
        buf_raw = io.StringIO()
        df.info(buf=buf_raw)
        raw_context = (
            df.head().to_string()
            + buf_raw.getvalue()
            + df.describe(include="all").to_string()
        )
        raw_tokens = count_tokens(raw_context)

        # compressed context
        comp_head = compress_head(df)
        comp_info = compress_info(df)
        comp_describe = compress_describe(df)
        comp_context = comp_head + comp_info + comp_describe
        comp_tokens = count_tokens(comp_context)

    saved_tokens = raw_tokens - comp_tokens
    compression_pct = (
        round((saved_tokens / raw_tokens) * 100, 1) if raw_tokens > 0 else 0
    )

    tracker = TokenTracker(provider=provider, model=getattr(llm, "model_name", None))
    graph = build_graph(
        llm,
        comp_context,
        question.strip() or "Summarize the key findings",
        documents,
        cache,
    )
    steps = []
    result = {}
    for update in graph.stream(
        {"data": df}, config={"callbacks": [tracker]}, stream_mode="updates"
    ):
        for node, changes in update.items():
            result.update(changes)
            detail = {
                key: value
                for key, value in changes.items()
                if key not in ("data", "charts", "sources", "table")
            }
            steps.append({"node": node, **detail})
            if on_step is not None:
                on_step(node)

    chart_files = result["charts"]
    if not inline and chart_files:
        folder = Path(tempfile.mkdtemp(prefix="analysis-"))
        chart_files = []
        for index, html in enumerate(result["charts"], 1):
            path = folder / f"chart{index}.html"
            path.write_text(html, encoding="utf-8")
            chart_files.append(str(path))

    return {
        "output": result.get("output", "No output generated."),
        "intermediate_steps": steps,
        "charts": chart_files,
        "table": result.get("table"),
        "sources": result.get("sources", []),
        "llm_name": llm_name,
        "token_stats": tracker.get_summary(),
        "compression": {
            "raw_context_tokens": raw_tokens,
            "compressed_context_tokens": comp_tokens,
            "tokens_saved": saved_tokens,
            "compression_pct": compression_pct,
        },
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python agent.py <csv_file>")
        sys.exit(1)

    from llm_config import get_llm

    csv_file = sys.argv[1]
    dataframe = pd.read_csv(csv_file)

    # default to groq for CLI usage
    api_key = os.environ.get("GROQ_API_KEY", "")
    llm, name = get_llm("Groq", api_key)
    result = run_agent(csv_file, dataframe, llm, name)

    print("\n" + "=" * 50)
    print("INSIGHT REPORT")
    print("=" * 50)
    print(result["output"])

    c = result["compression"]
    t = result["token_stats"]
    print("\n--- Token Usage ---")
    print(
        f"Prompt compression: {c['raw_context_tokens']} -> {c['compressed_context_tokens']} tokens ({c['compression_pct']}% saved)"
    )
    print(f"Total LLM tokens: {t['total_tokens']} ({t['num_llm_calls']} calls)")
    print(f"Estimated cost: ${t['estimated_cost_usd']:.4f}")
    print(f"Charts: {result['charts']}")
