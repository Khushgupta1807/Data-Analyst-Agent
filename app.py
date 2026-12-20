"""Streamlit entry point for CSV and PDF analysis."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import run_agent
from llm_config import PROVIDERS, get_llm
from rag.search import DocumentCache
from ui.dashboard import evaluation, preview, results

st.set_page_config(page_title="Data Analyst Agent", page_icon="📊", layout="wide")
css = Path(__file__).with_name("ui").joinpath("styles.css").read_text()
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# header
st.markdown(
    """
<div class="main-header">
    <div>
        <h1>Data Analyst Agent</h1>
        <p>Explore a dataset, compare reports, or combine both in one analysis.</p>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# sidebar


with st.sidebar:
    st.markdown("### LLM Provider")

    provider = st.selectbox(
        "Choose provider",
        list(PROVIDERS.keys()),
        index=0,
    )
    provider_config = PROVIDERS[provider]

    api_key = st.text_input(
        f"{provider} API Key",
        type="password",
        key=f"key_{provider}",
        placeholder=f"{provider_config['key_prefix']}...",
    )

    model = st.selectbox("Model", provider_config["models"], index=0)

    if api_key:
        st.markdown(
            f'<div class="llm-badge">{provider} ({model})</div>', unsafe_allow_html=True
        )

    else:
        st.markdown(
            '<div class="llm-badge-inactive">No API Key</div>', unsafe_allow_html=True
        )
        st.info("Enter your API key above.")

    st.markdown("---")
    st.markdown("### How to use")
    st.markdown("""
    1. Pick a provider & paste key
    2. Upload a CSV or PDF
    3. Click **Analyse**
    """)
    st.markdown("---")
    st.markdown("### Provider consoles")
    st.markdown("""
    - [Groq](https://console.groq.com)
    - [Gemini](https://aistudio.google.com)
    - [OpenAI](https://platform.openai.com)
    - [Anthropic](https://console.anthropic.com)
    """)

analysis_tab, benchmark_tab = st.tabs(["Analysis", "Model evaluation"])
with benchmark_tab:
    evaluation()

with analysis_tab:
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    pdfs = st.file_uploader("Supporting PDFs", type=["pdf"], accept_multiple_files=True)
    if pdfs:
        st.caption(
            "Embeddings stay in this session. Retrieved passages go to your selected provider for answering and review."
        )
        if "pdf_cache" not in st.session_state:
            st.session_state.pdf_cache = DocumentCache()
    else:
        st.session_state.pop("pdf_cache", None)


def analyze():
    question = st.text_input(
        "Analysis focus (optional)",
        placeholder="Compare the reports and cite the evidence"
        if pdfs
        else "Compare annual revenue growth and profit margin by region",
    )
    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if df.empty:
            st.warning("The CSV has no data rows.")
            return
        preview(df)
    inputs = [uploaded_file] if uploaded_file is not None else []
    inputs.extend(pdfs)
    identity = (
        provider,
        model,
        question,
        tuple((file.name, sha256(file.getbuffer()).digest()) for file in inputs),
    )
    if st.session_state.get("analysis_id") != identity:
        st.session_state.pop("analysis_result", None)
    if st.button("Analyse My Data", width="stretch", type="primary"):
        if not api_key:
            st.warning("Enter your provider key in the sidebar.")
            return
        with st.status("Running analysis", expanded=True) as status:
            llm, name = get_llm(provider, api_key, model)
            result = run_agent(
                uploaded_file.name if uploaded_file else None,
                df,
                llm,
                name,
                provider=provider,
                question=question,
                inline=True,
                documents=[(pdf.name, pdf.getvalue()) for pdf in pdfs],
                cache=st.session_state.get("pdf_cache"),
                on_step=lambda node: status.write(f"✓ {node.title()}"),
            )
            st.session_state.analysis_result = result
            st.session_state.analysis_id = identity
            status.update(label="Analysis complete", state="complete", expanded=False)
    if "analysis_result" in st.session_state:
        results(st.session_state.analysis_result, df, provider)


with analysis_tab:
    if uploaded_file is None and not pdfs:
        st.session_state.pop("analysis_result", None)
        st.caption(
            "Try the sample dataset with the question “Compare total revenue, profit and profit margin by region.”"
        )
        st.download_button(
            "Download sample CSV",
            (Path(__file__).parent / "examples" / "sample_business.csv").read_bytes(),
            "sample_business.csv",
            "text/csv",
        )
        st.caption(
            "For a separate PDF demo, upload both briefs and ask “Why did revenue grow while profit fell?”"
        )
        for column, name in zip(st.columns(2), ["sales", "cost"]):
            path = Path(__file__).parent / "examples" / f"{name}.pdf"
            column.download_button(
                f"Download {name} brief",
                path.read_bytes(),
                path.name,
                "application/pdf",
            )
    else:
        try:
            analyze()
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001 - provider errors can contain sensitive request details
            message = {
                401: "Check the API key for your selected provider.",
                429: "Provider rate limit reached. Wait before retrying.",
                403: "The selected model is unavailable for this account.",
            }
            st.error(
                message.get(
                    getattr(exc, "status_code", None),
                    f"Analysis failed ({type(exc).__name__}). Check the model and uploaded files.",
                )
            )
