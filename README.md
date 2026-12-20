# Data Analyst Agent

I built this app for business questions that take two kinds of work. A sales spreadsheet can tell you how much profit changed. To understand why, you may also need to read the quarterly report.

Upload a CSV, one or more PDFs, or both. Ask a question in plain English and the app returns a written answer with the calculations, interactive charts and source pages you can use to check it.

## Which region performed best?

I used [40 sample orders](examples/sample_business.csv) to compare revenue, profit and profit margin across four regions.

![Regional totals from 40 sample orders. North leads revenue at 7,049.26. East leads profit at 1,820.66 and margin at 38.3%.](examples/regional-sales.png)

**North had the most revenue. East made the most profit.** East earned 11.40 more profit on 2,298.60 less revenue. East kept 38.3% of revenue as profit, compared with North’s 25.7%.

For this comparison, I divided each region’s total profit by its total revenue. Averaging individual order margins would give a small order the same weight as a large one. The example includes every row as recorded, including returns.

## How a question moves through the app

Take a second example, *“Why did revenue grow while profit fell?”* The [sales brief](examples/sales.pdf) attributes an 18% revenue increase to retail demand. The [cost brief](examples/cost.pdf) says freight costs rose 24% and reduced profit. Each citation opens the relevant page excerpt.

```mermaid
flowchart TD
    Q[Question and uploaded files] --> R{LangGraph routing}
    R -->|CSV or both| P[Plan and validate calculations]
    P --> C[Compute results and charts]
    C -->|CSV only| W[Write the answer]
    C -->|With PDFs| S[Find relevant passages]
    R -->|PDFs only| S
    S --> W
    W -->|Document claims| V[Check claims against cited pages]
    W -->|CSV only| A[Show results in Streamlit]
    V --> A
```

| Part | What I used it for |
| --- | --- |
| **Python, LangGraph and LangChain** | Route each request, pass results between steps and retry invalid plans. The planner, writer and reviewer use separate prompts on the selected model. |
| **Pydantic and pandas** | Validate the model’s proposed operations and run the calculations, including year-over-year growth, rankings, correlations and outlier detection. |
| **PyMuPDF, MiniLM, FAISS and BM25** | Extract text by page and combine semantic search with keyword matches. Cache the index so follow-up questions can reuse it. |
| **Streamlit and Plotly** | Display the workflow, calculated tables, interactive charts and cited excerpts. Users can download the report and results. |

[Trace the workflow in the code](workflow.py) · [Calculation and retrieval details](docs/analysis.md)

## What changed during development

The first version let a model write Python and save charts to shared files. During testing, a run that generated zero charts displayed seven from an earlier dataset.

I moved chart generation into the current run and gave the model a narrower job. It now proposes a structured plan that specifies columns, filters and operations. Python validates and executes that plan. You can inspect it beside the results to see how the app interpreted your question.

## How I tested it

I ran **60 synthetic trials** on GPT-OSS 20B and 120B through Groq. The models returned **49 of 50 exact numerical answers**. The other ten trials tested document questions, including cases where the requested information was missing.

The one numerical miss explains why the app exposes its plan. Asked for the highest regional profit across two years, the 120B model returned **45**. That happens to be both the largest single entry and East’s two-year total. Grouping by region first shows that West earned **40 + 45 = 85**.

The document review also caught an unsupported pricing explanation despite correct citations. The [evaluation notes and raw answers](evaluation/README.md) show how I scored both kinds of errors and which questions the models had in common.

## Run it locally

```sh
git clone https://github.com/Khushgupta1807/Data-Analyst-Agent.git
cd Data-Analyst-Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

Open [localhost:8501](http://localhost:8501). To run a question, pick a model and enter its API key in the sidebar. To explore past runs without a key, open **Model evaluation**.

PDF search runs locally using MiniLM, FAISS and BM25. The first search downloads the embedding model. The selected chat provider receives the question, CSV previews and statistics, calculated results, and relevant PDF excerpts when available. Scanned pages need OCR first.

Run the offline tests with `python -m unittest -v`.
