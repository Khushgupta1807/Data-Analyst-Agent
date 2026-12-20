# Data Analyst Agent

Ask a question about a CSV, look up the explanation in a PDF, and check the numbers and source pages in the same Streamlit app.

> Which region made the most money? Show revenue, profit and profit margin by region.

![Regional totals from 40 sample orders. North leads revenue at 7,049.26. East leads profit at 1,820.66 and margin at 38.3%.](examples/regional-sales.png)

North led on revenue by **2,298.60**. East earned **11.40** more in profit thanks to its higher margin. You can reproduce the comparison with the [40 sample orders](examples/sample_business.csv). The chart sums all rows as recorded, including orders marked as returned.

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

For a document example, clear the CSV, upload [sales.pdf](examples/sales.pdf) and [cost.pdf](examples/cost.pdf), then ask *Why did revenue grow while profit fell?* Open the citations to see which report explains demand and which explains freight costs.

## What runs where

The model proposes a calculation. Python checks the column names and operations, then runs the plan with pandas. You can inspect the plan under **LangGraph workflow** and download the calculated table separately from the written answer.

PDF search runs locally using MiniLM, FAISS and BM25. The first search downloads the embedding model. The selected chat provider receives the question, CSV previews and statistics, calculated results, and relevant PDF excerpts when available. Scanned pages need OCR first.

[Follow a question through the code](docs/analysis.md) · [See the supported calculations](docs/analysis.md#analytical-questions)

## A failure worth checking

One model answered **45** when asked for the highest regional profit across two years. That was the largest single entry. The correct answer was **85**, the sum of West’s two years. A valid calculation can still answer the wrong question.

The [evaluation notes](evaluation/README.md) include that run, the test fixtures, and the scoring rules. Run the offline regression tests with `python -m unittest -v`.
