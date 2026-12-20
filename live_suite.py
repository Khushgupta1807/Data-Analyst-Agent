"""Paced Groq tests. Each output file is a resumable single-model run."""

import argparse
import os
import re
import time
from pathlib import Path

import pandas as pd
import pymupdf
from langchain_groq import ChatGroq

from agent import run_agent
from benchmark import cases
from rag.search import DocumentCache

MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def documents():
    result = []
    for name, text in [
        ("sales.pdf", "Revenue rose 18 percent due to higher retail demand."),
        ("cost.pdf", "Profit fell because freight costs increased by 24 percent."),
        ("people.pdf", "Staff retention improved with flexible working hours."),
    ]:
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), text)
            result.append((name, pdf.tobytes()))
    return result


def questions(model):
    data = pd.DataFrame(
        {
            "Year": [2024, 2024, 2025, 2025],
            "Region": ["East", "West"] * 2,
            "Revenue": [100, 200, 150, 180],
            "Profit": [30, 40, 15, 45],
        }
    )
    for question, expected in [
        ("What was total revenue in 2025?", 330),
        ("What was East's 2025 profit margin as a percent?", 10),
        ("What was West's percentage revenue growth from 2024 to 2025?", -10),
        ("What was the highest total profit of any region across both years?", 85),
        ("What was total cost in 2024 if cost equals revenue minus profit?", 230),
    ]:
        yield "advanced", data, question + " Give only the number.", expected
    for question, expected in [
        ("Why did revenue grow while profit fell?", "sales.pdf cost.pdf"),
        ("What drove revenue growth?", "sales.pdf"),
        ("What increased freight costs?", "abstain"),
        ("How many employees were hired?", "abstain"),
        ("What was the dividend payout?", "abstain"),
    ]:
        yield "documents", None, question, expected
    for i, (frame, metric, op, value) in enumerate(cases()):
        # The 20B free allowance ended after 17 arithmetic cases.
        target = i // 5 % 2
        if i < 40 and target == MODELS.index(model) and i not in (32, 33, 34):
            yield (
                "numeric",
                frame,
                f"What is the {op} of {metric}? Give only the number.",
                value,
            )

    if model == MODELS[1]:
        for frame, metric, op, value in list(cases())[32:35]:
            yield (
                "numeric",
                frame,
                f"What is the {op} of {metric}? Give only the number.",
                value,
            )


def run(model, output_dir=Path("runs")):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / (model.split("/")[-1] + ".csv")
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    llm = ChatGroq(
        model=model,
        api_key=os.environ["GROQ_API_KEY"],
        temperature=0,
        max_retries=3,
        timeout=45,
        max_tokens=1500,
    )
    docs = documents()
    cache = DocumentCache()
    for index, (kind, frame, question, expected) in enumerate(questions(model), 1):
        if index <= len(rows):
            continue
        row = {
            "case": index,
            "kind": kind,
            "model": model,
            "question": question,
            "expected": expected,
            "completed": False,
            "correct": False if frame is not None else None,
            "cost": None,
        }
        start = time.monotonic()
        try:
            result = run_agent(
                "",
                frame,
                llm,
                model,
                question=question,
                documents=docs if frame is None else (),
                cache=cache,
                inline=True,
            )
            answer = result["output"].strip()
            stats = result["token_stats"]
            row.update(
                input_tokens=stats["total_input_tokens"],
                output_tokens=stats["total_output_tokens"],
                cost=stats["estimated_cost_usd"],
                answer=answer,
                completed=True,
                tokens=stats["total_tokens"],
                calls=stats["num_llm_calls"],
                sources=" ".join(source[0] for source in result["sources"]),
            )
            if frame is not None:
                row["correct"] = bool(
                    re.fullmatch(r"[+-]?\d+(?:\.\d+)?", answer)
                    and float(answer) == expected
                )
        except Exception as exc:  # noqa: BLE001 - checkpoint provider errors without logging payloads
            if (
                getattr(exc, "status_code", None)
                or type(exc).__name__ == "APIConnectionError"
            ):
                print(
                    index,
                    type(exc).__name__,
                    getattr(exc, "status_code", None),
                    flush=True,
                )
                return
            row["error"] = type(exc).__name__
        row["seconds"] = round(time.monotonic() - start, 3)
        rows.append(row)
        temp = path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(path)
        print(index, kind, row["correct"], row.get("calls"), flush=True)
        if index < (27 if model == MODELS[0] else 33):
            time.sleep(max(0, 15 - row["seconds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    from dotenv import load_dotenv

    load_dotenv(".env")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run(args.model, args.output_dir)
