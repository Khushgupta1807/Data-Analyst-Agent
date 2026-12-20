"""Reproducible, synthetic numerical benchmark. Defaults to an offline fixture."""

import argparse
import os
import re
from time import perf_counter

import pandas as pd
from langchain_core.language_models.fake import FakeListLLM

from agent import run_agent
from llm_config import PROVIDERS, get_llm


def cases():
    for scale in range(1, 11):
        data = pd.DataFrame(
            {
                "Revenue": [3 * scale, 7 * scale, 20 * scale],
                "Cost": [scale, 2 * scale, 6 * scale],
            }
        )
        for metric, operation, expected in [
            ("Revenue", "sum", 30),
            ("Cost", "mean", 3),
            ("Revenue", "median", 7),
            ("Cost", "min", 1),
            ("Revenue", "max", 20),
        ]:
            yield data, metric, operation, expected * scale


def evaluate(model=None, name="Offline fixture", provider="Groq"):
    rows = []
    for index, (data, metric, operation, expected) in enumerate(cases(), 1):
        question = f"What is the {operation} of {metric}? Give only the number."
        if model is None:
            plan = f'{{"metric":"{metric}","group":null,"operation":"{operation}"}}'
            fixture = FakeListLLM(responses=[plan, str(expected)])
        row = {
            "model": name,
            "case": index,
            "question": question,
            "expected": expected,
            "completed": False,
            "correct": False,
            "tokens": None,
            "cost": None,
        }
        start = perf_counter()
        try:
            result = run_agent(
                "", data, model or fixture, name, provider, question, inline=True
            )
            stats = result["token_stats"]
            answer = result["output"].strip()
            match = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", answer)
            row.update(
                completed=True,
                answer=answer,
                correct=bool(match and float(answer) == expected),
            )
            if stats["total_tokens"]:
                row.update(
                    tokens=stats["total_tokens"], cost=stats["estimated_cost_usd"]
                )
        except Exception as exc:  # noqa: BLE001 - record individual failures and continue
            row["error"] = type(exc).__name__
        row["seconds"] = perf_counter() - start
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=PROVIDERS)
    parser.add_argument("--model")
    parser.add_argument("--output", default="benchmark-results.csv")
    args = parser.parse_args()
    if args.provider:
        key = os.environ[PROVIDERS[args.provider]["env_var"]]
        model, name = get_llm(args.provider, key, args.model)
        results = evaluate(model, name, args.provider)
    else:
        results = evaluate()
    results.to_csv(args.output, index=False)
    print(results[["completed", "correct", "seconds"]].mean())
