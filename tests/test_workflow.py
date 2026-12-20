import unittest

import pandas as pd
from langchain_core.language_models.fake import FakeListLLM

from agent import run_agent


class WorkflowTests(unittest.TestCase):
    def analyze(self, data, responses):
        model = FakeListLLM(responses=responses)
        return run_agent("fixture.csv", data, model, "fixture", inline=True)

    def test_retry_and_clean(self):
        data = pd.DataFrame(
            {"sales": [4, None, 7], "region": ["A", None, "B"], "cost": [1, None, 3]}
        )
        result = self.analyze(
            data,
            [
                "invalid",
                '{"metric":"sales","group":"region","operation":"sum"}',
                "",
                "Sales total 11",
            ],
        )
        steps = result["intermediate_steps"]
        self.assertEqual(
            [step["node"] for step in steps],
            [
                "supervisor",
                "clean",
                "planner",
                "validate",
                "planner",
                "validate",
                "analysis",
                "reporter",
                "reporter",
            ],
        )
        self.assertIn("sum(sales) = 11", steps[6]["evidence"])
        self.assertEqual(len(result["charts"]), 7)
        self.assertEqual(result["token_stats"]["num_llm_calls"], 4)

    def test_text_only(self):
        result = self.analyze(
            pd.DataFrame({"name": ["A", "B"]}),
            ['{"metric":null,"group":null,"operation":"count"}', "Two entries"],
        )
        self.assertEqual(len(result["charts"]), 1)
        self.assertNotIn(
            "clean", [step["node"] for step in result["intermediate_steps"]]
        )

    def test_limit(self):
        with self.assertRaisesRegex(ValueError, "three times"):
            self.analyze(pd.DataFrame({"sales": [1]}), ["{}"])

    def test_pdf_citation_retry(self):
        from unittest.mock import patch

        import pymupdf

        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Rent increased")
            pdf.new_page().insert_text((50, 50), "Revenue doubled")
            docs = [("results.pdf", pdf.tobytes())]

        def embed(texts):
            return [[1, 0] if "Revenue" in text else [0, 1] for text in texts]

        with patch("rag.search.encoder") as encoder:
            encoder.return_value.embed = embed
            model = FakeListLLM(
                responses=[
                    "Revenue doubled 【3】",
                    "Revenue doubled 【1】",
                    "SUPPORTED",
                ]
            )
            result = run_agent(
                "",
                None,
                model,
                "fixture",
                question="Revenue",
                documents=docs,
                inline=True,
            )
        self.assertEqual(result["sources"][0][1], 2)
        self.assertEqual(result["output"], "Revenue doubled [1]")
        self.assertFalse(result["charts"])
