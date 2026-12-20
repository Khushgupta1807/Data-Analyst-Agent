"""Offline document retrieval and graph tests, including adversarial evidence gaps."""

import unittest
from unittest.mock import patch

import pandas as pd
import pymupdf
from langchain_core.language_models.fake import FakeListLLM

from agent import run_agent
from rag.documents import chunks, split_page
from rag.grounding import INSUFFICIENT, NO_MATCH
from rag.search import DocumentCache


def pdf_bytes(*pages):
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((50, 50), text)
        return pdf.tobytes()


def vectors(texts):
    return [[0, 1] if "dividend" in text else [1, 0] for text in texts]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.sales = ("sales.pdf", pdf_bytes("Sales grew.", "Orders doubled."))
        self.cost = ("cost.pdf", pdf_bytes("Freight increased."))

    def test_boundaries(self):
        text = "One complete sentence. Another complete sentence. " * 20
        parts = list(split_page(text, size=80, overlap=12))
        self.assertTrue(all(len(part) <= 80 and part.endswith(".") for part in parts))
        self.assertEqual([page for _, page, _ in chunks([self.sales])], [1, 2])
        with self.assertRaisesRegex(ValueError, "OCR"):
            chunks([("scan.pdf", pdf_bytes(""))])

    def test_cache_content_and_isolation(self):
        calls = []

        def embed(texts):
            calls.append(texts)
            return vectors(texts)

        cache = DocumentCache(capacity=2)
        docs = [self.sales, self.cost, self.sales]
        hits = cache.search(docs, "Sales", limit=2, embed=embed)
        self.assertEqual({hit[0] for hit in hits}, {"sales.pdf", "cost.pdf"})
        self.assertEqual(len(calls), 3)
        cache.search([self.cost], "Freight", embed=embed)
        self.assertEqual(len(calls), 4)
        updated = ("sales.pdf", pdf_bytes("Sales declined."))
        self.assertEqual(
            cache.search([updated], "Sales", embed=embed)[0][2], "Sales declined."
        )
        self.assertEqual(len(cache.indexes), 2)
        self.assertFalse(DocumentCache().indexes)

    def analyze(self, query, responses, data=None):
        with patch("rag.search.encoder") as model:
            model.return_value.embed = vectors
            return run_agent(
                "",
                data,
                FakeListLLM(responses=responses),
                "fixture",
                question=query,
                documents=[self.sales, self.cost],
                inline=True,
            )

    def test_no_match_skips_writer(self):
        result = self.analyze("dividend", [])
        self.assertEqual(result["output"], NO_MATCH)
        self.assertEqual(result["token_stats"]["num_llm_calls"], 0)

    def test_csv_survives_irrelevant_pdfs(self):
        result = self.analyze(
            "dividend",
            ['{"metrics":["Profit"]}', "Profit was 10."],
            pd.DataFrame({"Profit": [10]}),
        )
        self.assertIn(NO_MATCH, result["output"])
        self.assertEqual(result["table"].Profit.iloc[0], 10)

    def test_comparison_retries_missing_source(self):
        answer = "Sales grew [1]. Freight increased [2]."
        result = self.analyze(
            "Compare the two reports", ["Sales grew [1].", answer, "SUPPORTED"]
        )
        self.assertEqual(result["output"], answer)
        self.assertEqual(result["token_stats"]["num_llm_calls"], 3)

    def test_valid_id_unsupported_claim(self):
        result = self.analyze(
            "Sales",
            ["Sales fell [1]", "Wrong direction", "Sales fell [1]", "Wrong direction"],
        )
        self.assertEqual(result["output"], INSUFFICIENT)
