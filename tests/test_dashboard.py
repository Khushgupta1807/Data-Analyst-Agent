"""Exercise normal dashboard interactions without calling any provider."""

import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.language_models.fake import FakeListLLM
from streamlit.testing.v1 import AppTest

from token_tracker import TokenTracker


class DashboardTests(unittest.TestCase):
    def test_run_download_rerun_and_invalidate(self):
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py")
        ).run(timeout=15)
        upload = next(f for f in app.file_uploader if f.label == "Upload your CSV file")
        upload.upload(
            "orders.csv", b"Revenue,Region\n30,East\n20,West", "text/csv"
        ).run()
        for field in app.text_input:
            field.set_value("fixture")
        model = FakeListLLM(
            responses=['{"metrics":["Revenue"],"group":"Region"}', "East leads."]
        )
        with patch("llm_config.get_llm", return_value=(model, "fixture")) as factory:
            app.button[0].click().run(timeout=15)
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(app.session_state.analysis_result["output"], "East leads.")
            self.assertGreaterEqual(len(app.get("download_button")), 2)
            factory.assert_called_once()
            focus = next(f for f in app.text_input if "focus" in f.label)
            focus.set_value("Another question").run()
            self.assertNotIn("analysis_result", app.session_state)

    def test_rate_selection(self):
        tracker = TokenTracker("Groq", "openai/gpt-oss-20b")
        tracker.total_input = tracker.total_output = 1_000_000
        self.assertAlmostEqual(tracker.estimated_cost, 0.53)
