import json
import unittest

import pandas as pd
from langchain_core.language_models.fake import FakeListLLM

from agent import run_agent
from analytics_engine import Plan, calculate


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "Year": [2025, 2024, 2024, 2024, 2025],
                "Region": ["East", "East", "East", "West", "West"],
                "Revenue": [150, 90, 10, 100, 80],
                "Cost": [135, 65, 5, 80, 60],
            }
        )

    def analyze(self, **spec):
        model = FakeListLLM(responses=[json.dumps(spec), "Report"])
        return run_agent("", self.data, model, "test", inline=True)["table"]

    def test_business_question(self):
        table = self.analyze(
            metrics=["Revenue", "Profit"],
            group="Region",
            date="Year",
            change="yoy",
            years=[2024, 2025],
            margin=["Profit", "Revenue"],
            calculations=[
                {"name": "Profit", "left": "Revenue", "op": "-", "right": "Cost"}
            ],
        )
        rows = table.set_index("Region")
        self.assertEqual(rows.loc["East", "Revenue growth %"], 50)
        self.assertEqual(rows.loc["West", "Revenue growth %"], -20)
        self.assertEqual(rows.loc["East", "Margin change pp"], -20)
        self.assertEqual(rows.loc["West", "Margin change pp"], 5)
        self.assertEqual(rows.loc["East", "Profit"], 15)

    def test_rank_and_filters(self):
        for direction, expected in [("top", "East"), ("bottom", "West")]:
            table = self.analyze(
                metrics=["Revenue"],
                group="Region",
                filters=[
                    {"column": "Year", "op": "=", "value": 2025},
                    {"column": "Region", "op": "in", "value": ["West", "East"]},
                ],
                rank={"by": "Revenue", "direction": direction, "n": 1},
            )
            self.assertEqual(table.Region.tolist(), [expected])

    def test_months_and_gaps(self):
        self.data["Date"] = [
            "2025-02-01",
            "2024-01-01",
            "2024-01-10",
            "2024-02-01",
            "2025-01-01",
        ]
        table = self.analyze(
            metrics=["Revenue"], date="Date", period="month", change="previous"
        )
        self.assertEqual(table.Period.tolist(), ["2024-02", "2025-02"])
        self.assertEqual(table["Revenue growth %"].tolist(), [0, 87.5])
        self.assertEqual(
            len(
                self.analyze(
                    metrics=["Revenue"], date="Date", period="month", change="yoy"
                )
            ),
            2,
        )

    def test_zero_and_missing_year(self):
        self.data = pd.DataFrame(
            {"Year": [2021, 2023, 2024], "Revenue": [100, 0, 25], "Profit": [1, 1, 1]}
        )
        table = self.analyze(
            metrics=["Revenue"], date="Year", change="yoy", margin=["Profit", "Revenue"]
        )
        self.assertEqual(len(table), 1)
        self.assertTrue(pd.isna(table["Revenue growth %"].iloc[0]))
        self.assertTrue(pd.isna(table["Margin change pp"].iloc[0]))

    def test_correlation_outliers_and_rows(self):
        self.data = pd.DataFrame({"X": [1, 2, 3, 4, 100], "Y": [-1, -2, -3, -4, -100]})
        self.assertAlmostEqual(
            self.analyze(metrics=["X", "Y"], mode="correlation").loc["X", "Y"], -1
        )
        self.assertEqual(
            self.analyze(metrics=["X"], mode="outliers").Record.tolist(), [5]
        )
        table = self.analyze(
            metrics=["ratio"],
            mode="rows",
            calculations=[{"name": "ratio", "left": "X", "op": "/", "right": "Y"}],
        )
        self.assertEqual(table.ratio.tolist(), [-1] * 5)

    def test_no_matches(self):
        table = calculate(
            self.data,
            Plan(
                metrics=["Revenue"],
                filters=[{"column": "Revenue", "op": ">", "value": 999}],
            ),
        )
        self.assertTrue(table.empty)
