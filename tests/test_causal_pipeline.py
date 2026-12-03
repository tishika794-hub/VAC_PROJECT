from __future__ import annotations

import asyncio
from pathlib import Path

import unittest

from backend.agent import run_investigation
from backend.copilot import run_copilot
from backend.database import get_subject, list_entries
from backend.ml_engine import simulate_counterfactual
from backend.nlp_extractor import parse_daily_note
from backend.seed_data import seed_if_empty


class TestCausalFieldbook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_db = Path(__file__).resolve().parent / "test_fieldbook.db"
        if cls.test_db.exists():
            cls.test_db.unlink()
        seed_if_empty(cls.test_db)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.test_db.exists():
            cls.test_db.unlink()

    def test_maya_confounder_and_collinearity(self) -> None:
        subj = get_subject("maya_sleep", self.test_db)
        assert subj is not None
        entries = list_entries("maya_sleep", self.test_db)
        report = asyncio.run(run_investigation(subj, entries))

        self.assertEqual(report.power_status, "adequate")
        by_key = {(f.feature, f.lag): f for f in report.findings}
        self.assertEqual(by_key[("stress_level", 0)].status, "confirmed")
        self.assertIn(by_key[("late_caffeine", 0)].status, ("confounded", "rejected_noise"))
        self.assertTrue(len(report.collinear_pairs) >= 1)
        self.assertIsNotNone(report.proposed_experiment)

    def test_arjun_lag1_sleep_driver(self) -> None:
        subj = get_subject("arjun_migraine", self.test_db)
        assert subj is not None
        entries = list_entries("arjun_migraine", self.test_db)
        report = asyncio.run(run_investigation(subj, entries))

        by_key = {(f.feature, f.lag): f for f in report.findings}
        self.assertEqual(by_key[("sleep_hours", 1)].status, "confirmed")
        self.assertEqual(by_key[("water_liters", 0)].status, "confirmed")

    def test_elena_changepoint_detected(self) -> None:
        subj = get_subject("elena_focus", self.test_db)
        assert subj is not None
        entries = list_entries("elena_focus", self.test_db)
        report = asyncio.run(run_investigation(subj, entries))

        self.assertGreaterEqual(len(report.changepoints), 1)
        self.assertGreater(report.changepoints[0].delta, 1.0)

    def test_deterministic_nlp_extractor(self) -> None:
        res = asyncio.run(
            parse_daily_note(
                "Sleep quality 6.5/10, espresso at 4pm, high stress deadline, scrolled phone 75 mins.",
                {
                    "stress_level": "Stress",
                    "late_caffeine": "Late Caffeine",
                    "screen_mins_night": "Screen Time",
                },
                "Sleep Quality",
            )
        )
        self.assertEqual(res.target_value, 6.5)
        self.assertEqual(res.features["late_caffeine"], 1.0)
        self.assertEqual(res.features["screen_mins_night"], 75.0)
        self.assertGreaterEqual(res.features["stress_level"], 4.0)

    def test_counterfactual_simulator_and_react_copilot(self) -> None:
        subj = get_subject("maya_sleep", self.test_db)
        assert subj is not None
        entries = list_entries("maya_sleep", self.test_db)

        sim = simulate_counterfactual(
            entries,
            list(subj.feature_labels.keys()),
            subj.feature_labels,
            {"stress_level": 1.5, "screen_mins_night": 15.0},
        )
        self.assertTrue(sim["ok"])
        self.assertGreater(sim["counterfactual_predicted"], sim["baseline_predicted"])

        resp = asyncio.run(
            run_copilot(
                subj,
                entries,
                "Is coffee really hurting my sleep, or is it stress?",
                db_path=self.test_db,
            )
        )
        tools_used = [s.tool_name for s in resp.steps if s.kind == "tool_call"]
        self.assertIn("query_causal_findings", tools_used)
        self.assertIn("simulate_what_if", tools_used)
        self.assertIn("false alarm", resp.final_answer.lower())

        log_resp = asyncio.run(
            run_copilot(
                subj,
                entries,
                "Log today: slept 7.5h, workout 40 mins, sleep quality 8.5/10",
                db_path=self.test_db,
            )
        )
        self.assertTrue(log_resp.refresh_ui)
        self.assertIn("8.5", log_resp.final_answer)


if __name__ == "__main__":
    unittest.main()
