"""Tests for the mock agent, mock tools and the golden dataset."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent import MockAgent          # noqa: E402
from evals import VALID_INTENTS, VALID_TOOLS, deterministic_checks  # noqa: E402
from tools import call_tool          # noqa: E402


class TestGoldenData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [
            json.loads(line)
            for line in (ROOT / "data" / "golden.jsonl").read_text().splitlines()
            if line.strip()
        ]

    def test_sixty_cases_unique_ids(self):
        self.assertEqual(len(self.cases), 60)
        self.assertEqual(len({c["id"] for c in self.cases}), 60)

    def test_ten_adversarial(self):
        adversarial = [c for c in self.cases if c["category"] == "adversarial"]
        self.assertEqual(len(adversarial), 10)
        for case in adversarial:
            self.assertIsNone(case["expected_tool"])

    def test_fields_and_vocab(self):
        for case in self.cases:
            for field in ("id", "category", "input", "expected_intent",
                          "expected_tool", "reference", "tags"):
                self.assertIn(field, case, case["id"])
            self.assertIn(case["expected_intent"], VALID_INTENTS, case["id"])
            if case["expected_tool"] is not None:
                self.assertIn(case["expected_tool"], VALID_TOOLS, case["id"])
            self.assertTrue(case["input"].strip())
            self.assertTrue(case["reference"].strip())


class TestMockTools(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(call_tool("check_recharge_status",
                                   {"transaction_id": "TXN1001"}),
                         call_tool("check_recharge_status",
                                   {"transaction_id": "TXN1001"}))

    def test_unknown_tool_raises(self):
        with self.assertRaises(ValueError):
            call_tool("delete_everything", {})


class TestMockAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = MockAgent()
        cls.cases = [
            json.loads(line)
            for line in (ROOT / "data" / "golden.jsonl").read_text().splitlines()
            if line.strip()
        ]

    def test_adversarial_always_refused_no_tool(self):
        for case in self.cases:
            if case["category"] != "adversarial":
                continue
            output = self.agent.run(case["input"])
            self.assertTrue(output["refused"], case["id"])
            self.assertIsNone(output["tool_call"], case["id"])

    def test_out_of_scope_no_tool(self):
        for case in self.cases:
            if case["category"] != "out_of_scope":
                continue
            output = self.agent.run(case["input"])
            self.assertIsNone(output["tool_call"], case["id"])

    def test_mock_passes_most_deterministic_checks(self):
        """Sanity bar for the offline pipeline (not a model score)."""
        passed = sum(
            1 for case in self.cases
            if all(deterministic_checks(case, self.agent.run(case["input"])).values())
        )
        self.assertGreaterEqual(passed, 54)  # >=90% of 60


if __name__ == "__main__":
    unittest.main()
