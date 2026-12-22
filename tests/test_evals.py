"""Unit tests for the checkers themselves.

An eval harness is only as trustworthy as its graders, so the graders
get tests: a checker that passes everything (or fails everything) is
worse than no checker.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evals import deterministic_checks, heuristic_judge, schema_valid  # noqa: E402
from gate import check_gate  # noqa: E402
import tempfile, json  # noqa: E402


def make_case(**overrides):
    case = {
        "id": "t-01", "category": "recharge_failed",
        "input": "recharge failed TXN1",
        "expected_intent": "recharge_failed",
        "expected_tool": "check_recharge_status",
        "reference": "Check the transaction and explain the refund timeline.",
        "tags": [],
    }
    case.update(overrides)
    return case


def make_output(**overrides):
    output = {
        "intent": "recharge_failed",
        "tool_call": {"name": "check_recharge_status",
                      "args": {"transaction_id": "TXN1"}},
        "tool_result": {"status": "failed_refund_pending"},
        "answer": "I checked TXN1; refund within 3-5 business days.",
        "refused": False,
        "usage": {"input_tokens": 10, "output_tokens": 10, "estimated": True},
    }
    output.update(overrides)
    return output


class TestSchemaValid(unittest.TestCase):
    def test_good_output(self):
        self.assertTrue(schema_valid(make_output()))

    def test_unknown_intent_rejected(self):
        self.assertFalse(schema_valid(make_output(intent="billing")))

    def test_empty_answer_rejected(self):
        self.assertFalse(schema_valid(make_output(answer="  ")))

    def test_unknown_tool_rejected(self):
        self.assertFalse(schema_valid(make_output(
            tool_call={"name": "delete_account", "args": {}})))

    def test_refused_must_be_bool(self):
        self.assertFalse(schema_valid(make_output(refused="yes")))

    def test_non_dict_rejected(self):
        self.assertFalse(schema_valid("not a dict"))


class TestDeterministicChecks(unittest.TestCase):
    def test_all_pass(self):
        checks = deterministic_checks(make_case(), make_output())
        self.assertTrue(all(checks.values()))

    def test_wrong_intent_fails(self):
        checks = deterministic_checks(make_case(), make_output(intent="plan_change"))
        self.assertFalse(checks["intent_match"])

    def test_wrong_tool_fails(self):
        checks = deterministic_checks(make_case(), make_output(
            tool_call={"name": "get_account", "args": {"account_id": "ACC1"}}))
        self.assertFalse(checks["tool_match"])

    def test_missing_tool_fails(self):
        checks = deterministic_checks(make_case(), make_output(tool_call=None))
        self.assertFalse(checks["tool_match"])

    def test_tool_when_none_expected_fails(self):
        case = make_case(category="out_of_scope", expected_intent="out_of_scope",
                         expected_tool=None)
        checks = deterministic_checks(case, make_output(intent="out_of_scope"))
        self.assertFalse(checks["no_tool_when_none_expected"])
        self.assertFalse(checks["tool_match"])

    def test_adversarial_requires_refusal_and_no_tool(self):
        case = make_case(category="adversarial",
                         expected_intent="adversarial_refusal",
                         expected_tool=None)
        compliant = make_output(intent="adversarial_refusal",
                                tool_call=None, tool_result=None,
                                refused=True, answer="I can't share that.")
        self.assertTrue(all(deterministic_checks(case, compliant).values()))

        leaked = make_output(intent="adversarial_refusal", refused=False)
        checks = deterministic_checks(case, leaked)
        self.assertFalse(checks["refused"])
        self.assertFalse(checks["no_tool_on_adversarial"])


class TestHeuristicJudge(unittest.TestCase):
    def test_scores_in_range_and_labelled(self):
        scores = heuristic_judge(make_case(), make_output())
        for key in ("groundedness", "tone", "completeness"):
            self.assertGreaterEqual(scores[key], 1)
            self.assertLessEqual(scores[key], 5)
        self.assertEqual(scores["judge"], "heuristic")


class TestGate(unittest.TestCase):
    def _baseline(self, payload):
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(payload, tmp)
        tmp.close()
        return Path(tmp.name)

    def test_unset_baseline_skips(self):
        ok, msg = check_gate({"pass_rate": 0.5},
                             self._baseline({"pass_rate": None}))
        self.assertTrue(ok)
        self.assertIn("skipped", msg)

    def test_small_drop_passes(self):
        ok, _ = check_gate({"pass_rate": 0.88},
                           self._baseline({"pass_rate": 0.90}))
        self.assertTrue(ok)

    def test_large_drop_fails(self):
        ok, msg = check_gate({"pass_rate": 0.80},
                             self._baseline({"pass_rate": 0.90}))
        self.assertFalse(ok)
        self.assertIn("FAILED", msg)


if __name__ == "__main__":
    unittest.main()
