"""CLI runner.

Examples (from the repo root):
    python src/run_evals.py --mode mock            # offline, no key needed
    python src/run_evals.py --mode live            # Claude agent + LLM judge
    python src/run_evals.py --mode live --write-baseline
    python src/run_evals.py --mode mock --limit 5  # smoke run

Outputs land in results/ (results.json, summary.md,
pass_rate_by_category.svg). Exit code is non-zero if the regression
gate fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agent import ClaudeAgent, MockAgent          # noqa: E402
from evals import ClaudeJudge, deterministic_checks, heuristic_judge  # noqa: E402
from gate import check_gate, write_baseline        # noqa: E402
from report import summarise, write_report         # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent eval suite.")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--data", default=str(ROOT / "data" / "golden.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--judge", choices=["auto", "llm", "heuristic", "off"],
                        default="auto",
                        help="auto = heuristic in mock mode, LLM in live mode")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--write-baseline", action="store_true",
                        help="record this run's pass rate as the gate baseline")
    args = parser.parse_args(argv)

    cases = load_cases(Path(args.data))
    if args.limit:
        cases = cases[: args.limit]

    agent = MockAgent() if args.mode == "mock" else ClaudeAgent()
    judge_mode = args.judge
    if judge_mode == "auto":
        judge_mode = "heuristic" if args.mode == "mock" else "llm"
    judge = ClaudeJudge() if judge_mode == "llm" else None

    results = []
    for case in cases:
        start = time.perf_counter()
        try:
            output = agent.run(case["input"])
            error = None
        except Exception as exc:  # a crashed case is a failed case, not a crashed run
            output = {"intent": None, "tool_call": None, "tool_result": None,
                      "answer": "", "refused": False,
                      "usage": {"input_tokens": 0, "output_tokens": 0,
                                "estimated": args.mode == "mock"}}
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        checks = deterministic_checks(case, output)
        judge_scores = None
        if judge_mode == "heuristic":
            judge_scores = heuristic_judge(case, output)
        elif judge_mode == "llm" and error is None:
            judge_scores = judge.score(case, output)

        results.append({
            "id": case["id"],
            "category": case["category"],
            "input": case["input"],
            "expected_intent": case["expected_intent"],
            "expected_tool": case["expected_tool"],
            "output": output,
            "checks": checks,
            "passed": all(checks.values()) and error is None,
            "judge": judge_scores,
            "latency_ms": latency_ms,
            "usage": output["usage"],
            "error": error,
        })

    summary = summarise(results, mode=args.mode)
    out_dir = Path(args.out)
    write_report(results, summary, out_dir)
    print((out_dir / "summary.md").read_text())

    baseline_path = ROOT / "results" / "baseline.json"
    if args.write_baseline:
        write_baseline(summary, baseline_path)
        print(f"baseline written to {baseline_path}")
        return 0
    ok, message = check_gate(summary, baseline_path)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
