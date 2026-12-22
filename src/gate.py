"""Regression gate: fail if pass rate drops >3 points vs baseline.

The baseline is committed only after a real (live) run the owner has
reviewed: ``python src/run_evals.py --mode live --write-baseline``.
Until then baseline.json holds ``pass_rate: null`` and the gate skips
with a notice instead of inventing a bar to clear.
"""
from __future__ import annotations

import json
from pathlib import Path

MAX_DROP = 0.03  # 3 percentage points


def check_gate(summary: dict, baseline_path: Path) -> tuple[bool, str]:
    if not baseline_path.exists():
        return True, "gate skipped: no baseline file yet"
    baseline = json.loads(baseline_path.read_text())
    base_rate = baseline.get("pass_rate")
    if base_rate is None:
        return True, (
            "gate skipped: baseline not set yet "
            "(run live evals, review, then --write-baseline)"
        )
    current = summary.get("pass_rate")
    if current is None:
        return False, "gate failed: run produced no pass rate"
    drop = base_rate - current
    if drop > MAX_DROP:
        return False, (
            f"gate FAILED: pass rate {current:.1%} is {drop:.1%} below "
            f"baseline {base_rate:.1%} (allowed drop {MAX_DROP:.0%})"
        )
    return True, (
        f"gate passed: pass rate {current:.1%} vs baseline {base_rate:.1%}"
    )


def write_baseline(summary: dict, baseline_path: Path) -> None:
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps({
        "pass_rate": summary["pass_rate"],
        "mode": summary["mode"],
        "total_cases": summary["total_cases"],
        "note": "Set from a reviewed run. Re-run with --write-baseline to update.",
    }, indent=2) + "\n")
