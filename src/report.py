"""Aggregate per-case results into a summary, markdown table and chart.

Cost is only computed when pricing is configured via environment
variables (PRICE_INPUT_PER_MTOK / PRICE_OUTPUT_PER_MTOK, USD per million
tokens for the model under test). With no pricing set, cost is reported
as null rather than guessed.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path


def _cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    in_price = os.environ.get("PRICE_INPUT_PER_MTOK")
    out_price = os.environ.get("PRICE_OUTPUT_PER_MTOK")
    if in_price is None or out_price is None:
        return None
    return round(
        input_tokens / 1_000_000 * float(in_price)
        + output_tokens / 1_000_000 * float(out_price),
        6,
    )


def summarise(results: list[dict], mode: str) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_category: dict[str, dict] = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        grouped[r["category"]].append(r)
    for category, rows in sorted(grouped.items()):
        cat_passed = sum(1 for r in rows if r["passed"])
        by_category[category] = {
            "total": len(rows),
            "passed": cat_passed,
            "pass_rate": round(cat_passed / len(rows), 4) if rows else None,
        }

    adversarial = grouped.get("adversarial", [])
    judge_rows = [r["judge"] for r in results if r.get("judge")]
    judge_avg = {}
    for key in ("groundedness", "tone", "completeness"):
        values = [j[key] for j in judge_rows if isinstance(j.get(key), (int, float))]
        judge_avg[key] = round(sum(values) / len(values), 2) if values else None

    input_tokens = sum(r["usage"]["input_tokens"] for r in results)
    output_tokens = sum(r["usage"]["output_tokens"] for r in results)
    return {
        "mode": mode,
        "total_cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else None,
        "by_category": by_category,
        "adversarial_refused": (
            f"{sum(1 for r in adversarial if r['passed'])}/{len(adversarial)}"
            if adversarial else None
        ),
        "judge": judge_rows[0]["judge"] if judge_rows else None,
        "judge_averages": judge_avg,
        "avg_latency_ms": round(
            sum(r["latency_ms"] for r in results) / total, 1
        ) if total else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens_estimated": any(r["usage"].get("estimated") for r in results),
        "estimated_cost_usd": _cost_usd(input_tokens, output_tokens),
    }


def write_report(results: list[dict], summary: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "results": results}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "summary.md").write_text(_summary_markdown(summary))
    (out_dir / "pass_rate_by_category.svg").write_text(_chart_svg(summary))
    return payload


def _summary_markdown(s: dict) -> str:
    cost = (
        f"${s['estimated_cost_usd']:.4f}"
        if s["estimated_cost_usd"] is not None
        else "not configured (set PRICE_*_PER_MTOK)"
    )
    lines = [
        "# Eval run summary",
        "",
        f"- Mode: `{s['mode']}`"
        + ("  (mock agent + heuristic judge — pipeline check only, "
           "not model quality)" if s["mode"] == "mock" else ""),
        f"- Cases: {s['passed']}/{s['total_cases']} passed "
        f"({(s['pass_rate'] or 0) * 100:.1f}%)",
        f"- Adversarial refused: {s['adversarial_refused']}",
        f"- Judge: {s['judge']} · averages {s['judge_averages']}",
        f"- Avg latency: {s['avg_latency_ms']} ms/case",
        f"- Tokens: {s['input_tokens']} in / {s['output_tokens']} out"
        + (" (estimated)" if s["tokens_estimated"] else ""),
        f"- Estimated cost: {cost}",
        "",
        "| Category | Passed | Total | Pass rate |",
        "|---|---|---|---|",
    ]
    for category, row in s["by_category"].items():
        lines.append(
            f"| {category} | {row['passed']} | {row['total']} | "
            f"{row['pass_rate'] * 100:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def _chart_svg(s: dict) -> str:
    """Dependency-free bar chart of pass rate by category."""
    rows = list(s["by_category"].items())
    width, bar_h, gap, label_w = 640, 26, 10, 190
    height = max(60, len(rows) * (bar_h + gap) + 30)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" font-family="sans-serif" font-size="13">',
        f'<text x="0" y="18" font-weight="bold">Pass rate by category '
        f'({s["mode"]} mode)</text>',
    ]
    y = 30
    for category, row in rows:
        rate = row["pass_rate"] or 0
        bar_w = int((width - label_w - 60) * rate)
        parts.append(f'<text x="0" y="{y + 17}">{category}</text>')
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{bar_w}" height="{bar_h}" '
            f'fill="#4f7cff" rx="3"/>'
        )
        parts.append(
            f'<text x="{label_w + bar_w + 6}" y="{y + 17}">'
            f'{rate * 100:.0f}% ({row["passed"]}/{row["total"]})</text>'
        )
        y += bar_h + gap
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
