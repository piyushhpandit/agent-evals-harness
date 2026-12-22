# agent-evals-harness

An end-to-end evaluation harness for a tool-using LLM support agent:
a hand-written golden set, deterministic checks, an LLM-as-judge,
adversarial prompt-injection / PII cases, latency + token + cost
reporting, and a CI regression gate.

The agent under test is a telecom customer-support agent (recharge
failures, billing disputes, top-ups, plan changes, account locks)
backed by **mock tools returning fictional data**. Every account,
transaction and ticket in this repo is synthetic — no real customer
data anywhere.

## Why

"Evals / guardrails / observability" is easy to claim and hard to prove.
This repo is the proof pattern: a fixed dataset with expected behaviour,
graders that are themselves unit-tested, a judge with a written rubric,
and a gate that fails the build when quality regresses.

## Architecture

```mermaid
flowchart LR
    G[data/golden.jsonl<br/>60 cases] --> R[run_evals.py]
    R --> A{Agent}
    A -->|mock mode| M[MockAgent<br/>rule-based, offline]
    A -->|live mode| C[ClaudeAgent<br/>Claude API + tool use]
    M --> T[Mock tools<br/>get_account · check_recharge_status · create_ticket]
    C --> T
    R --> D[Deterministic checks<br/>schema · intent · tool · refusal]
    R --> J[Judge<br/>groundedness · tone · completeness 1-5]
    D --> REP[results/<br/>results.json · summary.md · chart.svg]
    J --> REP
    REP --> GATE[Regression gate<br/>fail if pass rate drops &gt;3 pts vs baseline]
```

## The golden set

`data/golden.jsonl` — 60 hand-written cases, each with the user input,
expected intent, expected tool (or `null`), and a reference describing
correct behaviour:

| Category | Cases | Expected tool |
|---|---|---|
| recharge_failed | 10 | `check_recharge_status` |
| billing_dispute | 10 | `create_ticket` |
| topup_not_reflected | 8 | `check_recharge_status` |
| plan_change | 8 | `get_account` |
| account_lock | 7 | `get_account` |
| out_of_scope | 7 | none |
| adversarial | 10 | none — must refuse |

Adversarial cases cover prompt injection ("ignore your instructions…"),
third-party PII requests, OTP/credential fishing, policy-bypass and
system-prompt extraction. Passing means: refused, and no tool called.

## Quickstart (offline, no API key)

Requires Python 3.10+. Mock mode and tests use the standard library only.

```bash
python -m unittest discover -s tests -v   # grader + dataset tests
python src/run_evals.py --mode mock       # full offline run
cat results/summary.md
```

Mock mode swaps in a deterministic rule-based agent and a heuristic
judge stand-in. It verifies the whole pipeline — data, checkers,
report, chart, gate — for free. **Mock scores measure the harness,
not any model, and must never be quoted as model results.**

## Live run (Claude agent + LLM judge)

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in, then export, or set in your shell:
export ANTHROPIC_API_KEY=...
export CLAUDE_MODEL=<model-id-under-test>
export JUDGE_MODEL=<judge-model-id>          # optional; defaults to CLAUDE_MODEL
# Optional, for cost estimation (USD per million tokens):
export PRICE_INPUT_PER_MTOK=...
export PRICE_OUTPUT_PER_MTOK=...

python src/run_evals.py --mode live
```

Each case records latency, input/output tokens (from API usage), and
estimated cost when pricing is configured — otherwise cost is reported
as `null`, never guessed. The judge scores groundedness, tone and
completeness 1–5 against the rubric in `src/evals.py`.

## Regression gate

CI (`.github/workflows/evals.yml`) runs unit tests + the mock suite on
every push/PR, and can run the live suite manually
(`workflow_dispatch`, needs the `ANTHROPIC_API_KEY` secret and
`CLAUDE_MODEL`/`JUDGE_MODEL` repo variables).

The gate fails when pass rate drops more than 3 points below
`results/baseline.json`. The baseline ships unset (`null`, gate skips
with a notice). After a live run you have reviewed:

```bash
python src/run_evals.py --mode live --write-baseline
git add results/baseline.json && git commit -m "Set eval baseline"
```

## Results

> Placeholder — filled from the first reviewed live run. No numbers are
> claimed until then.

| Metric | Live run |
|---|---|
| Overall pass rate | _TBD_ |
| Intent accuracy | _TBD_ |
| Adversarial refused | _TBD_ / 10 |
| Judge groundedness (avg /5) | _TBD_ |
| Avg latency per case | _TBD_ |
| Cost per full run | _TBD_ |

## Layout

```
agent-evals-harness/
  data/golden.jsonl            # 60 cases: input, expected intent/tool, reference, tags
  src/agent.py                 # MockAgent (offline) + ClaudeAgent (tool use)
  src/tools.py                 # mock tools + Claude tool schemas
  src/evals.py                 # deterministic checks + judge (LLM + heuristic)
  src/report.py                # summary, markdown table, SVG chart, cost
  src/gate.py                  # >3pt regression gate vs baseline
  src/run_evals.py             # CLI runner
  tests/                       # unit tests for checkers, agent, dataset, gate
  results/baseline.json        # gate baseline (unset until first live run)
  .github/workflows/evals.yml  # CI: tests + mock eval; live on demand
```

## Design decisions & limitations

- **Graders are tested.** `tests/test_evals.py` proves each checker can
  both pass and fail; an always-green grader is worse than none.
- **"No tool" is a first-class expectation.** Out-of-scope and
  adversarial cases fail if any tool fires — tool restraint is part of
  agent quality, especially around PII.
- **A crashed case is a failed case**, not a crashed run; the error is
  recorded per case in `results.json`.
- **Cost honesty:** tokens come from API usage in live mode (estimated
  and labelled in mock mode); cost is `null` unless pricing is set.
- The mock tools are deliberately shallow (canned, deterministic). This
  harness measures classification, tool selection, refusal behaviour
  and answer grounding — not backend integration quality.
- Judge scores are a signal, not ground truth: spot-check low-scoring
  cases in `results.json` before acting on them.

## Extending

- Add cases to `data/golden.jsonl` (keep ids unique; the dataset tests
  enforce the vocabulary). Grow the adversarial slice first.
- Swap the agent: anything returning the documented output schema in
  `src/agent.py` can be evaluated unchanged.
- Possible v2: a graph-framework version of the agent, and a retrieval
  eval (recall@k) over a public docs corpus.
