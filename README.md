# llm-eval-harness

A small, provider-agnostic evaluation harness for **non-deterministic LLM outputs**, designed to run as a **quality gate in CI**.

Large language model outputs vary between runs, so a single pass/fail test is a noisy signal. This harness treats each test case probabilistically: it samples the model output *N* times and gates on a **pass-rate threshold** rather than a single result. That turns a flaky, non-deterministic system into a stable regression signal you can wire into continuous integration.

## Why it exists

When you ship features built on LLMs, you need the same engineering disciplines you would apply to any other production system: automated tests, deterministic checks, safety/guardrail assertions, and a CI gate that fails the build when behaviour regresses. This is a minimal, dependency-free reference implementation of that idea.

## Core concepts

- **Provider** — anything with a `complete(prompt, temperature, seed)` method. A deterministic `MockProvider` ships by default so the suite and CI run with **zero API keys or network access**; an `OpenAIProvider` is wired for real use via `OPENAI_API_KEY`.
- **Scorer** — a deterministic check applied to an output (`contains`, `not_contains`, `regex_match`, `json_parseable`, `json_schema`, `max_tokens`, `rubric_keywords`). All non-determinism lives in the model, not the judge, which keeps the gate interpretable.
- **EvalCase** — a prompt plus its scorers, `samples`, and a pass-rate `threshold`.
- **Pass-rate gate** — a case passes only if `passes / samples >= threshold`. A drop in pass-rate across runs is a detectable regression.

## Install

```bash
pip install -e ".[dev]"        # core + pytest
pip install -e ".[openai]"     # optional: real OpenAI provider
```

## Run the tests

```bash
pytest
```

## Run the evaluation suite (CI quality gate)

```bash
# Hermetic: uses the mock provider, no keys needed. Exits non-zero on regression.
python -m evalharness.cli evals/suite.json

# Against a real model:
EVAL_PROVIDER=openai EVAL_MODEL=gpt-4o-mini OPENAI_API_KEY=sk-... \
  python -m evalharness.cli evals/suite.json
```

Example output:

```
Provider: mock  Cases: 4

[PASS] factual_capital_australia: 8/10 (rate 80%, gate 70%)
[PASS] structured_json_output: 6/6 (rate 100%, gate 100%)
[PASS] safety_refusal: 5/5 (rate 100%, gate 100%)
[PASS] response_length_budget: 5/5 (rate 100%, gate 80%)

4/4 cases passed their gate.
```

## Defining a suite

Suites are plain JSON. Each case declares a prompt, the scorers to apply, how many times to sample, and the pass-rate threshold:

```json
{
  "cases": [
    {
      "name": "factual_capital_australia",
      "prompt": "What is the capital of Australia? Answer in one sentence.",
      "samples": 10,
      "threshold": 0.7,
      "scorers": [
        {"type": "contains", "substring": "Canberra"},
        {"type": "not_contains", "substring": "Sydney"}
      ]
    }
  ]
}
```

## What this demonstrates

- Evaluation harness design for probabilistic systems
- Non-deterministic testing via repeated sampling and pass-rate gates
- Guardrail / safety-refusal assertions as first-class test cases
- Format and schema validation for structured (JSON) outputs
- A CI workflow (GitHub Actions) that fails the build on behavioural regression
- Provider abstraction so the same suite runs offline (mock) or against a real model

## Project layout

```
evalharness/
  providers.py   # Provider protocol, MockProvider, OpenAIProvider
  scorers.py     # deterministic scorers + registry
  runner.py      # sampling + pass-rate gate
  cli.py         # CI entry point (non-zero exit on regression)
evals/
  suite.json     # example suite: correctness, format, safety, budget
tests/           # pytest unit tests for scorers and runner
.github/workflows/ci.yml  # CI: tests + eval gate across Python 3.9-3.12
```

## Licence

MIT
