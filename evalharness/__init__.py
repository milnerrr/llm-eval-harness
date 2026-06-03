"""llm-eval-harness: a small, provider-agnostic evaluation harness for LLM outputs.

Designed around the reality that LLM outputs are non-deterministic: every test
case is sampled N times and judged against scorers, then gated on a pass-rate
threshold rather than a single pass/fail. This makes regression detection in CI
meaningful for probabilistic systems.
"""

from .providers import Provider, MockProvider, OpenAIProvider, get_provider
from .scorers import (
    Scorer,
    contains,
    not_contains,
    regex_match,
    json_parseable,
    json_schema,
    max_tokens,
    rubric_keywords,
)
from .runner import EvalCase, EvalResult, run_case, run_suite, load_suite

__all__ = [
    "Provider",
    "MockProvider",
    "OpenAIProvider",
    "get_provider",
    "Scorer",
    "contains",
    "not_contains",
    "regex_match",
    "json_parseable",
    "json_schema",
    "max_tokens",
    "rubric_keywords",
    "EvalCase",
    "EvalResult",
    "run_case",
    "run_suite",
    "load_suite",
]

__version__ = "0.1.0"
