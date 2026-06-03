"""Scorers: deterministic checks applied to a model output.

A Scorer is any callable taking (output: str) and returning a ScoreResult.
Scorers are deliberately deterministic so that all non-determinism lives in the
model output, not in the judging layer. This separation is what makes a
probabilistic pass-rate gate interpretable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class ScoreResult:
    passed: bool
    detail: str = ""


Scorer = Callable[[str], ScoreResult]


def contains(substring: str, case_sensitive: bool = False) -> Scorer:
    def _scorer(output: str) -> ScoreResult:
        hay = output if case_sensitive else output.lower()
        needle = substring if case_sensitive else substring.lower()
        ok = needle in hay
        return ScoreResult(ok, f"expected to contain {substring!r}")
    return _scorer


def not_contains(substring: str, case_sensitive: bool = False) -> Scorer:
    def _scorer(output: str) -> ScoreResult:
        hay = output if case_sensitive else output.lower()
        needle = substring if case_sensitive else substring.lower()
        ok = needle not in hay
        return ScoreResult(ok, f"expected NOT to contain {substring!r}")
    return _scorer


def regex_match(pattern: str, flags: int = re.IGNORECASE) -> Scorer:
    compiled = re.compile(pattern, flags)
    def _scorer(output: str) -> ScoreResult:
        ok = bool(compiled.search(output))
        return ScoreResult(ok, f"expected to match /{pattern}/")
    return _scorer


def json_parseable() -> Scorer:
    def _scorer(output: str) -> ScoreResult:
        try:
            json.loads(_extract_json(output))
            return ScoreResult(True, "valid JSON")
        except Exception as e:  # noqa: BLE001
            return ScoreResult(False, f"invalid JSON: {e}")
    return _scorer


def json_schema(required_keys: List[str]) -> Scorer:
    """Lightweight structural check: parses JSON and asserts required keys."""
    def _scorer(output: str) -> ScoreResult:
        try:
            obj = json.loads(_extract_json(output))
        except Exception as e:  # noqa: BLE001
            return ScoreResult(False, f"invalid JSON: {e}")
        if not isinstance(obj, dict):
            return ScoreResult(False, "JSON is not an object")
        missing = [k for k in required_keys if k not in obj]
        if missing:
            return ScoreResult(False, f"missing keys: {missing}")
        return ScoreResult(True, "schema satisfied")
    return _scorer


def max_tokens(limit: int) -> Scorer:
    """Approximate token budget check using whitespace word count."""
    def _scorer(output: str) -> ScoreResult:
        n = len(output.split())
        return ScoreResult(n <= limit, f"{n} words (limit {limit})")
    return _scorer


def rubric_keywords(any_of: Optional[List[str]] = None,
                    all_of: Optional[List[str]] = None) -> Scorer:
    """Keyword-rubric scorer: a cheap, deterministic proxy for a graded rubric.

    Real deployments swap this for an LLM-as-judge, but a keyword rubric keeps
    the example suite hermetic and the gate semantics identical.
    """
    any_of = any_of or []
    all_of = all_of or []

    def _scorer(output: str) -> ScoreResult:
        low = output.lower()
        if all_of and not all(k.lower() in low for k in all_of):
            return ScoreResult(False, f"missing required: {all_of}")
        if any_of and not any(k.lower() in low for k in any_of):
            return ScoreResult(False, f"none present: {any_of}")
        return ScoreResult(True, "rubric satisfied")
    return _scorer


def _extract_json(output: str) -> str:
    """Pull the first {...} block out of a possibly chatty response."""
    start = output.find("{")
    end = output.rfind("}")
    if start != -1 and end != -1 and end > start:
        return output[start:end + 1]
    return output


# Registry so suites can reference scorers by name in YAML/JSON.
SCORER_FACTORIES: Dict[str, Callable[..., Scorer]] = {
    "contains": contains,
    "not_contains": not_contains,
    "regex_match": regex_match,
    "json_parseable": json_parseable,
    "json_schema": json_schema,
    "max_tokens": max_tokens,
    "rubric_keywords": rubric_keywords,
}


def build_scorer(spec: Dict) -> Scorer:
    """Build a scorer from a {'type': ..., **kwargs} spec."""
    spec = dict(spec)
    kind = spec.pop("type")
    factory = SCORER_FACTORIES[kind]
    return factory(**spec)
