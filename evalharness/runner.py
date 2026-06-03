"""Runner: samples each case N times and gates on a pass-rate threshold.

This is the core idea of the harness. Because LLM outputs are non-deterministic,
a single sample is a noisy signal. Each case declares:
  - samples: how many times to draw the output
  - threshold: the minimum fraction of samples that must pass all scorers

A case "passes" only if pass_rate >= threshold. This turns a flaky probabilistic
system into a stable CI signal and makes regressions (a drop in pass-rate)
detectable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .providers import Provider, get_provider
from .scorers import Scorer, build_scorer


@dataclass
class EvalCase:
    name: str
    prompt: str
    scorers: List[Scorer]
    samples: int = 5
    threshold: float = 0.8
    temperature: float = 0.7
    tags: List[str] = field(default_factory=list)


@dataclass
class EvalResult:
    name: str
    samples: int
    passes: int
    threshold: float
    failures: List[str] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.samples if self.samples else 0.0

    @property
    def passed(self) -> bool:
        return self.pass_rate >= self.threshold

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (f"[{status}] {self.name}: {self.passes}/{self.samples} "
                f"(rate {self.pass_rate:.0%}, gate {self.threshold:.0%})")


def run_case(case: EvalCase, provider: Optional[Provider] = None) -> EvalResult:
    provider = provider or get_provider()
    passes = 0
    failures: List[str] = []
    for i in range(case.samples):
        output = provider.complete(case.prompt, temperature=case.temperature,
                                   seed=i + 1)
        ok = True
        for scorer in case.scorers:
            res = scorer(output)
            if not res.passed:
                ok = False
                failures.append(f"sample {i + 1}: {res.detail} :: {output[:80]!r}")
                break
        if ok:
            passes += 1
    return EvalResult(name=case.name, samples=case.samples, passes=passes,
                      threshold=case.threshold, failures=failures)


def run_suite(cases: List[EvalCase],
              provider: Optional[Provider] = None) -> List[EvalResult]:
    provider = provider or get_provider()
    return [run_case(c, provider) for c in cases]


def load_suite(path: str | Path) -> List[EvalCase]:
    """Load a suite from a JSON file of case specs."""
    data = json.loads(Path(path).read_text())
    cases: List[EvalCase] = []
    for spec in data["cases"]:
        scorers = [build_scorer(s) for s in spec["scorers"]]
        cases.append(EvalCase(
            name=spec["name"],
            prompt=spec["prompt"],
            scorers=scorers,
            samples=spec.get("samples", 5),
            threshold=spec.get("threshold", 0.8),
            temperature=spec.get("temperature", 0.7),
            tags=spec.get("tags", []),
        ))
    return cases
