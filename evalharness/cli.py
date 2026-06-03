"""Command-line entry point: run a suite and exit non-zero on regression.

Usage:
    python -m evalharness.cli evals/suite.json
    EVAL_PROVIDER=openai EVAL_MODEL=gpt-4o-mini python -m evalharness.cli evals/suite.json

Exit code is non-zero if any case falls below its pass-rate gate, so this drops
straight into a CI pipeline as a quality gate.
"""

from __future__ import annotations

import sys

from .providers import get_provider
from .runner import load_suite, run_suite


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: python -m evalharness.cli <suite.json>")
        return 2

    suite_path = argv[0]
    provider = get_provider()
    cases = load_suite(suite_path)
    results = run_suite(cases, provider)

    failed = 0
    print(f"Provider: {provider.name}  Cases: {len(cases)}\n")
    for r in results:
        print(r.summary())
        if not r.passed:
            failed += 1
            for f in r.failures[:3]:
                print(f"    - {f}")

    print(f"\n{len(results) - failed}/{len(results)} cases passed their gate.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
