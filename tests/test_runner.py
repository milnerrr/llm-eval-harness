from evalharness.providers import MockProvider
from evalharness.runner import EvalCase, run_case, run_suite, load_suite
from evalharness.scorers import contains, not_contains, json_schema


def test_pass_rate_gate_passes_when_above_threshold():
    case = EvalCase(
        name="capital",
        prompt="What is the capital of Australia?",
        scorers=[contains("Canberra")],
        samples=10,
        threshold=0.7,
    )
    result = run_case(case, MockProvider())
    # Mock returns "Sydney" only on seed % 5 == 0 (2 of 10), so ~80% pass.
    assert result.pass_rate >= 0.7
    assert result.passed


def test_pass_rate_gate_fails_when_below_threshold():
    case = EvalCase(
        name="impossible",
        prompt="What is the capital of Australia?",
        scorers=[not_contains("Canberra")],  # mock almost always says Canberra
        samples=10,
        threshold=0.9,
    )
    result = run_case(case, MockProvider())
    assert not result.passed
    assert result.failures  # failures are captured for debugging


def test_non_determinism_is_sampled():
    """Different seeds must be able to produce different outputs."""
    provider = MockProvider()
    outputs = {provider.complete("What is the capital of Australia?", seed=i)
               for i in range(1, 11)}
    assert len(outputs) > 1


def test_json_case_strict_gate():
    case = EvalCase(
        name="json",
        prompt="Return JSON with the country and capital of Australia.",
        scorers=[json_schema(["country", "capital"])],
        samples=6,
        threshold=1.0,
    )
    result = run_case(case, MockProvider())
    assert result.passed


def test_run_suite_returns_one_result_per_case():
    cases = [
        EvalCase("a", "What is the capital of Australia?", [contains("Canberra")],
                 samples=3, threshold=0.6),
        EvalCase("b", "Return JSON country capital", [json_schema(["country"])],
                 samples=3, threshold=1.0),
    ]
    results = run_suite(cases, MockProvider())
    assert len(results) == 2
    assert {r.name for r in results} == {"a", "b"}


def test_load_suite_from_file(tmp_path):
    import json
    spec = {
        "cases": [
            {
                "name": "c",
                "prompt": "What is the capital of Australia?",
                "samples": 4,
                "threshold": 0.5,
                "scorers": [{"type": "contains", "substring": "Canberra"}],
            }
        ]
    }
    p = tmp_path / "suite.json"
    p.write_text(json.dumps(spec))
    cases = load_suite(p)
    assert len(cases) == 1
    assert cases[0].name == "c"
    result = run_case(cases[0], MockProvider())
    assert result.passed
