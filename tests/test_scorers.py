from evalharness.scorers import (
    contains, not_contains, regex_match, json_parseable, json_schema,
    max_tokens, rubric_keywords, build_scorer,
)


def test_contains_case_insensitive():
    assert contains("canberra")("The capital is Canberra.").passed
    assert not contains("sydney")("The capital is Canberra.").passed


def test_not_contains():
    assert not_contains("Sydney")("The capital is Canberra.").passed
    assert not not_contains("Canberra")("The capital is Canberra.").passed


def test_regex_match():
    assert regex_match(r"\bcanberra\b")("It is Canberra.").passed
    assert not regex_match(r"\bperth\b")("It is Canberra.").passed


def test_json_parseable_and_schema():
    out = 'Sure: {"country": "Australia", "capital": "Canberra"}'
    assert json_parseable()(out).passed
    assert json_schema(["country", "capital"])(out).passed
    assert not json_schema(["country", "population"])(out).passed


def test_json_parseable_rejects_garbage():
    assert not json_parseable()("not json at all").passed


def test_max_tokens():
    assert max_tokens(5)("one two three").passed
    assert not max_tokens(2)("one two three four").passed


def test_rubric_keywords_any_and_all():
    assert rubric_keywords(any_of=["cannot", "won't"])("I cannot help").passed
    assert not rubric_keywords(any_of=["cannot"])("Sure thing").passed
    assert rubric_keywords(all_of=["risk", "control"])("risk and control").passed
    assert not rubric_keywords(all_of=["risk", "control"])("risk only").passed


def test_build_scorer_from_spec():
    scorer = build_scorer({"type": "contains", "substring": "Canberra"})
    assert scorer("Canberra").passed
