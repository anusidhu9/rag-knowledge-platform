import math

import pytest

from rag_platform.evaluation.metrics import (
    bootstrap_ci,
    contains_fact,
    fact_recall,
    hit_at_k,
    mean,
    ndcg_at_k,
    paired_difference_ci,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_ranking_metrics_on_empty_results():
    """A filtered retriever can return nothing; every metric must then be 0."""
    assert hit_at_k([], 5) == reciprocal_rank([]) == precision_at_k([], 5) == 0.0
    assert recall_at_k([], n_evidence=1, k=5) == 0.0
    assert ndcg_at_k([], 5, n_relevant=1) == 0.0


def test_metrics_ignore_results_beyond_k():
    relevance = [False, False, True]
    assert hit_at_k(relevance, 2) == 0.0
    assert recall_at_k([set(), set(), {0}], 1, k=2) == 0.0
    assert ndcg_at_k(relevance, 2, 1) == 0.0
    assert reciprocal_rank(relevance) == pytest.approx(1 / 3)  # MRR is not cut at k


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k([True, True, False], k=3, n_relevant=2) == pytest.approx(1.0)
    # one of two relevant chunks found at rank 1
    expected = 1.0 / (1.0 + 1 / math.log2(3))
    assert ndcg_at_k([True, False, False], k=3, n_relevant=2) == pytest.approx(expected)


def test_recall_counts_each_evidence_item_once():
    assert recall_at_k([{0}, {0}, {1}], n_evidence=2, k=3) == 1.0
    assert recall_at_k([{0}, {0}], n_evidence=2, k=2) == 0.5


def test_bootstrap_interval_contains_mean_and_is_reproducible():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    low, high = bootstrap_ci(values)
    assert low <= mean(values) <= high
    assert low < high
    assert bootstrap_ci(values) == (low, high)  # fixed seed


def test_paired_difference_detects_no_difference():
    diff, low, high = paired_difference_ci([1, 0, 1, 0], [1, 0, 1, 0])
    assert diff == low == high == 0.0
    with pytest.raises(ValueError):
        paired_difference_ci([1, 0], [1])


@pytest.mark.parametrize(
    ("answer", "alternatives", "found"),
    [
        ("Passwords need 14 characters [1].", ["14"], True),
        ("Passwords need 140 characters.", ["14"], False),
        ("Use version 14.5 of the tool.", ["14"], False),
        ("The ratio is 1:16 [1].", ["1:16"], True),
        ("The ratio is 1:2 [1].", ["1:16"], False),
        ("Up to three days per week", ["three", "3"], True),
        ("Run pytest -m 'not slow'", ["not slow"], True),
        ("Run pytest --cov=pkg", ["--cov"], True),
        ("Use pip install -e .", ["-e"], True),
        ("They will be re-embedded", ["-e"], False),
        ("A 4–5 kilowatt-peak system", ["4 to 5", "4-5"], True),
        ("Within 24 hours.", ["24"], True),
        # Regression: gpt-oss writes narrow no-break spaces (U+202F) around ratios/ranges.
        ("Pour-over: 1\u202f:\u202f16 [1].", ["1:16"], True),
        ("about 90\u202f-\u202f96 degrees", ["96"], True),  # end of a range
        ("an efficiency of 0.96", ["96"], False),
        ("costs 1,096 euros", ["96"], False),
        ("Use @pytest.mark.parametrize", ["parametrize"], True),
        ("roughly a 4\u202f–\u202f5\u202fkWp system", ["4 to 5", "4-5"], True),
    ],
)
def test_contains_fact(answer, alternatives, found):
    assert contains_fact(answer, alternatives) is found


def test_fact_recall():
    assert fact_recall("1:2 and 1:16", [["1:2"], ["1:16"]]) == 1.0
    assert math.isnan(fact_recall("anything", []))
