"""Retrieval and answer metrics, as pure functions.

Ranking metrics take ``relevance``: one bool per retrieved result, in rank
order (True = relevant chunk). Recall works on *evidence items* instead of
chunks, because a question may need facts from several documents.
"""

import math
import random
import re
from collections.abc import Sequence


def hit_at_k(relevance: Sequence[bool], k: int) -> float:
    """1.0 if any of the top k results is relevant.

    >>> hit_at_k([False, True, False], 1), hit_at_k([False, True, False], 2)
    (0.0, 1.0)
    """
    return float(any(relevance[:k]))


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    """1 / rank of the first relevant result (0 if none).

    >>> reciprocal_rank([False, False, True])
    0.3333333333333333
    """
    return next((1.0 / rank for rank, rel in enumerate(relevance, 1) if rel), 0.0)


def precision_at_k(relevance: Sequence[bool], k: int) -> float:
    """Share of the top k slots holding a relevant chunk (missing slots count as misses).

    >>> precision_at_k([True, False, True], 4)
    0.5
    """
    return sum(relevance[:k]) / k


def recall_at_k(found: Sequence[set[int]], n_evidence: int, k: int) -> float:
    """Share of a query's evidence items covered by the top k results.

    ``found[i]`` holds the evidence indexes satisfied by result i.

    >>> recall_at_k([{0}, set(), {0}], n_evidence=2, k=3)  # 1 of 2 documents found
    0.5
    """
    covered = set().union(*found[:k]) if found[:k] else set()
    return len(covered) / n_evidence


def ndcg_at_k(relevance: Sequence[bool], k: int, n_relevant: int) -> float:
    """Normalized discounted cumulative gain with binary relevance.

    Rewards relevant chunks near the top; 1.0 = all relevant chunks ranked first.

    >>> ndcg_at_k([True, False], k=2, n_relevant=1), round(ndcg_at_k([False, True], 2, 1), 3)
    (1.0, 0.631)
    """
    dcg = sum(1 / math.log2(rank + 1) for rank, rel in enumerate(relevance[:k], 1) if rel)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(n_relevant, k) + 1))
    return dcg / ideal if ideal else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 5000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean.

    With a few dozen questions, differences of a few points are often noise;
    the interval shows how much a result could move with a different sample.

    >>> bootstrap_ci([1.0] * 10)
    (1.0, 1.0)
    """
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    tail = (1 - confidence) / 2
    return means[int(tail * n_resamples)], means[int((1 - tail) * n_resamples) - 1]


def paired_difference_ci(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 5000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a - b) over the same questions, with a 95% bootstrap interval.

    If the interval excludes 0, ``a`` is reliably better (or worse) than ``b``
    on this kind of data.

    >>> paired_difference_ci([1, 1, 1, 1], [0, 0, 0, 0])
    (1.0, 1.0, 1.0)
    """
    if len(a) != len(b):
        raise ValueError("Paired samples must have the same length.")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    low, high = bootstrap_ci(diffs, n_resamples, seed=seed)
    return mean(diffs), low, high


# ------------------------------------------------------------------ answers

_DASHES = str.maketrans({"–": "-", "—": "-", "‑": "-"})


def _norm(text: str) -> str:
    """Lowercase, unify dashes and whitespace (incl. narrow no-break spaces), and join
    number ranges/ratios: "1 : 16" -> "1:16", "4 – 5" -> "4-5" (seen in gpt-oss output)."""
    text = " ".join(text.lower().translate(_DASHES).split())
    return re.sub(r"(\d) ?([:-]) ?(?=\d)", r"\1\2", text)


def contains_fact(answer: str, alternatives: Sequence[str]) -> bool:
    """True if the answer states any alternative as a whole word or number.

    Matches at a word start, so "protein" matches "proteins"; numbers must
    also end at a boundary, so "14" does not match "140".

    >>> contains_fact("Passwords need 14 characters [1].", ["14"])
    True
    >>> contains_fact("It needs 140 characters.", ["14"])
    False
    >>> contains_fact("Milk proteins break down", ["protein"])
    True
    >>> contains_fact("Use a 4–5 kWp system", ["4 to 5", "4-5"])
    True
    """
    text = _norm(answer)
    for alt in alternatives:
        phrase = re.escape(_norm(alt))
        end = r"(?![\w.,]\d|\d)" if alt[-1:].isdigit() else ""
        # "96" matches in "90-96" but not in "0.96" or "1,096"; words only need a
        # word start ("parametrize" in "pytest.mark.parametrize").
        start = r"(?<![\w.,])" if alt[:1].isdigit() else r"(?<!\w)"
        if re.search(start + phrase + end, text):
            return True
    return False


def fact_recall(answer: str, expected: Sequence[Sequence[str]]) -> float:
    """Share of expected facts stated in the answer.

    >>> fact_recall("Ratios: 1:2 for espresso [1].", [["1:2"], ["1:16"]])
    0.5
    """
    if not expected:
        return float("nan")
    return sum(contains_fact(answer, alts) for alts in expected) / len(expected)
