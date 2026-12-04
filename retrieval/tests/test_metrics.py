import math

from trialmatch.metrics import evaluate, excluded_share, ndcg_at, precision_at, randomization_test, recall_at, rr


def test_ndcg_perfect_and_reversed():
    rels = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at(["a", "b", "c"], rels) == 1.0
    worse = ndcg_at(["c", "b", "a"], rels)
    # DCG = 0 + 1/log2(3) + 3/log2(4); IDCG = 3 + 1/log2(3)
    assert math.isclose(worse, (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3)))


def test_eligible_only_metrics():
    rels = {"a": 1, "b": 2, "c": 0, "d": 2}
    ranked = ["a", "c", "b", "x"]
    assert rr(ranked, rels) == 1 / 3  # excluded "a" does not count
    assert precision_at(ranked, rels, k=10) == 0.1
    assert recall_at(ranked, rels, k=3) == 0.5
    assert excluded_share(ranked, rels, k=3) == 0.5


def test_unjudged_counts_as_not_relevant():
    out = evaluate({"1": ["zzz", "a"]}, {"1": {"a": 2}})
    assert out["MRR"]["1"] == 0.5


def test_randomization_identical_runs():
    a = {str(i): i / 10 for i in range(10)}
    assert randomization_test(a, a) == 1.0
    b = {k: v + 0.5 for k, v in a.items()}
    assert randomization_test(b, a) < 0.01
