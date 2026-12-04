"""TREC CT metrics and a paired randomisation test, computed per topic."""
from __future__ import annotations

import math

import numpy as np


def ndcg_at(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at(ranked, rels, k=10, level=2) -> float:
    return sum(rels.get(d, 0) >= level for d in ranked[:k]) / k


def rr(ranked, rels, level=2) -> float:
    for i, d in enumerate(ranked):
        if rels.get(d, 0) >= level:
            return 1.0 / (i + 1)
    return 0.0


def recall_at(ranked, rels, k=100, level=2) -> float:
    pos = {d for d, r in rels.items() if r >= level}
    return len(pos & set(ranked[:k])) / len(pos) if pos else float("nan")


def excluded_share(ranked, rels, k=10) -> float:
    top = [rels.get(d, 0) for d in ranked[:k]]
    hit = sum(r >= 1 for r in top)
    return sum(r == 1 for r in top) / hit if hit else float("nan")


METRICS = {
    "nDCG@10": ndcg_at, "P@10": precision_at, "MRR": rr, "R@100": recall_at,
    "ExclShare@10": excluded_share,
}


def evaluate(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """{metric: {topic: value}} over topics that have judgements."""
    return {m: {q: f(run.get(q, []), qrels[q]) for q in qrels} for m, f in METRICS.items()}


def mean(per_topic: dict[str, float]) -> float:
    v = [x for x in per_topic.values() if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def randomization_test(a: dict[str, float], b: dict[str, float], n: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired randomisation test on the mean difference over shared topics."""
    keys = [q for q in a if q in b and not (math.isnan(a[q]) or math.isnan(b[q]))]
    d = np.array([a[q] - b[q] for q in keys])
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum() + 1) / (n + 1))
