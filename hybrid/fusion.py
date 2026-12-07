"""Reciprocal rank fusion.

RRF only looks at ranks, so the two retrievers don't need comparable
scores (ts_rank and cosine distance are on completely different scales).
"""
from collections import defaultdict


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[tuple[str, float]]:
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
