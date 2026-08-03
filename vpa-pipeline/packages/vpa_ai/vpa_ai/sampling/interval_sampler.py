"""Evenly sample confident matched pairs along the walk for site-wide VQA."""

from __future__ import annotations

from vpa_ai.models.matched_pair import MatchedPairWithTrajectory


def sample_pairs_evenly(
    pairs: list[MatchedPairWithTrajectory],
    target_n: int,
) -> list[MatchedPairWithTrajectory]:
    """Pick ~target_n pairs spread along walk order (includes start and end when possible)."""
    if not pairs:
        return []
    if target_n <= 0:
        return []
    sorted_pairs = sorted(pairs, key=lambda p: p.run1_index)
    n = len(sorted_pairs)
    if n <= target_n:
        return list(sorted_pairs)
    if target_n == 1:
        return [sorted_pairs[n // 2]]
    indices = [round(i * (n - 1) / (target_n - 1)) for i in range(target_n)]
    seen: set[int] = set()
    out: list[MatchedPairWithTrajectory] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            out.append(sorted_pairs[idx])
    return out
