"""Split work items into shards of roughly equal total cost."""

from __future__ import annotations

import heapq
from typing import Dict, List, Mapping


def balanced_shards(costs: Mapping[str, float], num_shards: int) -> List[List[str]]:
    """Greedy longest-processing-time assignment.

    Items are taken from most to least expensive (ties broken by name) and
    each goes to the shard with the smallest current total. Deterministic for
    the same input. Every shard's items are returned sorted by name.
    """
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    heap = [(0.0, k) for k in range(num_shards)]
    shards: Dict[int, List[str]] = {k: [] for k in range(num_shards)}
    for name in sorted(costs, key=lambda n: (-float(costs[n]), n)):
        total, k = heapq.heappop(heap)
        shards[k].append(name)
        heapq.heappush(heap, (total + float(costs[name]), k))
    return [sorted(shards[k]) for k in range(num_shards)]
