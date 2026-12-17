"""Exact brute-force k-NN baseline.

This is the ground truth the approximate HNSW index is measured against:
every query is compared with every stored vector, so results are exact by
construction and query cost grows linearly with the number of vectors.
"""

from __future__ import annotations

from typing import Hashable, Iterable

from .distances import distance, prepare, validate_metric


class BruteForceIndex:
    """Exact nearest-neighbour search by linear scan."""

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        self.dim = dim
        self.metric = validate_metric(metric)
        self._vectors: dict[Hashable, tuple[float, ...]] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, item_id: Hashable) -> bool:
        return item_id in self._vectors

    @property
    def ids(self) -> list[Hashable]:
        return list(self._vectors)

    def insert(self, item_id: Hashable, vector: Iterable[float]) -> None:
        if item_id in self._vectors:
            raise ValueError(f"duplicate id: {item_id!r}")
        self._vectors[item_id] = prepare(vector, self.dim, self.metric)

    # Familiar alias.
    add = insert

    def search(self, query: Iterable[float], k: int = 10) -> list[tuple[Hashable, float]]:
        """Return up to ``k`` ``(id, distance)`` pairs, nearest first.

        If ``k`` exceeds the number of stored vectors, all of them are
        returned (still sorted). An empty index returns an empty list.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        prepared = prepare(query, self.dim, self.metric, name="query")
        scored = [
            (item_id, distance(prepared, vector, self.metric))
            for item_id, vector in self._vectors.items()
        ]
        scored.sort(key=lambda pair: pair[1])
        return scored[:k]
