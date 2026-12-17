"""HNSW (Hierarchical Navigable Small World) approximate k-NN index.

Implemented from scratch following the algorithm described by Malkov &
Yashunin, "Efficient and robust approximate nearest neighbor search using
Hierarchical Navigable Small World graphs" (2018):

* Every inserted vector is assigned a random maximum layer, drawn from an
  exponentially decaying distribution, so upper layers are sparse "express
  lanes" and layer 0 contains every node.
* Within each layer, nodes are linked to their ``M`` nearest neighbours
  found during insertion (``2 * M`` links are allowed on layer 0), forming
  a proximity graph.
* A query greedily descends from the entry point through the upper layers,
  then runs a best-first beam search of width ``ef_search`` on layer 0.
* Insertion uses the same descent, with a wider beam (``ef_construction``)
  to choose good links at each layer the new node joins.

Neighbour selection uses the paper's heuristic: a candidate is linked only
if it is closer to the node than to any already-selected neighbour, which
keeps links pointing in diverse directions instead of clustering. Leftover
slots are filled with the nearest remaining candidates.

Only the Python standard library is used.
"""

from __future__ import annotations

import heapq
import math
import random
from operator import mul
from typing import Hashable, Iterable, Optional

from .distances import prepare, validate_metric


class HNSWIndex:
    """Approximate nearest-neighbour index over fixed-dimension vectors.

    Parameters
    ----------
    dim:
        Dimension of every vector inserted or queried.
    M:
        Maximum number of neighbours linked per node per layer (``2 * M``
        on layer 0). Larger ``M`` usually improves recall at the cost of
        memory and insertion time.
    ef_construction:
        Beam width used while inserting. Larger values build a better
        graph more slowly.
    ef_search:
        Default beam width used while querying. Larger values usually
        improve recall and slow queries down. Can be overridden per query.
    metric:
        ``"cosine"`` (distance ``1 - cosine similarity``) or ``"euclidean"``.
    seed:
        Seed for the random layer assignment, making index construction
        reproducible for a given insertion order.
    """

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        metric: str = "cosine",
        seed: Optional[int] = 42,
    ) -> None:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not isinstance(M, int) or isinstance(M, bool) or M < 2:
            raise ValueError("M must be an integer >= 2")
        for name, value in (
            ("ef_construction", ef_construction),
            ("ef_search", ef_search),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.dim = dim
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.metric = validate_metric(metric)
        # Bound once: the search/insert hot loops call this constantly.
        # Cosine vectors are stored normalised, so distance is 1 - dot.
        if self.metric == "cosine":
            self._dist = lambda a, b: 1.0 - sum(map(mul, a, b))
        else:
            self._dist = math.dist
        # Level multiplier from the paper: mL = 1 / ln(M).
        self._ml = 1.0 / math.log(M)
        self._rng = random.Random(seed)
        self._vectors: dict[Hashable, tuple[float, ...]] = {}
        # _neighbours[id][layer] -> list of neighbour ids on that layer.
        self._neighbours: dict[Hashable, list[list[Hashable]]] = {}
        self._entry_point: Optional[Hashable] = None
        self._max_level = -1

    # -- introspection ----------------------------------------------------

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, item_id: Hashable) -> bool:
        return item_id in self._vectors

    @property
    def ids(self) -> list[Hashable]:
        return list(self._vectors)

    @property
    def entry_point(self) -> Optional[Hashable]:
        return self._entry_point

    @property
    def max_level(self) -> int:
        """Highest layer present, or -1 for an empty index."""
        return self._max_level

    def level_of(self, item_id: Hashable) -> int:
        """Highest layer the given node participates in."""
        if item_id not in self._neighbours:
            raise KeyError(item_id)
        return len(self._neighbours[item_id]) - 1

    def neighbours(self, item_id: Hashable, layer: int) -> list[Hashable]:
        """Copy of a node's neighbour ids on ``layer`` (empty above its level)."""
        if item_id not in self._neighbours:
            raise KeyError(item_id)
        if layer < 0:
            raise ValueError("layer must be >= 0")
        layers = self._neighbours[item_id]
        if layer >= len(layers):
            return []
        return list(layers[layer])

    def stats(self) -> dict:
        """Structural summary: size, layers, and per-layer node/link counts."""
        layer_nodes: dict[int, int] = {}
        layer_links: dict[int, int] = {}
        for layers in self._neighbours.values():
            for layer, links in enumerate(layers):
                layer_nodes[layer] = layer_nodes.get(layer, 0) + 1
                layer_links[layer] = layer_links.get(layer, 0) + len(links)
        return {
            "size": len(self),
            "dim": self.dim,
            "metric": self.metric,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "max_level": self._max_level,
            "entry_point": self._entry_point,
            "nodes_per_layer": dict(sorted(layer_nodes.items())),
            "links_per_layer": dict(sorted(layer_links.items())),
        }

    # -- construction -----------------------------------------------------

    def _random_level(self) -> int:
        # P(level >= l) decays geometrically; guard against random() == 0.
        return int(-math.log(max(self._rng.random(), 1e-12)) * self._ml)

    def _max_links(self, layer: int) -> int:
        return 2 * self.M if layer == 0 else self.M

    def insert(self, item_id: Hashable, vector: Iterable[float]) -> None:
        """Insert ``vector`` under ``item_id``. Duplicate ids are rejected."""
        if item_id in self._vectors:
            raise ValueError(f"duplicate id: {item_id!r}")
        prepared = prepare(vector, self.dim, self.metric)
        level = self._random_level()
        self._vectors[item_id] = prepared
        self._neighbours[item_id] = [[] for _ in range(level + 1)]

        if self._entry_point is None:
            self._entry_point = item_id
            self._max_level = level
            return

        # Phase 1: greedy descent through layers above the new node's level.
        entry = self._entry_point
        for layer in range(self._max_level, level, -1):
            entry = self._search_layer(prepared, [entry], ef=1, layer=layer)[0][0]

        # Phase 2: beam search + linking on each layer the node joins.
        entries = [entry]
        for layer in range(min(level, self._max_level), -1, -1):
            candidates = self._search_layer(
                prepared, entries, ef=self.ef_construction, layer=layer
            )
            # The new node links to M heuristically selected candidates;
            # reverse links may accumulate up to Mmax (2M on layer 0).
            chosen = self._select_neighbours(prepared, candidates, self.M)
            self._neighbours[item_id][layer] = list(chosen)
            for neighbour_id in chosen:
                links = self._neighbours[neighbour_id][layer]
                if item_id not in links:
                    links.append(item_id)
                if len(links) > self._max_links(layer):
                    self._prune(neighbour_id, layer)
            entries = [cid for cid, _ in candidates]

        if level > self._max_level:
            self._entry_point = item_id
            self._max_level = level

    # Familiar alias.
    add = insert

    def _select_neighbours(
        self,
        origin: tuple[float, ...],
        candidates: list[tuple[Hashable, float]],
        limit: int,
    ) -> list[Hashable]:
        """Heuristic neighbour selection (paper's Algorithm 4).

        ``candidates`` are ``(id, distance-to-origin)`` pairs sorted
        nearest-first. A candidate is selected only if it is closer to the
        origin than to every already-selected neighbour, favouring links in
        diverse directions. If fewer than ``limit`` pass, the nearest
        remaining candidates fill the leftover slots.
        """
        selected: list[Hashable] = []
        discarded: list[Hashable] = []
        for candidate_id, dist_to_origin in candidates:
            if len(selected) >= limit:
                break
            candidate_vec = self._vectors[candidate_id]
            if all(
                dist_to_origin
                < self._dist(candidate_vec, self._vectors[chosen_id])
                for chosen_id in selected
            ):
                selected.append(candidate_id)
            else:
                discarded.append(candidate_id)
        for candidate_id in discarded:
            if len(selected) >= limit:
                break
            selected.append(candidate_id)
        return selected

    def _prune(self, item_id: Hashable, layer: int) -> None:
        """Trim a node's links on ``layer`` to ``M`` (``2M`` at layer 0)."""
        origin = self._vectors[item_id]
        links = self._neighbours[item_id][layer]
        candidates = sorted(
            (
                (other, self._dist(origin, self._vectors[other]))
                for other in links
            ),
            key=lambda pair: pair[1],
        )
        self._neighbours[item_id][layer] = self._select_neighbours(
            origin, candidates, self._max_links(layer)
        )

    # -- search -----------------------------------------------------------

    def _search_layer(
        self,
        query: tuple[float, ...],
        entry_ids: list[Hashable],
        ef: int,
        layer: int,
    ) -> list[tuple[Hashable, float]]:
        """Best-first beam search on one layer.

        Returns up to ``ef`` ``(id, distance)`` pairs sorted nearest-first.
        A monotonically increasing counter breaks distance ties in the heaps
        so ids of any hashable type can be used without being compared.
        """
        tie = 0
        dist = self._dist
        vectors = self._vectors
        neighbours = self._neighbours
        visited: set[Hashable] = set()
        candidates: list[tuple[float, int, Hashable]] = []  # min-heap
        results: list[tuple[float, int, Hashable]] = []  # max-heap via negation

        for entry_id in entry_ids:
            if entry_id in visited:
                continue
            visited.add(entry_id)
            d = dist(query, vectors[entry_id])
            tie += 1
            heapq.heappush(candidates, (d, tie, entry_id))
            tie += 1
            heapq.heappush(results, (-d, tie, entry_id))

        while candidates:
            d, _, current = heapq.heappop(candidates)
            worst = -results[0][0]
            if d > worst and len(results) >= ef:
                break
            for neighbour_id in neighbours[current][layer]:
                if neighbour_id in visited:
                    continue
                visited.add(neighbour_id)
                nd = dist(query, vectors[neighbour_id])
                if len(results) < ef or nd < -results[0][0]:
                    tie += 1
                    heapq.heappush(candidates, (nd, tie, neighbour_id))
                    tie += 1
                    heapq.heappush(results, (-nd, tie, neighbour_id))
                    if len(results) > ef:
                        heapq.heappop(results)

        found = [(item_id, -neg_d) for neg_d, _, item_id in results]
        found.sort(key=lambda pair: pair[1])
        return found

    def search(
        self,
        query: Iterable[float],
        k: int = 10,
        ef_search: Optional[int] = None,
    ) -> list[tuple[Hashable, float]]:
        """Approximate k nearest neighbours, nearest first.

        Returns at most ``k`` results (fewer only when the index holds fewer
        vectors; an empty index returns ``[]``). When ``k`` is at least the
        index size the answer is computed exactly by scanning, since an
        approximate traversal could otherwise miss unreachable nodes while
        being asked for everything anyway.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        if ef_search is not None and (
            not isinstance(ef_search, int)
            or isinstance(ef_search, bool)
            or ef_search < 1
        ):
            raise ValueError("ef_search must be a positive integer")
        prepared = prepare(query, self.dim, self.metric, name="query")
        if not self._vectors:
            return []
        if k >= len(self._vectors):
            scored = [
                (item_id, self._dist(prepared, vector))
                for item_id, vector in self._vectors.items()
            ]
            scored.sort(key=lambda pair: pair[1])
            return [(i, max(0.0, d)) for i, d in scored[:k]]

        ef = max(ef_search if ef_search is not None else self.ef_search, k)
        entry = self._entry_point
        assert entry is not None  # non-empty index always has an entry point
        for layer in range(self._max_level, 0, -1):
            entry = self._search_layer(prepared, [entry], ef=1, layer=layer)[0][0]
        found = self._search_layer(prepared, [entry], ef=ef, layer=0)[:k]
        # Clamp possible -1e-16 cosine distances from floating-point drift.
        return [(i, max(0.0, d)) for i, d in found]
