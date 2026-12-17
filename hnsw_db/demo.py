"""Benchmark/demo: HNSW vs exact brute force on SYNTHETIC random vectors.

Run with::

    python -m hnsw_db.demo

All data here is synthetic: vectors are drawn from a seeded Gaussian
distribution purely to exercise the index. Recall and timings therefore
describe this synthetic workload on the machine that ran it, not any real
dataset or production system.
"""

from __future__ import annotations

import argparse
import random
import time

from .exact import BruteForceIndex
from .hnsw import HNSWIndex


def make_synthetic_vectors(n: int, dim: int, seed: int) -> list[list[float]]:
    """SYNTHETIC data: ``n`` seeded Gaussian random vectors of length ``dim``."""
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]


def run_benchmark(
    n: int = 2000,
    dim: int = 32,
    queries: int = 100,
    k: int = 10,
    M: int = 12,
    ef_construction: int = 40,
    ef_search: int = 50,
    metric: str = "cosine",
    seed: int = 42,
) -> dict:
    """Build both indexes on synthetic data and measure recall and speed.

    Query vectors are synthetic too, drawn from a separate seeded stream so
    they are not members of the index. Recall@k is the mean fraction of the
    exact top-k ids that the HNSW top-k also returns.
    """
    if n <= 0 or dim <= 0 or queries <= 0:
        raise ValueError("n, dim and queries must be positive")
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")

    vectors = make_synthetic_vectors(n, dim, seed)
    query_vectors = make_synthetic_vectors(queries, dim, seed + 1)

    hnsw = HNSWIndex(
        dim=dim,
        M=M,
        ef_construction=ef_construction,
        ef_search=ef_search,
        metric=metric,
        seed=seed,
    )
    start = time.perf_counter()
    for item_id, vector in enumerate(vectors):
        hnsw.insert(item_id, vector)
    hnsw_build_s = time.perf_counter() - start

    exact = BruteForceIndex(dim=dim, metric=metric)
    start = time.perf_counter()
    for item_id, vector in enumerate(vectors):
        exact.insert(item_id, vector)
    exact_build_s = time.perf_counter() - start

    start = time.perf_counter()
    exact_results = [exact.search(q, k=k) for q in query_vectors]
    exact_query_s = time.perf_counter() - start

    start = time.perf_counter()
    hnsw_results = [hnsw.search(q, k=k) for q in query_vectors]
    hnsw_query_s = time.perf_counter() - start

    recall = sum(
        len({i for i, _ in approx} & {i for i, _ in truth}) / k
        for approx, truth in zip(hnsw_results, exact_results)
    ) / queries

    return {
        "n": n,
        "dim": dim,
        "queries": queries,
        "k": k,
        "M": M,
        "ef_construction": ef_construction,
        "ef_search": ef_search,
        "metric": metric,
        "seed": seed,
        "max_level": hnsw.max_level,
        "nodes_per_layer": hnsw.stats()["nodes_per_layer"],
        "hnsw_build_s": hnsw_build_s,
        "exact_build_s": exact_build_s,
        "hnsw_query_ms": hnsw_query_s / queries * 1000,
        "exact_query_ms": exact_query_s / queries * 1000,
        "speedup": exact_query_s / hnsw_query_s if hnsw_query_s > 0 else float("inf"),
        "recall_at_k": recall,
        "example_query_top5": hnsw_results[0][:5],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HNSW vs exact search benchmark on SYNTHETIC random vectors."
    )
    parser.add_argument("--n", type=int, default=2000, help="synthetic vectors to index")
    parser.add_argument("--dim", type=int, default=32, help="vector dimension")
    parser.add_argument("--queries", type=int, default=100, help="synthetic queries")
    parser.add_argument("--k", type=int, default=10, help="neighbours per query")
    parser.add_argument("--m", type=int, default=12, dest="M", help="HNSW M parameter")
    parser.add_argument("--ef-construction", type=int, default=40)
    parser.add_argument("--ef-search", type=int, default=50)
    parser.add_argument("--metric", choices=("cosine", "euclidean"), default="cosine")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    r = run_benchmark(
        n=args.n,
        dim=args.dim,
        queries=args.queries,
        k=args.k,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        metric=args.metric,
        seed=args.seed,
    )

    print("HNSW vector database - benchmark on SYNTHETIC random vectors")
    print(
        f"  data: SYNTHETIC Gaussian vectors, N={r['n']}, dim={r['dim']}, "
        f"queries={r['queries']}, seed={r['seed']} (queries seed={r['seed'] + 1})"
    )
    print(
        f"  config: metric={r['metric']}, M={r['M']}, "
        f"efConstruction={r['ef_construction']}, efSearch={r['ef_search']}, k={r['k']}"
    )
    print(f"  graph: max_level={r['max_level']}, nodes_per_layer={r['nodes_per_layer']}")
    print(f"  build time:  HNSW {r['hnsw_build_s']:.3f}s | exact {r['exact_build_s']:.3f}s")
    print(
        f"  query time:  HNSW {r['hnsw_query_ms']:.3f} ms/query | "
        f"exact {r['exact_query_ms']:.3f} ms/query"
    )
    print(f"  query speedup vs exact (synthetic data): {r['speedup']:.1f}x")
    print(f"  recall@{r['k']} vs exact (synthetic data): {r['recall_at_k']:.3f}")
    print("  example top-5 for synthetic query 0 (id, distance):")
    for item_id, dist in r["example_query_top5"]:
        print(f"    {item_id}: {dist:.4f}")
    print("  note: synthetic-data results only; timings depend on the machine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
