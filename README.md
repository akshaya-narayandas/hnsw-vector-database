# hnsw-vector-database

An HNSW (Hierarchical Navigable Small World) approximate nearest-neighbour
index built from scratch in pure Python — standard library only, no
dependencies. It implements the multi-layer proximity graph from Malkov &
Yashunin's HNSW paper, plus an exact brute-force baseline so recall and
speed can be measured honestly against ground truth.

This is a learning/portfolio implementation, not a production vector
database: it is in-memory only, single-threaded, and pure Python, so it is
far slower than native libraries such as FAISS or hnswlib. What it does
show is the complete algorithm — random level assignment, greedy layer
descent, beam search, heuristic neighbour selection, and bidirectional
linking with pruning — in readable, tested code.

## How it works

Every inserted vector is assigned a random maximum layer drawn from an
exponentially decaying distribution (`level = floor(-ln(uniform) / ln(M))`),
so upper layers are sparse "express lanes" and layer 0 contains every node.
Within a layer, each node links to up to `M` neighbours chosen with the
paper's heuristic (a candidate is kept only if it is closer to the node than
to any already-selected neighbour, favouring links in diverse directions);
reverse links may accumulate up to `2M` on layer 0 before being pruned.

A query starts at the entry point, greedily descends the upper layers
(always moving to the closest neighbour), then runs a best-first beam
search of width `efSearch` on layer 0. Insertion follows the same descent,
using a beam of width `efConstruction` to pick links at each layer the new
node joins.

```mermaid
flowchart TD
    subgraph insert["Insert(vector)"]
        I1["Assign random level<br/>floor(-ln(u) / ln M)"] --> I2["Greedy descent through<br/>layers above the level"]
        I2 --> I3["Beam search (efConstruction)<br/>on each joined layer"]
        I3 --> I4["Heuristic neighbour selection<br/>+ bidirectional links, prune to M / 2M"]
    end
    subgraph query["Search(query, k)"]
        Q1["Start at entry point<br/>(top layer)"] --> Q2["Greedy descent<br/>layer by layer"]
        Q2 --> Q3["Beam search on layer 0<br/>width efSearch"]
        Q3 --> Q4["Return k nearest<br/>(id, distance) pairs"]
    end
    subgraph exact["BruteForceIndex (baseline)"]
        E1["Compare query against<br/>every stored vector"] --> E2["Exact top-k<br/>(ground truth for recall)"]
    end
    insert --> query
    query -. "recall@k measured against" .-> exact
```

### Parameters

| Parameter | Meaning | Effect of increasing it |
| --- | --- | --- |
| `M` | Max neighbours linked per node per layer (`2M` allowed on layer 0) | Better recall, more memory, slower inserts |
| `ef_construction` | Beam width while inserting | Better graph quality, slower inserts |
| `ef_search` | Beam width while querying (overridable per query) | Better recall, slower queries |
| `metric` | `"cosine"` (distance `1 - cosine similarity`) or `"euclidean"` | — |
| `seed` | Seed for random level assignment | Makes construction reproducible for a given insertion order |

## Usage

```python
from hnsw_db import HNSWIndex

index = HNSWIndex(dim=3, M=8, ef_construction=40, ef_search=40, metric="cosine", seed=42)
index.insert("cat", [1.0, 0.1, 0.0])
index.insert("dog", [0.9, 0.2, 0.1])
index.insert("car", [0.0, 0.1, 1.0])
index.insert("bus", [0.1, 0.0, 0.9])

for item_id, distance in index.search([1.0, 0.0, 0.0], k=2):
    print(item_id, round(distance, 4))
print(index.stats()["size"], "vectors, max level", index.max_level)
```

Real output of the snippet above:

```text
cat 0.005
dog 0.0295
4 vectors, max level 1
```

Ids can be any hashable type (strings, ints, tuples, …). Duplicate ids,
dimension mismatches, non-finite values, zero vectors under cosine, and
invalid `M`/`ef`/`k` values all raise `ValueError`. Searching an empty
index returns `[]`; asking for `k` at least the index size returns every
vector, computed exactly by scanning (an approximate traversal could
otherwise miss unreachable nodes while being asked for everything anyway).

## Demo / benchmark

One command, no setup beyond Python 3.11+:

```bash
python -m hnsw_db.demo
```

This builds both indexes on **synthetic** seeded Gaussian random vectors and
measures recall@k and query speed against the exact baseline. Options such
as `--n`, `--dim`, `--m`, `--ef-construction`, `--ef-search`, `--metric`,
and `--seed` are available (`python -m hnsw_db.demo --help`).

Real captured output of the default run:

```text
HNSW vector database - benchmark on SYNTHETIC random vectors
  data: SYNTHETIC Gaussian vectors, N=2000, dim=32, queries=100, seed=42 (queries seed=43)
  config: metric=cosine, M=12, efConstruction=40, efSearch=50, k=10
  graph: max_level=3, nodes_per_layer={0: 2000, 1: 156, 2: 13, 3: 2}
  build time:  HNSW 5.164s | exact 0.018s
  query time:  HNSW 1.745 ms/query | exact 3.977 ms/query
  query speedup vs exact (synthetic data): 2.3x
  recall@10 vs exact (synthetic data): 0.971
  example top-5 for synthetic query 0 (id, distance):
    1496: 0.4910
    248: 0.4953
    1808: 0.4974
    426: 0.5109
    1697: 0.5121
  note: synthetic-data results only; timings depend on the machine.
```

### Measured results (synthetic data only)

All numbers below come from the captured run above: **synthetic** Gaussian
random vectors, N=2000, dim=32, 100 synthetic queries, seed=42 (queries
seed=43), cosine metric, M=12, efConstruction=40, efSearch=50, k=10.

| Metric (synthetic data) | Value |
| --- | --- |
| recall@10 vs exact search | 0.971 |
| Query speedup vs exact search | 2.3x (1.745 vs 3.977 ms/query) |
| HNSW build time | 5.164 s |
| Graph layers | 4 (2000 / 156 / 13 / 2 nodes per layer) |

Recall is reproducible for the fixed seed; timings vary by machine and are
only meaningful as a same-machine comparison against the exact baseline in
the same run. Isotropic Gaussian vectors are a hard case for graph search
(distances concentrate in higher dimensions), and pure Python is slow — the
modest speedup at N=2000 is the honest result for this setup, not a claim
about HNSW in general or about any real dataset.

## Tests

52 unit tests (standard-library `unittest`) cover distance functions, the
exact baseline's correctness, HNSW happy paths, edge cases (empty index,
single vector, `k` larger than the index, string ids), failure modes
(duplicate ids, dimension mismatch, invalid `M`/`ef`/`k`/metric, zero and
non-finite vectors), graph structure invariants (layer 0 holds every node,
link counts bounded by `M`/`2M`, entry point at the top layer, seeded
reproducibility), and recall sanity against the exact baseline on synthetic
data.

```bash
python -m unittest discover -s tests -v
```

## Project layout

```text
hnsw_db/
  __init__.py    public API exports
  hnsw.py        HNSWIndex: multi-layer graph, insert, k-NN search
  exact.py       BruteForceIndex: exact baseline / ground truth
  distances.py   cosine & euclidean distances, vector validation
  demo.py        synthetic-data benchmark (python -m hnsw_db.demo)
tests/           52 unittest tests
pyproject.toml   packaging metadata (no dependencies)
```

## Limitations

- **In-memory only** — no persistence, no on-disk format, no server/API.
- **No deletion or update** — ids are insert-only; rebuilding is the way to
  remove vectors (deletion in HNSW graphs is genuinely tricky).
- **Pure Python, single-threaded** — build time in particular is slow
  compared with native implementations; this is for understanding and
  small-scale experimentation, not production serving.
- **Approximate by design** — results can miss true neighbours; recall
  depends on `M`, `ef_construction`, `ef_search`, dimensionality, and the
  data distribution. Only cosine and euclidean metrics are supported, with
  a fixed dimension per index and no metadata filtering.

## Reference

Malkov, Y. A., & Yashunin, D. A. (2018). *Efficient and robust approximate
nearest neighbor search using Hierarchical Navigable Small World graphs.*
arXiv:1603.09320. This implementation was written from scratch following
the algorithm described there.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Akshaya Narayandas.
