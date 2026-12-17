"""Distance functions and vector validation (standard library only)."""

from __future__ import annotations

import math
from operator import mul
from typing import Iterable, Sequence

SUPPORTED_METRICS = ("cosine", "euclidean")


def validate_metric(metric: str) -> str:
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}"
        )
    return metric


def validate_vector(vector: Iterable[float], dim: int, *, name: str = "vector") -> tuple[float, ...]:
    """Return ``vector`` as a tuple of floats, checking shape and finiteness."""
    try:
        values = tuple(float(v) for v in vector)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an iterable of real numbers") from exc
    if len(values) != dim:
        raise ValueError(f"{name} has dimension {len(values)}, expected {dim}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain only finite values")
    return values


def normalize(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        raise ValueError("cosine distance is undefined for a zero vector")
    return tuple(v / norm for v in vector)


def prepare(vector: Iterable[float], dim: int, metric: str, *, name: str = "vector") -> tuple[float, ...]:
    """Validate a vector and put it in the form stored/compared for ``metric``.

    Cosine vectors are L2-normalised once, so cosine distance later is a
    single dot product.
    """
    values = validate_vector(vector, dim, name=name)
    if metric == "cosine":
        return normalize(values)
    return values


def distance(a: Sequence[float], b: Sequence[float], metric: str) -> float:
    """Distance between two *prepared* vectors (smaller is nearer).

    For cosine this is ``1 - cos_similarity`` in ``[0, 2]`` and assumes both
    inputs are already L2-normalised (see :func:`prepare`). For euclidean it
    is the ordinary L2 distance.
    """
    if metric == "cosine":
        dot = sum(map(mul, a, b))
        # Clamp against floating-point drift just outside [-1, 1].
        dot = max(-1.0, min(1.0, dot))
        return 1.0 - dot
    if metric == "euclidean":
        return math.dist(a, b)
    raise ValueError(f"unsupported metric {metric!r}")


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    """Cosine similarity of two raw (unnormalised) vectors of equal length."""
    va = tuple(float(v) for v in a)
    vb = tuple(float(v) for v in b)
    if len(va) != len(vb):
        raise ValueError(f"dimension mismatch: {len(va)} != {len(vb)}")
    if not va:
        raise ValueError("vectors must be non-empty")
    if not all(math.isfinite(v) for v in va + vb):
        raise ValueError("vectors must contain only finite values")
    na = normalize(va)
    nb = normalize(vb)
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(na, nb))))


def euclidean_distance(a: Iterable[float], b: Iterable[float]) -> float:
    """Euclidean (L2) distance between two raw vectors of equal length."""
    va = tuple(float(v) for v in a)
    vb = tuple(float(v) for v in b)
    if len(va) != len(vb):
        raise ValueError(f"dimension mismatch: {len(va)} != {len(vb)}")
    if not va:
        raise ValueError("vectors must be non-empty")
    if not all(math.isfinite(v) for v in va + vb):
        raise ValueError("vectors must contain only finite values")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))
