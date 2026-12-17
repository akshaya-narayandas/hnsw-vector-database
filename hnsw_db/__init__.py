"""HNSW approximate nearest-neighbour index, built from scratch.

Standard library only. See :class:`HNSWIndex` for the approximate index and
:class:`BruteForceIndex` for the exact baseline it is measured against.
"""

from .distances import cosine_similarity, euclidean_distance
from .exact import BruteForceIndex
from .hnsw import HNSWIndex

__all__ = [
    "HNSWIndex",
    "BruteForceIndex",
    "cosine_similarity",
    "euclidean_distance",
]

__version__ = "0.1.0"
