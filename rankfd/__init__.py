"""Rank-based inference for independent one-way factorial designs."""

from ._rankfd import (
    AnovaResult,
    KruskalResult,
    RankFDResult,
    WaldResult,
    rankFD,
)

__all__ = [
    "AnovaResult",
    "KruskalResult",
    "RankFDResult",
    "WaldResult",
    "rankFD",
]

__version__ = "0.1.0"

