"""Rank-based inference for independent one-way factorial designs."""

from ._rankfd import (
    AnovaResult,
    KruskalResult,
    RankFDResult,
    WaldResult,
    rankFD,
)
from ._tukey import MCTPResult

__all__ = [
    "AnovaResult",
    "KruskalResult",
    "MCTPResult",
    "RankFDResult",
    "WaldResult",
    "rankFD",
]

__version__ = "0.2.0"

