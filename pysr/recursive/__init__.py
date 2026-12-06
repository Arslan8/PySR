"""Opt-in recursive operator discovery for scalar and indexed tensor expressions."""

from .challenge import challenge_callable
from .driver import RecursivePySRRegressor
from .symbolic_history import RecursiveHistoryPySRRegressor
from .tensor import RecursiveTensorPySRRegressor
from .vector import RecursiveVectorPySRRegressor
from .vector_history import VectorAffineHistoryRegressor

__all__ = [
    "RecursiveHistoryPySRRegressor",
    "RecursivePySRRegressor",
    "RecursiveTensorPySRRegressor",
    "RecursiveVectorPySRRegressor",
    "VectorAffineHistoryRegressor",
    "challenge_callable",
]
