"""Opt-in recursive operator discovery for scalar and indexed tensor expressions."""

from .driver import RecursivePySRRegressor
from .tensor import RecursiveTensorPySRRegressor
from .vector import RecursiveVectorPySRRegressor

__all__ = [
    "RecursivePySRRegressor",
    "RecursiveTensorPySRRegressor",
    "RecursiveVectorPySRRegressor",
]
