"""Rainflow counting utilities built on fatpack.

This module provides a thin adapter from fatpack's rainflow output
(range/mean representation) to :class:`lefm.types.LoadCycle` objects.
"""
from __future__ import annotations

from collections.abc import Sequence

import fatpack
import numpy as np

from .types import LoadCycle, LoadHistory


def find_rainflow_loadcycles(
    stress_history: Sequence[float],
    *,
    bins: int = 2**16,
) -> LoadHistory:
    """Count rainflow cycles from a stress history using fatpack.

    Parameters
    ----------
    stress_history
        Sequence of stress values forming a time history.
    bins
        Number of load levels used by :func:`fatpack.find_rainflow_ranges`.

    Returns
    -------
    LoadHistory
        Counted cycles represented as :class:`LoadCycle` entries.
    """
    signal = np.asarray(stress_history, dtype=float)
    if signal.ndim != 1:
        raise ValueError("stress_history must be a one-dimensional sequence.")
    if signal.size < 2:
        raise ValueError("stress_history must contain at least two points.")

    ranges, means = fatpack.find_rainflow_ranges(signal, k=bins, return_means=True)
    cycles = [
        LoadCycle(stress_min=float(mean - rng / 2.0), stress_max=float(mean + rng / 2.0))
        for rng, mean in zip(ranges, means)
    ]
    return LoadHistory(cycles)


