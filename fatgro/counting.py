"""Cycle counting for extracting load cycles from load histories.


"""
from __future__ import annotations

from collections.abc import Sequence

import fatpack
import numpy as np

from .types import LoadCycle, LoadHistory


def _as_signal(load_history: Sequence[float], min_range: float) -> np.ndarray:
    """Return the load history as an array, and check the input."""
    signal = np.asarray(load_history, dtype=float)
    if signal.ndim != 1:
        raise ValueError("load_history must be a one-dimensional sequence.")
    if signal.size < 2:
        raise ValueError("load_history must contain at least two points.")

    if min_range < 0.0:
        raise ValueError("min_range must be non-negative.")
    return signal


def find_rainflow_loadcycles(
    load_history: Sequence[float],
    *,
    bins: int = 2**16,
    preserve_order: bool = False,
    min_range: float = 0.0,
) -> LoadHistory:
    """Return cycles from a load history using rainflow cycle counting.

    Parameters
    ----------
    load_history
        Sequence of load values forming a time history.
    bins
        Number of load levels used by :func:`fatpack.find_rainflow_ranges`.
    preserve_order
        Return the cycles in the order their peaks occur in the load history.
        The default is the order the cycles are closed by the rainflow algorithm,
        where the largest cycles are last. Use ``True`` with load interaction
        models, otherwise overloads are applied too late.
    min_range
        Cycles with a smaller range are left out.

    Returns
    -------
    LoadHistory
        Counted cycles represented as :class:`LoadCycle` entries.

    Notes
    -----
    The load history is taken as repeating, i.e. the residue is closed by
    repeating it. The cycles are the same for both values of ``preserve_order``.
    Sorting by peaks corresponds to the "Modified ASTM Rainflow" option for
    repeating histories in NASGRO.

    If the load history starts and ends at the same peak, that peak is counted
    once and placed at the end.

    The valley of a rainflow cycle may occur before its peak. This does not matter
    to interaction models where only K_max affects later cycles, e.g. the Wheeler
    and Willenborg models. :class:`~fatgro.interaction.HuangMoanModel` takes the
    valley as following the peak, and an underload that occurs before an overload
    is then treated as if it follows it. Use :func:`find_peak_valley_loadcycles`
    if this is important.
    """
    signal = _as_signal(load_history, min_range)
    ranges, means = fatpack.find_rainflow_ranges(
        signal,
        k=bins,
        return_means=True,
        sort_by="peak" if preserve_order else "closing",
    )
    cycles = [
        LoadCycle(stress_min=float(mean - rng / 2.0), stress_max=float(mean + rng / 2.0))
        for rng, mean in zip(ranges, means)
        if rng >= min_range
    ]
    return LoadHistory(cycles)


def find_peak_valley_loadcycles(
    load_history: Sequence[float],
    *,
    bins: int = 2**16,
    min_range: float = 0.0,
) -> LoadHistory:
    """Return cycles where each peak is paired with the valley that follows it.

    Parameters
    ----------
    load_history
        Sequence of load values forming a time history.
    bins
        Number of load levels used by :func:`fatpack.find_peak_valley_cycles`.
    min_range
        Cycles with a smaller range are removed from the load history with a
        racetrack filter before the peaks and valleys are paired.

    Returns
    -------
    LoadHistory
        Cycles in time order represented as :class:`LoadCycle` entries.

    Notes
    -----
    The cycles are in the form used by :class:`~fatgro.interaction.HuangMoanModel`,
    where the order of overloads and underloads matters.

    This is not a rainflow count. A small cycle within a large range splits the
    large range in two, which underestimates the crack growth. Use ``min_range``
    to filter out small cycles, or :func:`find_rainflow_loadcycles` if the order
    of overloads and underloads is not important.

    The load history is not taken as repeating, so a valley before the first
    peak or a peak after the last valley is left out. The filter always keeps the
    first and last point, and the first and last cycle may therefore have a range
    smaller than ``min_range``.
    """
    signal = _as_signal(load_history, min_range)
    cycles = fatpack.find_peak_valley_cycles(signal, k=bins, h=min_range)
    return LoadHistory(
        LoadCycle(stress_min=float(valley), stress_max=float(peak))
        for peak, valley in cycles
    )
