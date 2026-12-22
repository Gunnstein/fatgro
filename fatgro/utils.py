"""Utility functions and load-history helpers.

Root finding
------------
find_roots(f, x_min, x_max, ...)
    Locates all real roots of a scalar function ``f`` on the interval
    ``[x_min, x_max]`` using uniform sampling to detect sign changes,
    followed by bisection refinement.  Near-zero samples are treated as
    roots directly.  Duplicate roots closer than ``tol`` apart are merged.
    Useful for solving implicit equations such as finding the crack length
    at which ``K(a) = K_c``.

Load-history helpers
--------------------
constant_amplitude_history(stress_min, stress_max, n_cycles, ...)
    Returns a list of ``n_cycles`` identical :class:`~fatgro.types.LoadCycle`
    objects — the simplest possible fatigue load history.

baseline_overload_history(stress_min, stress_max, n_pre, overload_stress_max, n_post, ...)
    Builds a three-block history: ``n_pre`` baseline cycles, one overload
    cycle, then ``n_post`` baseline cycles.  The overload ``stress_min``
    defaults to the baseline ``stress_min`` if not supplied.
"""
from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import LoadCycle, LoadHistory


def _bisect_root(
    func: Callable[[float], float],
    left: float,
    right: float,
    *,
    tol: float,
    max_iter: int,
) -> float:
    """Find a root in [left, right] where f(left) and f(right) have opposite signs."""
    f_left = func(left)
    f_right = func(right)
    if f_left == 0.0:
        return left
    if f_right == 0.0:
        return right

    for _ in range(max_iter):
        mid = 0.5 * (left + right)
        f_mid = func(mid)

        if abs(f_mid) <= tol or abs(right - left) <= tol:
            return mid

        if f_left * f_mid <= 0.0:
            right = mid
            f_right = f_mid
        else:
            left = mid
            f_left = f_mid

    return 0.5 * (left + right)


def _dedupe_sorted(values: list[float], tol: float) -> list[float]:
    """Deduplicate sorted values using an absolute tolerance."""
    if not values:
        return values
    out = [values[0]]
    for val in values[1:]:
        if abs(val - out[-1]) > tol:
            out.append(val)
    return out


def find_roots(
    func: Callable[[float], float],
    x_min: float,
    x_max: float,
    *,
    num_samples: int = 1000,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> list[float]:
    """Find approximate real roots of ``func`` on ``[x_min, x_max]``.

    Notes
    -----
    The interval is sampled uniformly. Candidate roots are identified by either
    sign changes between adjacent points or near-zero sampled values. Bracketed
    roots are refined by bisection.
    """
    if x_max <= x_min:
        raise ValueError("x_max must be greater than x_min.")
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2.")
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")

    step = (x_max - x_min) / (num_samples - 1)
    xs = [x_min + i * step for i in range(num_samples)]

    roots: list[float] = []
    prev_x = xs[0]
    prev_f = func(prev_x)

    if math.isfinite(prev_f) and abs(prev_f) <= tol:
        roots.append(prev_x)

    for x in xs[1:]:
        fx = func(x)

        if not (math.isfinite(prev_f) and math.isfinite(fx)):
            prev_x, prev_f = x, fx
            continue

        if abs(fx) <= tol:
            roots.append(x)
        elif prev_f * fx < 0.0:
            roots.append(
                _bisect_root(
                    func,
                    prev_x,
                    x,
                    tol=tol,
                    max_iter=max_iter,
                )
            )

        prev_x, prev_f = x, fx

    roots.sort()
    return _dedupe_sorted(roots, tol=max(10.0 * tol, 1e-12))


def constant_amplitude_history(
    stress_min: float,
    stress_max: float,
    n_cycles: int,
    label: str = "baseline",
) -> "LoadHistory":
    """Return a constant-amplitude load history."""
    if n_cycles < 0:
        raise ValueError("n_cycles must be nonnegative.")

    from .types import LoadCycle, LoadHistory

    return LoadHistory(
        LoadCycle(stress_min=stress_min, stress_max=stress_max, label=label)
        for _ in range(n_cycles)
    )


def baseline_overload_history(
    stress_min: float,
    stress_max: float,
    n_pre: int,
    *,
    overload_stress_min: float | None = None,
    overload_stress_max: float,
    n_post: int = 0,
) -> "LoadHistory":
    """Return a baseline-plus-single-overload history."""
    from .types import LoadCycle

    if overload_stress_min is None:
        overload_stress_min = stress_min
    history = constant_amplitude_history(stress_min, stress_max, n_pre, label="baseline")
    history.append(LoadCycle(stress_min=overload_stress_min, stress_max=overload_stress_max, label="overload"))
    history.extend(constant_amplitude_history(stress_min, stress_max, n_post, label="post-overload"))
    return history
