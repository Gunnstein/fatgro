"""Anthes-inspired modified rainflow counting.

This module implements a sequence-preserving cycle-counting workflow in the
spirit of the modified rainflow approach described by Anthes, with explicit
virtual and closed hysteresis-loop events.

Reference
---------
Anthes, R.J., 1997. Modified rainflow counting keeping the load sequence. 
    International Journal of Fatigue 19, 529–535. 
    https://doi.org/10.1016/S0142-1123(97)00078-9


Implementation summary
----------------------
1. ``VirtualLoadCycle`` is emitted for rising half-cycles.
2. ``ClosedLoadCycle`` is emitted when a loop closes.
3. Extended loops are represented through sequence-linked events so simulation
    can apply the Figure 5 incremental correction.
"""
from __future__ import annotations

from dataclasses import dataclass

from .types import AnthesLoadCycle, ClosedLoadCycle, LoadCycle, VirtualLoadCycle


@dataclass(frozen=True)
class _Reversal:
    stress: float
    index: int


def _extract_reversals(stress_history: list[float]) -> list[_Reversal]:
    if len(stress_history) < 2:
        raise ValueError("stress_history must contain at least two points.")

    points = [float(v) for v in stress_history]
    compressed: list[float] = [points[0]]
    for value in points[1:]:
        if value != compressed[-1]:
            compressed.append(value)

    if len(compressed) < 2:
        raise ValueError("stress_history must contain at least two distinct points.")

    reversals: list[_Reversal] = [_Reversal(stress=compressed[0], index=0)]
    for i in range(1, len(compressed) - 1):
        prev_value = compressed[i - 1]
        curr_value = compressed[i]
        next_value = compressed[i + 1]
        left_slope = curr_value - prev_value
        right_slope = next_value - curr_value
        if left_slope * right_slope <= 0.0:
            reversals.append(_Reversal(stress=curr_value, index=len(reversals)))
    reversals.append(_Reversal(stress=compressed[-1], index=len(reversals)))
    return reversals


def _make_cycle(
    cycle_type: type[AnthesLoadCycle],
    left: float,
    right: float,
    *,
    valley_index: int,
    peak_index: int,
    closing_index: int | None = None,
) -> AnthesLoadCycle:
    return cycle_type(
        stress_min=min(left, right),
        stress_max=max(left, right),
        valley_index=valley_index,
        peak_index=peak_index,
        closing_index=closing_index,
    )


def anthes_modified_rainflow_count(
    stress_history: list[float],
) -> list[LoadCycle]:
    """Count cycles with a sequence-preserving Anthes-style procedure.

    The sequence is represented as event cycles. When a rising virtual loop is
    superseded, the new event includes a correction loop to subtract the former
    virtual contribution, in the spirit of Figure 5.
    """
    reversals = _extract_reversals(stress_history)

    stack: list[_Reversal] = []
    cycles: list[LoadCycle] = []
    # Maps start_stress → (end_stress, valley_index, peak_index)
    active_virtual_by_start: dict[float, tuple[float, int, int]] = {}

    def register_virtual(
        start_stress: float,
        peak_reversal: _Reversal,
        base_valley: _Reversal,
    ) -> None:
        """Emit a VirtualLoadCycle and update the active-virtual registry.

        When an extension occurs, ``base_valley`` is the immediate stack
        bottom (ignored because the prior entry supplies the true valley_index).
        For a fresh virtual, ``base_valley`` IS the valley reversal.
        """
        previous = active_virtual_by_start.get(start_stress)
        valley_index = previous[1] if previous is not None else base_valley.index
        peak_index = peak_reversal.index
        cycle = _make_cycle(
            VirtualLoadCycle,
            start_stress,
            peak_reversal.stress,
            valley_index=valley_index,
            peak_index=peak_index,
        )
        cycles.append(cycle)
        active_virtual_by_start[start_stress] = (peak_reversal.stress, valley_index, peak_index)

    for reversal in reversals:
        stack.append(reversal)

        if len(stack) >= 2 and stack[-1].stress > stack[-2].stress:
            rise_start = stack[-2].stress
            rise_end = stack[-1].stress

            extension_candidates = [
                start
                for start, (old_end, _, _) in active_virtual_by_start.items()
                if start <= rise_start and old_end < rise_end
            ]
            if extension_candidates:
                rise_start = min(extension_candidates)

            register_virtual(rise_start, stack[-1], stack[-2])

        while len(stack) >= 3:
            a = stack[-3]
            b = stack[-2]
            c = stack[-1]
            range_ab = abs(b.stress - a.stress)
            range_bc = abs(c.stress - b.stress)

            if range_ab > range_bc:
                break
            if range_ab == 0.0:
                del stack[-2]
                continue

            previous = active_virtual_by_start.pop(a.stress, None)
            valley_idx = previous[1] if previous is not None else a.index
            cycles.append(
                _make_cycle(
                    ClosedLoadCycle,
                    a.stress,
                    b.stress,
                    valley_index=valley_idx,
                    peak_index=b.index,
                    closing_index=c.index,
                )
            )
            del stack[-3:-1]

    return cycles


def anthes_damage_correction_factor(cycle: LoadCycle) -> float:
    """Return multiplicative factor for the main cycle damage."""
    return 1.0
