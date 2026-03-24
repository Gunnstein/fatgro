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

from .types import ClosedLoadCycle, LoadCycle, LoadHistory, VirtualLoadCycle


@dataclass(frozen=True, slots=True)
class _Reversal:
    stress: float
    index: int


def _extract_reversals(stress_history: list[float]) -> list[_Reversal]:
    if len(stress_history) < 2:
        raise ValueError("stress_history must contain at least two points.")

    # Stream conversion/compression to avoid creating an extra full-sized list.
    iterator = iter(stress_history)
    first_value = float(next(iterator))
    compressed: list[float] = [first_value]
    append_compressed = compressed.append
    last_value = first_value
    for value in iterator:
        numeric_value = float(value)
        if numeric_value != last_value:
            append_compressed(numeric_value)
            last_value = numeric_value

    if len(compressed) < 2:
        raise ValueError("stress_history must contain at least two distinct points.")

    reversals: list[_Reversal] = [_Reversal(stress=compressed[0], index=0)]
    append_reversal = reversals.append
    reversal_index = 1
    for i in range(1, len(compressed) - 1):
        prev_value = compressed[i - 1]
        curr_value = compressed[i]
        next_value = compressed[i + 1]
        left_slope = curr_value - prev_value
        right_slope = next_value - curr_value
        if left_slope * right_slope <= 0.0:
            append_reversal(_Reversal(stress=curr_value, index=reversal_index))
            reversal_index += 1
    append_reversal(_Reversal(stress=compressed[-1], index=reversal_index))
    return reversals


def anthes_modified_rainflow_count(
    stress_history: list[float],
) -> LoadHistory:
    """Count cycles with a sequence-preserving Anthes-style procedure.

    The sequence is represented as event cycles. When a rising virtual loop is
    superseded, the new event includes a correction loop to subtract the former
    virtual contribution, in the spirit of Figure 5.
    """
    reversals = _extract_reversals(stress_history)

    stack: list[_Reversal] = []
    cycles = LoadHistory()
    # Maps start_stress → (end_stress, valley_index, peak_index)
    active_virtual_by_start: dict[float, tuple[float, int, int]] = {}

    append_stack = stack.append
    append_cycle = cycles.append
    get_active_virtual = active_virtual_by_start.get
    pop_active_virtual = active_virtual_by_start.pop
    active_virtual_items = active_virtual_by_start.items

    for reversal in reversals:
        append_stack(reversal)

        if len(stack) >= 2 and stack[-1].stress > stack[-2].stress:
            rise_start = stack[-2].stress
            rise_end = stack[-1].stress

            best_extension_start: float | None = None
            for start, (old_end, _, _) in active_virtual_items():
                if start <= rise_start and old_end < rise_end:
                    if best_extension_start is None or start < best_extension_start:
                        best_extension_start = start
            if best_extension_start is not None:
                rise_start = best_extension_start

            previous = get_active_virtual(rise_start)
            valley_index = previous[1] if previous is not None else stack[-2].index
            peak_index = stack[-1].index

            left = rise_start
            right = stack[-1].stress
            if left <= right:
                append_cycle(
                    VirtualLoadCycle(
                        stress_min=left,
                        stress_max=right,
                        valley_index=valley_index,
                        peak_index=peak_index,
                    )
                )
            else:
                append_cycle(
                    VirtualLoadCycle(
                        stress_min=right,
                        stress_max=left,
                        valley_index=valley_index,
                        peak_index=peak_index,
                    )
                )
            active_virtual_by_start[rise_start] = (stack[-1].stress, valley_index, peak_index)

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

            previous = pop_active_virtual(a.stress, None)
            valley_idx = previous[1] if previous is not None else a.index

            left = a.stress
            right = b.stress
            if left <= right:
                append_cycle(
                    ClosedLoadCycle(
                        stress_min=left,
                        stress_max=right,
                        valley_index=valley_idx,
                        peak_index=b.index,
                        closing_index=c.index,
                    )
                )
            else:
                append_cycle(
                    ClosedLoadCycle(
                        stress_min=right,
                        stress_max=left,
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
