"""Map detected vehicles to LED slots that must be switched off.

The camera image is split into a left and a right half. Each half drives one
headlight module with `slots_per_side` vertical slots. A vehicle whose box
overlaps a slot switches that slot off, so the oncoming driver is not dazzled.

This module has no hardware or ML dependencies, so it is fully unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Set, Tuple


@dataclass(frozen=True)
class Box:
    """Axis-aligned bounding box in pixel coordinates (x1 < x2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def x_center(self) -> float:
        return (self.x1 + self.x2) / 2.0


def _slot_index(x: float, half_start: float, half_width: float, slots: int) -> int:
    """Return the slot (0..slots-1) that pixel column x falls into, clamped."""
    ratio = (x - half_start) / half_width
    return max(0, min(int(ratio * slots), slots - 1))


def map_to_slots(
    boxes: Iterable[Box],
    frame_width: int,
    slots_per_side: int = 4,
    use_full_width: bool = True,
    margin_px: float = 0.0,
) -> Tuple[Set[int], Set[int]]:
    """Return (left_off, right_off): slot indices to switch OFF on each side.

    use_full_width=True  -> every slot the box (plus margin) overlaps goes off.
                            Wide or close vehicles darken several slots.
    use_full_width=False -> only the slot under the box centre goes off
                            (behaviour of the original prototype).
    """
    if frame_width <= 0:
        raise ValueError("frame_width must be positive")
    if slots_per_side <= 0:
        raise ValueError("slots_per_side must be positive")

    half = frame_width / 2.0
    left: Set[int] = set()
    right: Set[int] = set()

    for b in boxes:
        if use_full_width:
            x_lo = max(0.0, b.x1 - margin_px)
            x_hi = min(frame_width - 1e-6, b.x2 + margin_px)
        else:
            x_lo = x_hi = min(max(b.x_center, 0.0), frame_width - 1e-6)

        # Part of the box on the left half
        if x_lo < half:
            lo = _slot_index(x_lo, 0.0, half, slots_per_side)
            hi = _slot_index(min(x_hi, half - 1e-6), 0.0, half, slots_per_side)
            left.update(range(lo, hi + 1))
        # Part of the box on the right half
        if x_hi >= half:
            lo = _slot_index(max(x_lo, half), half, half, slots_per_side)
            hi = _slot_index(x_hi, half, half, slots_per_side)
            right.update(range(lo, hi + 1))

    return left, right
