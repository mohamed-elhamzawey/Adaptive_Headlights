"""LED outputs: a simulated matrix (any PC) and real MAX7219 modules (Raspberry Pi).

Both implement the same interface, so the main loop does not care which one
is used (hardware abstraction, easy to test without the Pi).
"""
from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np


class LedOutput:
    def update(self, left_off: Iterable[int], right_off: Iterable[int]) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


def render_slots(
    left_off: Iterable[int], right_off: Iterable[int], slots_per_side: int = 4, cell: int = 24
) -> np.ndarray:
    """Draw both headlights as an image: lit slots yellow-white, off slots dark."""
    rows, cols = 8, slots_per_side * 2
    gap = cell  # space between left and right lamp
    img = np.full((rows * cell, cols * cell + gap, 3), 30, np.uint8)
    left_off, right_off = set(left_off), set(right_off)
    for side, off in ((0, left_off), (1, right_off)):
        for s in range(slots_per_side):
            x0 = side * (slots_per_side * cell + gap) + s * cell
            color = (40, 40, 40) if s in off else (180, 245, 255)
            cv2.rectangle(img, (x0 + 1, 1), (x0 + cell - 2, rows * cell - 2), color, -1)
    return img


class SimulatedLed(LedOutput):
    """Keeps the last rendered image; main.py overlays it on the video."""

    def __init__(self, slots_per_side: int = 4):
        self.slots_per_side = slots_per_side
        self.image = render_slots([], [], slots_per_side)

    def update(self, left_off, right_off) -> None:
        self.image = render_slots(left_off, right_off, self.slots_per_side)


class Max7219Led(LedOutput):
    """Two chains of 4 cascaded 8x8 MAX7219 modules on SPI0 (CE0 left, CE1 right).

    Wiring: DIN=GPIO10 (pin 19), CLK=GPIO11 (pin 23), CS left=GPIO8 (pin 24),
    CS right=GPIO7 (pin 26). One 8x8 block = one slot.
    """

    def __init__(self, slots_per_side: int = 4, contrast: int = 64):
        from luma.core.interface.serial import noop, spi
        from luma.led_matrix.device import max7219

        self.slots = slots_per_side
        self.left = max7219(spi(port=0, device=0, gpio=noop()), cascaded=slots_per_side)
        self.right = max7219(spi(port=0, device=1, gpio=noop()), cascaded=slots_per_side)
        for d in (self.left, self.right):
            d.contrast(contrast)
        self._last: Optional[tuple] = None

    def _draw(self, device, off) -> None:
        from luma.core.render import canvas

        w = device.width // self.slots
        with canvas(device) as draw:
            draw.rectangle((0, 0, device.width - 1, device.height - 1), fill="white")
            for s in off:
                if 0 <= s < self.slots:
                    draw.rectangle((s * w, 0, s * w + w - 1, device.height - 1), fill="black")

    def update(self, left_off, right_off) -> None:
        state = (frozenset(left_off), frozenset(right_off))
        if state == self._last:  # skip SPI traffic when nothing changed
            return
        self._draw(self.left, state[0])
        self._draw(self.right, state[1])
        self._last = state

    def close(self) -> None:
        for d in (self.left, self.right):
            d.clear()
