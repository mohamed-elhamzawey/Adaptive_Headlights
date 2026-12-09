import numpy as np

from adaptive_headlights.led_output import SimulatedLed, render_slots


def test_render_marks_off_slots_dark():
    cell = 24
    img = render_slots({1}, {3}, slots_per_side=4, cell=cell)
    mid_y = img.shape[0] // 2
    slot_px = lambda side, s: img[mid_y, side * (4 * cell + cell) + s * cell + cell // 2]
    assert slot_px(0, 0).mean() > 150  # on
    assert slot_px(0, 1).mean() < 60   # off
    assert slot_px(1, 3).mean() < 60   # off
    assert slot_px(1, 0).mean() > 150  # on


def test_simulated_led_updates_image():
    led = SimulatedLed()
    before = led.image.copy()
    led.update({0}, set())
    assert not np.array_equal(before, led.image)
