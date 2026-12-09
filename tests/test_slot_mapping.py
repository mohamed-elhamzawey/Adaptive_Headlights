"""Requirement-based tests for slot mapping (see docs/requirements.md)."""
import pytest

from adaptive_headlights.slot_mapping import Box, map_to_slots

W = 640  # frame width; each half = 320 px, each slot = 80 px


def test_no_vehicle_all_slots_on():  # REQ-F-04
    assert map_to_slots([], W) == (set(), set())


@pytest.mark.parametrize(
    "x_center, expected",
    [(10, ({0}, set())), (100, ({1}, set())), (250, ({3}, set())),
     (330, (set(), {0})), (630, (set(), {3}))],
)
def test_center_mode_maps_to_expected_slot(x_center, expected):  # REQ-F-02
    box = Box(x_center - 5, 0, x_center + 5, 10)
    assert map_to_slots([box], W, use_full_width=False) == expected


def test_wide_vehicle_switches_off_every_overlapped_slot():  # REQ-F-03
    box = Box(90, 0, 250, 50)  # spans slots 1..3 on the left
    assert map_to_slots([box], W) == ({1, 2, 3}, set())


def test_vehicle_across_centre_line_affects_both_lamps():  # REQ-F-03
    box = Box(300, 0, 340, 50)
    assert map_to_slots([box], W) == ({3}, {0})


def test_margin_extends_dark_zone():  # REQ-F-05
    box = Box(165, 0, 200, 50)  # inside slot 2 (160-240 px) only
    assert map_to_slots([box], W) == ({2}, set())
    # 10 px margin reaches back to 155 px -> slot 1 also goes dark
    assert map_to_slots([box], W, margin_px=10) == ({1, 2}, set())


def test_boxes_outside_frame_are_clamped():  # REQ-NF-03 robustness
    box = Box(-50, 0, 2000, 50)
    assert map_to_slots([box], W) == ({0, 1, 2, 3}, {0, 1, 2, 3})


def test_multiple_vehicles_union():
    boxes = [Box(10, 0, 20, 5), Box(600, 0, 620, 5)]
    assert map_to_slots(boxes, W) == ({0}, {3})


def test_configurable_slot_count():
    box = Box(0, 0, 10, 5)
    left, right = map_to_slots([box], W, slots_per_side=8)
    assert left == {0} and right == set()


@pytest.mark.parametrize("width, slots", [(0, 4), (640, 0)])
def test_invalid_config_rejected(width, slots):
    with pytest.raises(ValueError):
        map_to_slots([], width, slots)
