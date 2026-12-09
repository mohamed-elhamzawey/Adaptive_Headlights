"""Tests for pre/post-processing of the detector (no model file needed)."""
import numpy as np

from adaptive_headlights.detector import decode_heads, letterbox


def _logit(p):
    return np.log(p / (1 - p))


def _empty_heads():
    # very negative logits -> sigmoid ~ 0 everywhere
    return [np.full((1, 3, g, g, 85), -20.0, np.float32) for g in (80, 40, 20)]


def test_letterbox_keeps_aspect_ratio_and_pads():
    img = np.zeros((480, 640, 3), np.uint8)
    out, scale, (px, py) = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert scale == 1.0 and px == 0 and py == 80


def test_decode_empty_output_gives_no_boxes():
    boxes, scores, cls = decode_heads(_empty_heads(), conf_thres=0.25)
    assert len(boxes) == 0


def test_decode_single_car_cell():
    heads = _empty_heads()
    h = heads[2]  # stride 32 head, 20x20 grid
    a, gy, gx = 0, 10, 5
    h[0, a, gy, gx, 0:2] = 0.0          # sigmoid=0.5 -> offset 0.5 -> cell centre
    h[0, a, gy, gx, 2:4] = 0.0          # sigmoid=0.5 -> wh = anchor (116, 90)
    h[0, a, gy, gx, 4] = _logit(0.9)    # objectness
    h[0, a, gy, gx, 5 + 2] = _logit(0.9)  # class 2 = car
    boxes, scores, cls = decode_heads(heads, conf_thres=0.5)
    assert len(boxes) == 1
    assert cls[0] == 2
    assert np.isclose(scores[0], 0.81, atol=1e-3)
    cx, cy = (boxes[0, 0] + boxes[0, 2]) / 2, (boxes[0, 1] + boxes[0, 3]) / 2
    assert np.isclose(cx, (gx + 0.5) * 32) and np.isclose(cy, (gy + 0.5) * 32)
    assert np.isclose(boxes[0, 2] - boxes[0, 0], 116)


def test_non_vehicle_classes_are_ignored():  # REQ-F-01
    heads = _empty_heads()
    heads[0][0, 0, 3, 3, 4] = _logit(0.99)
    heads[0][0, 0, 3, 3, 5 + 0] = _logit(0.99)  # class 0 = person
    boxes, _, _ = decode_heads(heads, conf_thres=0.25)
    assert len(boxes) == 0
