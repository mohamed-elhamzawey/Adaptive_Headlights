"""Vehicle detector: YOLOv7-tiny exported to ONNX, run with ONNX Runtime.

The exported model returns the three raw detection heads
([1,3,80,80,85], [1,3,40,40,85], [1,3,20,20,85]) without the final decode step.
The original prototype read these raw values directly as scores, which gave
meaningless confidences. This module applies the standard YOLOv7 decode
(sigmoid, grid offset, anchor scaling), keeps only vehicle classes and runs NMS.
No PyTorch or YOLOv7 source checkout is needed at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .slot_mapping import Box

# COCO class ids
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# YOLOv7-tiny anchors (pixels) for strides 8, 16, 32
ANCHORS = np.array(
    [
        [[10, 13], [16, 30], [33, 23]],
        [[30, 61], [62, 45], [59, 119]],
        [[116, 90], [156, 198], [373, 326]],
    ],
    dtype=np.float32,
)
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    box: Box
    score: float
    class_id: int

    @property
    def label(self) -> str:
        return VEHICLE_CLASSES.get(self.class_id, str(self.class_id))


def letterbox(
    img: np.ndarray, new_size: int = 640, color=(114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize keeping aspect ratio and pad to new_size x new_size.

    Returns (padded image, scale, (pad_x, pad_y)).
    """
    h, w = img.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (new_size - nw) // 2, (new_size - nh) // 2
    out = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def decode_heads(
    heads: Sequence[np.ndarray], conf_thres: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw YOLOv7 heads into (boxes_xyxy, scores, class_ids) in
    letterboxed 640x640 pixel coordinates. Only vehicle classes are kept."""
    all_boxes, all_scores, all_cls = [], [], []
    vehicle_ids = np.array(sorted(VEHICLE_CLASSES))

    # Sort heads by grid size, largest grid (stride 8) first
    heads = sorted(heads, key=lambda h: -h.shape[2])
    for head, stride, anchors in zip(heads, STRIDES, ANCHORS):
        _, na, gh, gw, _ = head.shape
        p = _sigmoid(head[0].astype(np.float32))  # [na, gh, gw, 85]

        obj = p[..., 4]
        cls_scores = p[..., 5:][..., vehicle_ids] * obj[..., None]
        best = cls_scores.argmax(-1)
        score = cls_scores.max(-1)
        keep = score > conf_thres
        if not keep.any():
            continue

        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        grid = np.stack((gx, gy), -1)[None].astype(np.float32)  # [1,gh,gw,2]
        xy = (p[..., 0:2] * 2.0 - 0.5 + grid) * stride
        wh = (p[..., 2:4] * 2.0) ** 2 * anchors[:, None, None, :]

        xy, wh = xy[keep], wh[keep]
        boxes = np.concatenate((xy - wh / 2, xy + wh / 2), axis=1)
        all_boxes.append(boxes)
        all_scores.append(score[keep])
        all_cls.append(vehicle_ids[best[keep]])

    if not all_boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    return np.concatenate(all_boxes), np.concatenate(all_scores), np.concatenate(all_cls)


class VehicleDetector:
    def __init__(
        self,
        model_path: str,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        input_size: int = 640,
        threads: int = 0,
    ):
        import onnxruntime as ort  # imported here so tests can run without it

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.input_size = input_size

    def preprocess(self, frame_bgr: np.ndarray):
        if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:  # drop alpha (Picamera2)
            frame_bgr = frame_bgr[:, :, :3]
        img, scale, pad = letterbox(frame_bgr, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blob = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return blob, scale, pad

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        blob, scale, (pad_x, pad_y) = self.preprocess(frame_bgr)
        heads = self.session.run(None, {self.input_name: blob})
        boxes, scores, cls = decode_heads(heads, self.conf_thres)
        if len(boxes) == 0:
            return []

        # Undo letterbox -> original frame pixels
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)

        xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        idx = cv2.dnn.NMSBoxes(xywh, scores.tolist(), self.conf_thres, self.iou_thres)
        idx = np.array(idx).flatten() if len(idx) else []
        return [
            Detection(Box(*map(float, boxes[i])), float(scores[i]), int(cls[i]))
            for i in idx
        ]
