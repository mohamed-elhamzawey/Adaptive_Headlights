"""Run the adaptive headlight pipeline.

Examples
  # On any laptop, using a recorded video and the simulated LED matrix
  python -m adaptive_headlights.main --source docs/urban.mp4

  # Headless benchmark: no window, write per-frame timing to CSV
  python -m adaptive_headlights.main --source docs/urban.mp4 --headless --max-frames 300 --log results/urban.csv

  # On the Raspberry Pi with camera and MAX7219 modules
  python -m adaptive_headlights.main --source picamera --output max7219
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .detector import VehicleDetector
from .led_output import Max7219Led, SimulatedLed
from .metrics import FrameTimer
from .slot_mapping import map_to_slots

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "..", "models", "yolov7-tiny.onnx")


class PiCameraSource:
    def __init__(self, size=(640, 480)):
        from picamera2 import Picamera2

        self.cam = Picamera2()
        self.cam.configure(
            self.cam.create_preview_configuration(main={"format": "BGR888", "size": size})
        )
        self.cam.start()

    def read(self):
        return True, self.cam.capture_array()

    def release(self):
        self.cam.stop()


def open_source(src: str):
    if src == "picamera":
        return PiCameraSource()
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {src}")
    return cap


def draw_overlay(frame, detections, left_off, right_off, led_img, fps):
    h, w = frame.shape[:2]
    for x in range(1, 4):  # slot boundaries
        for half in (0, w // 2):
            xx = half + x * (w // 8)
            cv2.line(frame, (xx, 0), (xx, h), (80, 80, 80), 1)
    cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 0, 255), 2)
    for d in detections:
        b = d.box
        cv2.rectangle(frame, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"{d.label} {d.score:.2f}", (int(b.x1), int(b.y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    # LED preview in the top-left corner
    led = led_img
    lh, lw = led.shape[:2]
    frame[10 : 10 + lh, 10 : 10 + lw] = led
    cv2.putText(frame, f"{fps:.1f} FPS  off L:{sorted(left_off)} R:{sorted(right_off)}",
                (10, 30 + lh), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Adaptive headlight (glare-free high beam) demo")
    p.add_argument("--source", default="0", help="video file, camera index, or 'picamera'")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output", choices=["sim", "max7219"], default="sim")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--slots", type=int, default=4, help="slots per headlight")
    p.add_argument("--margin", type=float, default=0.0, help="extra px around each vehicle")
    p.add_argument("--center-only", action="store_true", help="original behaviour: one slot per vehicle")
    p.add_argument("--headless", action="store_true", help="no display window")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--stride", type=int, default=1, help="process every n-th frame of a video")
    p.add_argument("--log", default="", help="write per-frame timing CSV here")
    p.add_argument("--save-video", default="", help="write annotated video here")
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args(argv)


def run(args) -> dict:
    detector = VehicleDetector(args.model, args.conf, args.iou, threads=args.threads)
    sim = SimulatedLed(args.slots)
    hw = Max7219Led(args.slots) if args.output == "max7219" else None
    source = open_source(args.source)
    timer = FrameTimer()
    writer = None
    n = 0
    fps = 0.0
    try:
        while True:
            for _ in range(max(1, args.stride) - 1):  # skip frames
                source.read()
            ok, frame = source.read()
            if not ok or frame is None:
                break
            timer.start()
            dets = detector.detect(frame)
            timer.lap("detect_ms")
            left, right = map_to_slots(
                (d.box for d in dets), frame.shape[1], args.slots,
                use_full_width=not args.center_only, margin_px=args.margin,
            )
            timer.lap("mapping_ms")
            sim.update(left, right)
            if hw:
                hw.update(left, right)
            timer.lap("led_ms")
            timer.stop(frame=n, vehicles=len(dets), left_off=len(left), right_off=len(right))
            fps = 0.9 * fps + 0.1 * (1000.0 / timer.records[-1]["total_ms"]) if n else 1000.0 / timer.records[-1]["total_ms"]

            if not args.headless or args.save_video:
                vis = draw_overlay(frame, dets, left, right, sim.image, fps)
                if args.save_video:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                    writer.write(vis)
                if not args.headless:
                    cv2.imshow("Adaptive Headlights", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        source.release()
        if writer:
            writer.release()
        if hw:
            hw.close()
        if not args.headless:
            cv2.destroyAllWindows()

    timer.to_csv(args.log)
    summary = timer.summary()
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
