"""Adaptive Headlights: camera-based glare-free high beam (proof of concept).

Pipeline: camera frame -> vehicle detection (YOLOv7-tiny, ONNX) ->
slot mapping -> LED matrix output (simulation or MAX7219 hardware).
"""

__version__ = "2.0.0"
