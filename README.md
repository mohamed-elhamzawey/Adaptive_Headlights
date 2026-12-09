# Adaptive Headlights – Camera-Based Glare-Free High Beam 💡

![tests](../../actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Platform](https://img.shields.io/badge/platform-Raspberry%20Pi%204%20%7C%20PC-lightgrey)

A low-cost proof of concept of a **matrix LED headlight** (glare-free high beam),
built as a B.Sc. Mechatronics team project. A camera detects vehicles in real time,
and the LED slots that would dazzle those drivers are switched off. The rest of
the road stays lit with high beam.

<p align="center">
  <img src="docs/Adaptive_led_matrix.png" width="45%" alt="Concept">
  <img src="docs/close_slots.png" width="45%" alt="Slots switched off for detected vehicles">
</p>

> **Team project.** Originally developed with **Omnia Sherief**
> ([original repository](https://github.com/Omniasherief/Adaptive_Headlights)).
> In the team I was responsible for **software and systems engineering**.
> This fork continues the work with the refactoring, fixes and tests listed below.

---

## How it works

```mermaid
flowchart LR
    CAM["Camera"] --> DET["YOLOv7-tiny<br/>(ONNX Runtime)"]
    DET --> FIL["Vehicle filter + NMS"]
    FIL --> MAP["Slot mapping"]
    MAP --> LED["2 × MAX7219 LED modules<br/>(or simulation on PC)"]
```

1. **Camera** – Raspberry Pi Camera v2 (or any video file / webcam on a PC).
2. **Detection** – YOLOv7-tiny, pre-trained on COCO, exported to ONNX.
3. **Filtering** – only cars, motorcycles, buses and trucks are kept.
4. **Slot mapping** – the image is split into left/right halves with 4 slots each;
   every slot a vehicle covers is switched off.
5. **Output** – two MAX7219 LED modules over SPI, or a simulated matrix on screen.

Requirements, architecture and the test traceability matrix are in
[`docs/requirements.md`](docs/requirements.md).

## What's new in this version (v2)

| Area | Original prototype | This version |
|---|---|---|
| ONNX inference | Raw network outputs read as scores (see [problems log](docs/problems_solutions.md)) | Correct YOLOv7 decode (sigmoid, grid, anchors) → ONNX model works without PyTorch |
| Vehicle filter | Phase 2 code reacted to all 80 COCO classes (people, traffic lights …) | Only vehicle classes switch off slots |
| Slot mapping | One slot per vehicle, from box centre | All slots the vehicle covers + optional safety margin; original mode kept as `--center-only` |
| Structure | Three phases in one file, commented out | Package with separate modules for detection, mapping, LED output, metrics |
| Hardware | Code only ran on the Pi, hard-coded paths | Same code runs on a PC (simulated LEDs) and on the Pi (`--output max7219`) |
| Testing | Manual | 20 unit tests linked to requirements, GitHub Actions CI |
| Performance | Not measured | Per-frame latency and FPS logged to CSV (`--log`) |
| SPI traffic | LEDs redrawn every frame | Redrawn only when the slot pattern changes |

## Quick start (any PC)

```bash
git clone <this-repo-url>
cd Adaptive_Headlights
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Run on a video with the simulated LED matrix (press q to quit)
python -m adaptive_headlights.main --source path/to/night_drive.mp4

# Run the tests
pytest -v
```

## On the Raspberry Pi

```bash
pip install -r requirements.txt picamera2 luma.led_matrix
python -m adaptive_headlights.main --source picamera --output max7219 --headless --log pi_run.csv
```

Wiring (SPI0): DIN → GPIO10 (pin 19), CLK → GPIO11 (pin 23),
CS left → GPIO8 (pin 24), CS right → GPIO7 (pin 26).
Full hardware setup and SPI debugging: see the [original project README](https://github.com/Omniasherief/Adaptive_Headlights#hardware-setup).

## Useful options

| Option | Meaning |
|---|---|
| `--source` | video file, webcam index (`0`) or `picamera` |
| `--output sim / max7219` | simulated LEDs or real modules |
| `--conf`, `--iou` | detection and NMS thresholds |
| `--margin 20` | darken 20 px extra around each vehicle |
| `--center-only` | original behaviour (one slot per vehicle) |
| `--log file.csv` | per-frame timing: detection, mapping, LED update, total |
| `--save-video out.mp4` | write the annotated video |

## Results

Measured with `--log` on the three demo videos (every 5th frame, ONNX Runtime, CPU only, 640×640 input).

| Video | Frames | Mean latency | p95 latency | FPS | Detection share of time |
|---|---|---|---|---|---|
| Urban | 50 | 110.6 ms | 146.0 ms | 9.0 | 99.9 % |
| Highway | 36 | 112.1 ms | 138.8 ms | 8.9 | 99.9 % |
| Countryside | 50 | 110.9 ms | 124.3 ms | 9.0 | 99.9 % |

*Measured platform: 2-vCPU Intel Xeon @ 2.3 GHz (cloud VM), Python 3.13, ONNX Runtime 1.29.*
Slot mapping takes ≈ 0.02 ms and the LED update ≈ 0.1 ms per frame, so the neural network is the only real bottleneck.

**Raspberry Pi 4 – estimate, not yet measured:** the Pi 4's Cortex-A72 CPU is typically
3–5× slower than this VM for CNN inference, which suggests **≈ 350–550 ms per frame (≈ 2–3 FPS)** at 640 px.
That would miss target REQ-NF-02 (≥ 10 FPS). Planned measures: 320 px input, INT8 quantisation,
or a Coral/Hailo accelerator. To measure on the Pi:

```bash
python -m adaptive_headlights.main --source picamera --output max7219 --headless --max-frames 300 --log pi4.csv
```

Unit tests: **20 / 20 passing** (`pytest -v`), run automatically on every push.

## Project structure

```
adaptive_headlights/
├── detector.py       # ONNX inference, YOLOv7 decode, vehicle filter, NMS
├── slot_mapping.py   # bounding boxes → LED slots to switch off (pure logic)
├── led_output.py     # simulated matrix + MAX7219 driver behind one interface
├── metrics.py        # latency / FPS logging
└── main.py           # command-line entry point
tests/                # pytest unit tests (run in CI)
docs/                 # requirements, architecture, problems log, demo videos
src/, Test/, scripts/ # original phase 0–2 prototype code (unchanged)
models/               # yolov7-tiny.onnx / .pt
```

## Limitations and next steps

- The COCO model is not trained on night images; at night vehicles often appear
  only as lights. Next: fine-tune on a night driving dataset.
- No tracking yet, so a single missed detection makes a slot flash on.
  Next: tracking or a hold time per slot.
- 8 slots is coarse compared with production matrix headlights.

## Credits and license

Original project and hardware work: Omnia Sherief and team.
YOLOv7: [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7).
MIT License – see [LICENSE](LICENSE).
