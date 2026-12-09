# Requirements and traceability

Lightweight systems-engineering view of the prototype: what the system must do,
how it is built, and which test proves each requirement.

## 1. Use case

At night the driver uses high beam. When another vehicle is in front (oncoming or
ahead), only the part of the beam that would hit that vehicle is switched off.
The rest of the road stays lit. This is the principle behind matrix LED /
glare-free high beam systems in production cars.

## 2. Requirements

| ID | Requirement | Verified by |
|---|---|---|
| REQ-F-01 | The system shall detect cars, motorcycles, buses and trucks; other objects (people, traffic lights …) shall not switch off LED slots. | `tests/test_detector.py::test_non_vehicle_classes_are_ignored` |
| REQ-F-02 | Each detected vehicle shall switch off the LED slot(s) of the headlight that matches its horizontal position in the image. | `tests/test_slot_mapping.py::test_center_mode_maps_to_expected_slot` |
| REQ-F-03 | A vehicle that covers several slots (close or wide vehicle, or across the image centre) shall switch off every slot it covers. | `test_wide_vehicle_switches_off_every_overlapped_slot`, `test_vehicle_across_centre_line_affects_both_lamps` |
| REQ-F-04 | With no vehicle detected, all slots shall be on (full high beam). | `test_no_vehicle_all_slots_on` |
| REQ-F-05 | A configurable safety margin shall extend the dark zone around each vehicle. | `test_margin_extends_dark_zone` |
| REQ-F-06 | The software shall run without the Raspberry Pi hardware (simulated LED output, video file input) for development and testing. | `tests/test_led_output.py`, CI pipeline |
| REQ-NF-01 | End-to-end latency per frame (camera → LED) shall be measured and logged. | `adaptive_headlights/metrics.py`, `--log` option |
| REQ-NF-02 | Target: ≥ 10 FPS on Raspberry Pi 4. Status: **open** — 9 FPS measured on a 2-vCPU x86 VM; Pi 4 estimated at 2–3 FPS (see README). | Benchmark run on target hardware |
| REQ-NF-03 | Invalid inputs (boxes partly outside the image, invalid configuration) shall not crash the system. | `test_boxes_outside_frame_are_clamped`, `test_invalid_config_rejected` |

## 3. Architecture

```mermaid
flowchart LR
    CAM["Camera<br/>Pi Camera v2 / video file"] --> PRE["Pre-processing<br/>letterbox, BGR→RGB"]
    PRE --> DET["Detection<br/>YOLOv7-tiny (ONNX Runtime)"]
    DET --> POST["Post-processing<br/>decode, vehicle filter, NMS"]
    POST --> MAP["Slot mapping<br/>box → slots to switch off"]
    MAP --> SIM["Simulated LED<br/>(PC)"]
    MAP --> HW["MAX7219 LED modules<br/>SPI (Pi)"]
    DET -.-> LOG["Metrics<br/>latency / FPS CSV"]
```

| Block | File | Hardware dependent? |
|---|---|---|
| Camera input | `main.py` (`open_source`, `PiCameraSource`) | Pi camera only |
| Detection + post-processing | `detector.py` | No |
| Slot mapping | `slot_mapping.py` | No (pure logic, unit-tested) |
| LED output | `led_output.py` (`SimulatedLed`, `Max7219Led`) | MAX7219 only |
| Metrics | `metrics.py` | No |

Hardware access is kept behind small interfaces, so all logic can be tested on a
normal PC and in CI. Only the two hardware classes need the Pi.

## 4. Hardware

- Raspberry Pi 4
- Raspberry Pi Camera Board v2 (Sony IMX219)
- 2 × MAX7219 4-in-1 8×8 LED modules (one per headlight, 4 slots each)
- SPI0: DIN = GPIO10 (pin 19), CLK = GPIO11 (pin 23), CS left = GPIO8 (pin 24), CS right = GPIO7 (pin 26)

## 5. Known limitations / next steps

- Pre-trained COCO model, not trained on night-time driving images: at night,
  vehicles are often only visible as head/tail lights. Next step: fine-tune on a
  night dataset or add a light-blob detector for lamps.
- No tracking between frames: a missed detection in one frame makes the slot
  flash on. Next step: simple tracker or hold time (hysteresis) per slot.
- 8 slots in total is a coarse beam pattern compared with production matrix
  headlights (dozens to thousands of segments).
