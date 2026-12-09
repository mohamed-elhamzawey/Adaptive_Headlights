"""Timing and logging so the system's performance can be measured, not guessed."""
from __future__ import annotations

import csv
import statistics
import time
from typing import List, Optional


class FrameTimer:
    """Records per-stage latency (ms) for each frame."""

    def __init__(self):
        self.records: List[dict] = []
        self._t0 = 0.0
        self._cur: dict = {}

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._last = self._t0
        self._cur = {}

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        self._cur[stage] = (now - self._last) * 1000.0
        self._last = now

    def stop(self, **extra) -> None:
        self._cur["total_ms"] = (time.perf_counter() - self._t0) * 1000.0
        self._cur.update(extra)
        self.records.append(self._cur)

    def summary(self) -> dict:
        if not self.records:
            return {}
        totals = [r["total_ms"] for r in self.records]
        out = {
            "frames": len(totals),
            "mean_total_ms": statistics.fmean(totals),
            "p95_total_ms": sorted(totals)[int(0.95 * (len(totals) - 1))],
            "mean_fps": 1000.0 / statistics.fmean(totals),
        }
        for key in self.records[0]:
            if key.endswith("_ms") and key != "total_ms":
                out[f"mean_{key}"] = statistics.fmean(r[key] for r in self.records)
        return out

    def to_csv(self, path: Optional[str]) -> None:
        if not path or not self.records:
            return
        keys = list(self.records[0].keys())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.records)
