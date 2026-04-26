from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import SignalThresholds
from .types import FrameSignals, WindowFeatures


@dataclass(slots=True)
class _Sample:
    ts: float
    signal: FrameSignals


class TemporalFeatureBuffer:
    def __init__(self, window_seconds: float, thresholds: SignalThresholds) -> None:
        self.window_seconds = window_seconds
        self.thresholds = thresholds
        self._samples: deque[_Sample] = deque()

    def update(self, signal: FrameSignals) -> None:
        self._samples.append(_Sample(ts=signal.ts, signal=signal))
        self._trim(signal.ts)

    def build(self) -> WindowFeatures:
        if not self._samples:
            return WindowFeatures(
                ts=0.0,
                samples=0,
                face_presence_ratio=0.0,
                closed_ratio=0.0,
                blinks_per_min=0.0,
                yawns_per_min=0.0,
                gaze_away_ratio=0.0,
                head_motion=0.0,
            )

        samples = [s.signal for s in self._samples]
        ts_now = samples[-1].ts
        n = len(samples)

        present = [s for s in samples if s.face_present]
        present_n = len(present)
        face_presence_ratio = present_n / n if n > 0 else 0.0

        window_sec = max(samples[-1].ts - samples[0].ts, 1e-6)
        minutes = window_sec / 60.0

        closed_ratio = _ratio([1.0 if s.eyes_closed else 0.0 for s in present])
        blink_count = sum(1 for s in present if s.blink_event)
        yawn_count = sum(1 for s in present if s.yawn_event)

        blinks_per_min = blink_count / minutes
        yawns_per_min = yawn_count / minutes

        gaze_away_ratio = _ratio(
            [
                1.0 if (s.gaze_horizontal is not None and abs(s.gaze_horizontal) > self.thresholds.gaze_away_abs) else 0.0
                for s in present
            ]
        )

        head_yaw = np.array([s.head_yaw for s in present if s.head_yaw is not None], dtype=np.float32)
        if len(head_yaw) > 2:
            diffs = np.diff(head_yaw)
            head_motion = float(np.std(diffs))
        else:
            head_motion = 0.0

        return WindowFeatures(
            ts=ts_now,
            samples=n,
            face_presence_ratio=face_presence_ratio,
            closed_ratio=closed_ratio,
            blinks_per_min=blinks_per_min,
            yawns_per_min=yawns_per_min,
            gaze_away_ratio=gaze_away_ratio,
            head_motion=head_motion,
        )

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0].ts < cutoff:
            self._samples.popleft()


def _ratio(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / max(len(values), 1))
