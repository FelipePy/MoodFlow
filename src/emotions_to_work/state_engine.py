from __future__ import annotations

from dataclasses import dataclass

from .config import RuntimeConfig, SignalThresholds
from .types import StatePrediction, WindowFeatures


class StateEngine:
    def __init__(self, runtime: RuntimeConfig, thresholds: SignalThresholds) -> None:
        self.runtime = runtime
        self.thresholds = thresholds

    def predict(self, f: WindowFeatures) -> StatePrediction:
        if f.samples < 5 or f.face_presence_ratio < self.runtime.min_face_presence:
            return StatePrediction("neutro", 0.30, "baixa presenca facial")

        if (
            f.closed_ratio >= self.thresholds.tired_closed_ratio
            or f.blinks_per_min >= self.thresholds.tired_blinks_per_min
            or f.yawns_per_min >= self.thresholds.tired_yawns_per_min
        ):
            conf = _clamp(
                max(
                    f.closed_ratio / max(self.thresholds.tired_closed_ratio, 1e-6),
                    f.blinks_per_min / max(self.thresholds.tired_blinks_per_min, 1e-6),
                    f.yawns_per_min / max(self.thresholds.tired_yawns_per_min, 1e-6),
                ),
                0.0,
                1.0,
            )
            return StatePrediction("cansado", conf, "sinais de fadiga ocular")

        if (
            f.gaze_away_ratio >= self.thresholds.overloaded_gaze_away
            and f.head_motion >= self.thresholds.overloaded_head_motion
        ):
            conf = _clamp((f.gaze_away_ratio + 2.0 * f.head_motion) / 1.8, 0.0, 1.0)
            return StatePrediction("sobrecarregado", conf, "atencao dispersa e alta agitacao")

        if (
            f.head_motion >= self.thresholds.frustrated_head_motion
            and f.gaze_away_ratio >= self.thresholds.frustrated_gaze_away
            and f.blinks_per_min >= self.thresholds.frustrated_min_blinks_per_min
        ):
            conf = _clamp((f.head_motion * 2.5 + f.gaze_away_ratio + f.blinks_per_min / 40.0) / 2.5, 0.0, 1.0)
            return StatePrediction("frustrado", conf, "movimento elevado com interrupcao de foco")

        focused = (
            f.gaze_away_ratio <= self.thresholds.focus_max_gaze_away
            and f.head_motion <= self.thresholds.focus_max_head_motion
            and f.closed_ratio <= self.thresholds.focus_max_closed_ratio
            and self.thresholds.focus_min_blinks_per_min <= f.blinks_per_min <= self.thresholds.focus_max_blinks_per_min
        )
        if focused:
            conf = _clamp(1.0 - (f.gaze_away_ratio + f.head_motion + f.closed_ratio), 0.35, 0.95)
            return StatePrediction("focado", conf, "sinais estaveis de concentracao")

        return StatePrediction("neutro", 0.45, "estado intermediario")


@dataclass(slots=True)
class StateSmoother:
    hold_updates: int = 4
    current_state: str = "neutro"
    _candidate_state: str | None = None
    _candidate_count: int = 0

    def update(self, prediction: StatePrediction) -> str:
        if prediction.state == self.current_state:
            self._candidate_state = None
            self._candidate_count = 0
            return self.current_state

        if self._candidate_state != prediction.state:
            self._candidate_state = prediction.state
            self._candidate_count = 1
            return self.current_state

        self._candidate_count += 1
        if self._candidate_count >= self.hold_updates:
            self.current_state = prediction.state
            self._candidate_state = None
            self._candidate_count = 0

        return self.current_state


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))
