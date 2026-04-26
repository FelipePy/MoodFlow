from dataclasses import dataclass


@dataclass(slots=True)
class FrameSignals:
    ts: float
    face_present: bool
    ear: float | None
    eyes_closed: bool
    blink_event: bool
    yawn_event: bool
    head_roll: float | None
    head_pitch: float | None
    head_yaw: float | None
    gaze_horizontal: float | None


@dataclass(slots=True)
class WindowFeatures:
    ts: float
    samples: int
    face_presence_ratio: float
    closed_ratio: float
    blinks_per_min: float
    yawns_per_min: float
    gaze_away_ratio: float
    head_motion: float


@dataclass(slots=True)
class StatePrediction:
    state: str
    confidence: float
    reason: str
