from dataclasses import dataclass


@dataclass(slots=True)
class RuntimeConfig:
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    ui_width: int | None = None
    ui_height: int | None = None
    window_seconds: float = 30.0
    infer_interval_seconds: float = 0.5
    min_face_presence: float = 0.40
    beep_on_change: bool = True
    model_path: str | None = None
    use_ml: bool = False
    ml_min_confidence: float = 0.45


@dataclass(slots=True)
class SignalThresholds:
    eye_closed_ear: float = 0.22
    gaze_away_abs: float = 0.22

    tired_closed_ratio: float = 0.30
    tired_blinks_per_min: float = 32.0
    tired_yawns_per_min: float = 6.0

    focus_max_gaze_away: float = 0.22
    focus_max_head_motion: float = 0.17
    focus_max_closed_ratio: float = 0.18
    focus_min_blinks_per_min: float = 6.0
    focus_max_blinks_per_min: float = 25.0

    overloaded_gaze_away: float = 0.55
    overloaded_head_motion: float = 0.23

    frustrated_head_motion: float = 0.20
    frustrated_gaze_away: float = 0.35
    frustrated_min_blinks_per_min: float = 18.0
