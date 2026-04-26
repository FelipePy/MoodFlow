from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from .config import SignalThresholds
from .types import FrameSignals


@dataclass(slots=True)
class _BlinkState:
    was_closed: bool = False
    closed_frames: int = 0


class FaceAnalyzer:
    def __init__(self, thresholds: SignalThresholds) -> None:
        self.thresholds = thresholds
        self._blink = _BlinkState()
        self._last_yawn_ts = 0.0
        self._mesh = _create_face_mesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self) -> None:
        self._mesh.close()

    def process(self, frame_bgr: np.ndarray, ts: float | None = None) -> FrameSignals:
        ts = time.time() if ts is None else ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)

        if not results.multi_face_landmarks:
            self._blink = _BlinkState()
            return FrameSignals(
                ts=ts,
                face_present=False,
                ear=None,
                eyes_closed=False,
                blink_event=False,
                yawn_event=False,
                head_roll=None,
                head_pitch=None,
                head_yaw=None,
                gaze_horizontal=None,
            )

        face = results.multi_face_landmarks[0]
        lm = face.landmark

        ear = (self._eye_aspect_ratio(lm, left=True) + self._eye_aspect_ratio(lm, left=False)) / 2.0
        eyes_closed = ear < self.thresholds.eye_closed_ear
        blink_event = self._update_blink(eyes_closed)

        yawn_event = self._detect_yawn(lm, ts)
        head_roll, head_pitch, head_yaw = self._head_pose(lm)
        gaze_horizontal = self._gaze_horizontal(lm)

        return FrameSignals(
            ts=ts,
            face_present=True,
            ear=ear,
            eyes_closed=eyes_closed,
            blink_event=blink_event,
            yawn_event=yawn_event,
            head_roll=head_roll,
            head_pitch=head_pitch,
            head_yaw=head_yaw,
            gaze_horizontal=gaze_horizontal,
        )

    def _update_blink(self, eyes_closed: bool) -> bool:
        if eyes_closed:
            self._blink.closed_frames += 1
            self._blink.was_closed = True
            return False

        if self._blink.was_closed:
            closed_frames = self._blink.closed_frames
            self._blink = _BlinkState()
            return 1 <= closed_frames <= 8

        return False

    def _detect_yawn(self, lm, ts: float) -> bool:
        upper_lip = _pt(lm, 13)
        lower_lip = _pt(lm, 14)
        left_mouth = _pt(lm, 78)
        right_mouth = _pt(lm, 308)

        mouth_h = np.linalg.norm(upper_lip - lower_lip)
        mouth_w = max(np.linalg.norm(left_mouth - right_mouth), 1e-6)
        mar = mouth_h / mouth_w

        cooldown_seconds = 1.5
        if mar > 0.60 and (ts - self._last_yawn_ts) > cooldown_seconds:
            self._last_yawn_ts = ts
            return True
        return False

    def _head_pose(self, lm) -> tuple[float, float, float]:
        left_eye = _pt(lm, 33)
        right_eye = _pt(lm, 263)
        eye_center = (left_eye + right_eye) / 2.0
        nose = _pt(lm, 1)
        forehead = _pt(lm, 10)
        chin = _pt(lm, 152)

        eye_dx = max(abs(right_eye[0] - left_eye[0]), 1e-6)
        face_h = max(abs(chin[1] - forehead[1]), 1e-6)

        roll = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
        pitch = (nose[1] - eye_center[1]) / face_h
        yaw = (nose[0] - eye_center[0]) / eye_dx
        return roll, pitch, yaw

    def _gaze_horizontal(self, lm) -> float:
        left_ratio = _iris_ratio(
            lm,
            iris_indices=[468, 469, 470, 471, 472],
            eye_corner_indices=(33, 133),
        )
        right_ratio = _iris_ratio(
            lm,
            iris_indices=[473, 474, 475, 476, 477],
            eye_corner_indices=(362, 263),
        )
        return (left_ratio + right_ratio) / 2.0

    def _eye_aspect_ratio(self, lm, left: bool) -> float:
        if left:
            p1, p2, p3, p4, p5, p6 = 33, 160, 158, 133, 153, 144
        else:
            p1, p2, p3, p4, p5, p6 = 362, 385, 387, 263, 373, 380

        a = np.linalg.norm(_pt(lm, p2) - _pt(lm, p6))
        b = np.linalg.norm(_pt(lm, p3) - _pt(lm, p5))
        c = max(np.linalg.norm(_pt(lm, p1) - _pt(lm, p4)), 1e-6)
        return (a + b) / (2.0 * c)


def _pt(landmarks, idx: int) -> np.ndarray:
    p = landmarks[idx]
    return np.array([p.x, p.y], dtype=np.float32)


def _iris_ratio(landmarks, iris_indices: list[int], eye_corner_indices: tuple[int, int]) -> float:
    iris_points = np.array([_pt(landmarks, idx) for idx in iris_indices])
    iris_center = iris_points.mean(axis=0)

    c1 = _pt(landmarks, eye_corner_indices[0])
    c2 = _pt(landmarks, eye_corner_indices[1])
    left_x = min(c1[0], c2[0])
    right_x = max(c1[0], c2[0])
    width = max(right_x - left_x, 1e-6)

    return ((iris_center[0] - left_x) / width) - 0.5


def _create_face_mesh(**kwargs):
    solutions = getattr(mp, "solutions", None)
    if solutions is not None:
        return solutions.face_mesh.FaceMesh(**kwargs)

    try:
        from mediapipe.python import solutions as mp_solutions  # type: ignore
    except Exception as exc:
        version = getattr(mp, "__version__", "desconhecida")
        raise RuntimeError(
            "Versao do mediapipe incompativel com este prototipo. "
            f"Versao detectada: {version}. "
            "Use: pip install 'mediapipe==0.10.14'"
        ) from exc

    return mp_solutions.face_mesh.FaceMesh(**kwargs)
