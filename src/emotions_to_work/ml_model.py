from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np

from .types import StatePrediction, WindowFeatures

FEATURE_COLUMNS = [
    "face_presence_ratio",
    "closed_ratio",
    "blinks_per_min",
    "yawns_per_min",
    "gaze_away_ratio",
    "head_motion",
]


@dataclass(slots=True)
class MLStateModel:
    model: object
    feature_columns: list[str]
    version: str

    @classmethod
    def load(cls, path: str) -> "MLStateModel":
        artifact = joblib.load(path)
        model = artifact["model"]
        feature_columns = artifact.get("feature_columns", FEATURE_COLUMNS)
        version = str(artifact.get("version", "desconhecida"))
        return cls(model=model, feature_columns=list(feature_columns), version=version)

    def predict(self, features: WindowFeatures) -> StatePrediction:
        x = np.array([[self._feature_value(features, col) for col in self.feature_columns]], dtype=np.float32)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(x)[0]
            idx = int(np.argmax(probs))
            label = str(self.model.classes_[idx])
            confidence = float(probs[idx])
        else:
            label = str(self.model.predict(x)[0])
            confidence = 0.50

        reason = f"modelo supervisionado v{self.version}"
        return StatePrediction(state=label, confidence=confidence, reason=reason)

    def _feature_value(self, features: WindowFeatures, col: str) -> float:
        value = getattr(features, col)
        return float(value)
