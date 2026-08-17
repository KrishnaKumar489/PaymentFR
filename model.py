"""
model.py
========
Inference loader for the trained fraud detection artifacts produced by
train_model.py:

  models/fraud_model.joblib    LightGBM booster + feature names + threshold
  models/anomaly_model.joblib  Isolation Forest + raw-score normalization bounds
  models/metadata.json         training metrics / params

Loads once at FastAPI startup; score() turns a pipeline feature vector into
0-100 fraudScore and 0-100 anomalyScore. If artifacts are missing the loader
returns None and the API simply reports modelAvailable=false (graceful).
"""

import json
import os

import joblib
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _score01(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


class FraudScorer:
    def __init__(self, fraud_bundle, anomaly_bundle, metadata):
        self.booster = fraud_bundle["booster"]
        self.feature_names = list(fraud_bundle["feature_names"])
        self.best_iteration = int(fraud_bundle["best_iteration"])
        self.threshold = float(fraud_bundle["threshold"])
        self.anomaly_model = anomaly_bundle["model"]
        self.anomaly_min = float(anomaly_bundle["raw_min"])
        self.anomaly_max = float(anomaly_bundle["raw_max"])
        self.metadata = metadata

    @classmethod
    def load(cls, models_dir: str = MODELS_DIR) -> "FraudScorer | None":
        try:
            fraud_bundle = joblib.load(os.path.join(models_dir, "fraud_model.joblib"))
            anomaly_bundle = joblib.load(os.path.join(models_dir, "anomaly_model.joblib"))
            with open(os.path.join(models_dir, "metadata.json")) as f:
                metadata = json.load(f)
            return cls(fraud_bundle, anomaly_bundle, metadata)
        except Exception:
            return None

    def predict_vector(self, feature_vector, feature_names=None) -> dict:
        """Scores one pipeline feature vector.

        feature_names must match the model's trained order; if the caller
        provides a differently-ordered list, the vector is realigned.
        """
        vector = feature_vector
        if feature_names is not None and list(feature_names) != self.feature_names:
            index = {n: i for i, n in enumerate(feature_names)}
            vector = [feature_vector[index[n]] for n in self.feature_names]

        X = np.asarray([list(vector)], dtype=np.float32)

        prob = float(self.booster.predict(X, num_iteration=self.best_iteration)[0])
        fraud_score = round(prob * 100.0, 2)

        raw = float(self.anomaly_model.decision_function(X)[0])
        anomaly_score = round(_score01(raw, self.anomaly_min, self.anomaly_max) * 100.0, 2)

        return {
            "modelAvailable": True,
            "fraudScore": fraud_score,
            "fraudProbability": round(prob, 5),
            "anomalyScore": anomaly_score,
            "anomalyRaw": round(raw, 5),
            "modelThreshold": self.threshold,
            "isFraudPrediction": bool(prob >= self.threshold),
        }

    def unavailable(self) -> dict:
        return {
            "modelAvailable": False,
            "fraudScore": None,
            "fraudProbability": None,
            "anomalyScore": None,
            "anomalyRaw": None,
            "modelThreshold": None,
            "isFraudPrediction": None,
        }
