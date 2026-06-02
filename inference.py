"""Online inference layer for the trained hybrid IDS.

This file is intentionally small because it sits on the serving path:
- load artifacts produced by `app.py train`
- vectorize a single incoming event into the expected feature order
- run both anomaly detectors
- fuse their outputs into one response object for the API/dashboard
"""
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import joblib
import numpy as np


@dataclass(frozen=True)
class InferenceResult:
    # Final binary decision emitted to the API/dashboard consumer.
    is_attack: bool
    # Coarse fused risk score used by the UI. In this project it is rule-based rather
    # than probabilistic, so treat it as a ranking hint instead of a calibrated probability.
    risk_score: float
    # Reconstruction branch score: higher values mean the sample looked less benign.
    recon_mse: float
    # Boolean version of the OCSVM output.
    ocsvm_outlier: bool
    # Continuous OCSVM anomaly score. Higher values mean more anomalous after negation.
    ocsvm_score: float


class Detector:
    def __init__(self, model_dir: str):
        # `model_dir` is a self-contained bundle produced by training. Keeping inference
        # dependent on a single directory makes deployment and local demos simpler.
        self.model_dir = model_dir
        meta_path = os.path.join(model_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Missing {meta_path}. Train first: python app.py train --out-dir {model_dir}"
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.benign_label: str = self.meta["benign_label"]
        self.feature_columns: list[str] = self.meta["feature_columns"]
        self.recon_threshold: float = float(self.meta["recon_threshold"])

        self.scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
        self.ocsvm = joblib.load(os.path.join(model_dir, "ocsvm.joblib"))

        # TensorFlow is imported lazily so utility scripts that only inspect metadata do
        # not pay the import cost unless model execution is actually needed.
        import tensorflow as tf

        self.tf = tf
        self.autoencoder = tf.keras.models.load_model(os.path.join(model_dir, "autoencoder.keras"))
        self.encoder = tf.keras.Model(
            self.autoencoder.input, self.autoencoder.get_layer("latent").output
        )

    def _vectorize(self, features: Dict[str, Any]) -> np.ndarray:
        # Incoming events are dictionaries, but the models expect a fixed-order numeric
        # row. We therefore rebuild the row strictly in training feature order.
        #
        # Missing keys default to 0.0. That makes the demo resilient to partial payloads,
        # but in a production IDS you would usually validate these more aggressively.
        row = np.array([float(features.get(c, 0.0)) for c in self.feature_columns], dtype=np.float32)
        return row.reshape(1, -1)

    @staticmethod
    def _recon_mse(x: np.ndarray, x_hat: np.ndarray) -> float:
        return float(np.mean((x - x_hat) ** 2))

    def predict(self, features: Dict[str, Any]) -> InferenceResult:
        # Step 1: shape and scale the event exactly like training data.
        x = self._vectorize(features)
        xs = self.scaler.transform(x)

        # Step 2: reconstruction branch. The autoencoder tries to reproduce benign-like
        # traffic; large error suggests the event does not resemble the benign manifold.
        recon = self.autoencoder.predict(xs, verbose=0)
        mse = self._recon_mse(xs, recon)

        # Step 3: latent-space OCSVM branch. This catches samples that land in unusual
        # regions of the embedding even if reconstruction alone is ambiguous.
        z = self.encoder.predict(xs, verbose=0)
        oc_pred = int(self.ocsvm.predict(z)[0])  # +1 inlier, -1 outlier
        oc_score = float(-self.ocsvm.decision_function(z)[0])  # higher => more anomalous

        recon_flag = mse > self.recon_threshold
        oc_outlier = oc_pred == -1

        # Simple fusion:
        # - each detector contributes a binary 0/1 vote
        # - the resulting risk score is easy to explain during a demo
        # This is deliberately conservative engineering rather than a sophisticated
        # ensemble; if you want calibrated probabilities, replace this block first.
        risk = 0.5 * (1.0 if recon_flag else 0.0) + 0.5 * (1.0 if oc_outlier else 0.0)
        is_attack = (recon_flag and oc_outlier) or (risk >= 0.5 and (recon_flag or oc_outlier))

        return InferenceResult(
            is_attack=bool(is_attack),
            risk_score=float(risk),
            recon_mse=float(mse),
            ocsvm_outlier=bool(oc_outlier),
            ocsvm_score=float(oc_score),
        )

