from functools import lru_cache
from typing import Dict

import numpy as np
import joblib

from .config import MODEL_PATH, LABEL_ENCODER_PATH
from .features import extract_features


@lru_cache(maxsize=1)
def load_model_and_encoder():
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, label_encoder


def predict_emotion(file_path: str) -> Dict:
    """
    Predict emotion for a single audio file.

    Returns:
        {
            "pred_label": str,
            "pred_proba": float,
            "proba_per_class": dict(label -> prob)
        }
    """
    model, label_encoder = load_model_and_encoder()

    feats = extract_features(file_path)
    feats = feats.reshape(1, -1)

    proba = model.predict_proba(feats)[0]
    pred_idx = np.argmax(proba)
    pred_label = label_encoder.inverse_transform([pred_idx])[0]

    classes = label_encoder.inverse_transform(np.arange(len(proba)))
    proba_per_class = {
        label: float(p) for label, p in zip(classes, proba)
    }

    return {
        "pred_label": pred_label,
        "pred_proba": float(proba[pred_idx]),
        "proba_per_class": proba_per_class
    }
