import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib

from .config import DATASET_DIR, FEATURES_PATH, LABELS_PATH, LABEL_ENCODER_PATH
from .features import extract_features


AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")  # mp3 if needed


def list_audio_files(dataset_dir: Path) -> List[Tuple[str, str]]:
    """
    Walk through dataset_dir and collect (file_path, emotion_label) pairs.

    Expects structure:
        dataset/
            angry/
                x.wav
            happy/
                y.wav
            ...

    Returns:
        List of (file_path, label)
    """
    samples = []
    for label_name in sorted(os.listdir(dataset_dir)):
        label_path = dataset_dir / label_name
        if not label_path.is_dir():
            continue

        for fname in os.listdir(label_path):
            if fname.lower().endswith(AUDIO_EXTENSIONS):
                fpath = label_path / fname
                samples.append((str(fpath), label_name))

    return samples


def build_feature_dataset():
    print(f"Using dataset directory: {DATASET_DIR}")

    samples = list_audio_files(DATASET_DIR)
    if not samples:
        raise RuntimeError(
            f"No audio files found in {DATASET_DIR}. "
            "Check your dataset structure and extensions."
        )

    X = []
    y = []

    for idx, (file_path, label) in enumerate(samples, start=1):
        try:
            feats = extract_features(file_path)
            X.append(feats)
            y.append(label)
            if idx % 20 == 0:
                print(f"Processed {idx} files...")
        except Exception as e:
            print(f"Failed to process {file_path}: {e}")

    X = np.array(X)
    y = np.array(y)

    print(f"Feature matrix shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    np.save(FEATURES_PATH, X)
    np.save(LABELS_PATH, y_encoded)
    joblib.dump(le, LABEL_ENCODER_PATH)

    print(f"Saved features to: {FEATURES_PATH}")
    print(f"Saved labels to: {LABELS_PATH}")
    print(f"Saved label encoder to: {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    build_feature_dataset()
