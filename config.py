from pathlib import Path

# Root of the project (Speech Emotion Recognition/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

ARTIFACTS_DIR.mkdir(exist_ok=True)

FEATURES_PATH = ARTIFACTS_DIR / "features.npy"
LABELS_PATH = ARTIFACTS_DIR / "labels.npy"
MODEL_PATH = ARTIFACTS_DIR / "ser_model.joblib"
LABEL_ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.joblib"
