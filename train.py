import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

from .config import FEATURES_PATH, LABELS_PATH, MODEL_PATH
from .data_prep import build_feature_dataset


def load_or_build_features():
    if FEATURES_PATH.exists() and LABELS_PATH.exists():
        print("Loading existing features and labels...")
        X = np.load(FEATURES_PATH)
        y = np.load(LABELS_PATH)
    else:
        print("Features not found. Building feature dataset...")
        build_feature_dataset()
        X = np.load(FEATURES_PATH)
        y = np.load(LABELS_PATH)
    return X, y


def train_model():
    X, y = load_or_build_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Train set size:", X_train.shape[0])
    print("Test set size:", X_test.shape[0])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(probability=True))
    ])

    param_grid = {
        "clf__C": [1, 10, 100],
        "clf__kernel": ["rbf"],
        "clf__gamma": ["scale", 0.01, 0.001],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=2
    )

    print("Starting GridSearchCV...")
    grid.fit(X_train, y_train)

    print("Best parameters:", grid.best_params_)
    print("Best CV accuracy:", grid.best_score_)

    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)
    print("\nTest classification report:")
    print(classification_report(y_test, y_pred))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
