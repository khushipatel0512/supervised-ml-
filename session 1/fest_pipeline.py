"""Modular ML pipeline for college-fest attendance prediction (no scikit-learn)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


class ThresholdModel:
    """Single-feature threshold classifier learned from data."""

    def __init__(self, n_thresholds=100):
        self.n_thresholds = n_thresholds
        self.threshold_ = None
        self.direction_ = None
        self.train_accuracy_ = None

    def fit(self, X, y):
        """Learn the optimal threshold and inequality direction on 1D feature X."""
        X_arr = np.asarray(X, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()

        thresholds = np.linspace(X_arr.min(), X_arr.max(), self.n_thresholds)
        best_acc = -1.0
        best_threshold = None
        best_direction = None

        for t in thresholds:
            for direction in ("<=", ">="):
                preds = (X_arr <= t).astype(int) if direction == "<=" else (X_arr >= t).astype(int)
                acc = float(np.mean(preds == y_arr))
                if acc > best_acc:
                    best_acc = acc
                    best_threshold = float(t)
                    best_direction = direction

        self.threshold_ = best_threshold
        self.direction_ = best_direction
        self.train_accuracy_ = best_acc
        return self

    def predict(self, X):
        """Predict binary labels for 1D feature array X."""
        if self.threshold_ is None or self.direction_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=float).ravel()
        if self.direction_ == "<=":
            return (X_arr <= self.threshold_).astype(int)
        return (X_arr >= self.threshold_).astype(int)


def load_data(csv_path="fest_registrations.csv"):
    """Load the fest registrations dataset from CSV."""
    path = Path(csv_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return pd.read_csv(path)


def preprocess(df, train_size=210):
    """Split dataset into sequential training and test sets."""
    train_df = df.iloc[:train_size].reset_index(drop=True)
    test_df = df.iloc[train_size:].reset_index(drop=True)
    return train_df, test_df


def train(train_df, feature_cols=("hostel_distance_km", "reg_days_before"), target_col="attended"):
    """Train one ThresholdModel per candidate feature column."""
    y_train = train_df[target_col].to_numpy()
    models = {}
    for col in feature_cols:
        model = ThresholdModel(n_thresholds=100)
        model.fit(train_df[col].to_numpy(), y_train)
        models[col] = model
    return models


def evaluate(models, test_df, target_col="attended"):
    """Evaluate all trained models on test_df and return the best model."""
    y_test = test_df[target_col].to_numpy()
    metrics = {}
    best_feature = None
    best_acc = -1.0

    for col, model in models.items():
        preds = model.predict(test_df[col].to_numpy())
        acc = float(np.mean(preds == y_test))
        metrics[col] = acc
        if acc > best_acc:
            best_acc = acc
            best_feature = col

    return best_feature, models[best_feature], metrics


def save_model(feature_name, model, test_accuracy, output_path="fest_model.json"):
    """Serialize the best learned threshold model to JSON."""
    path = Path(output_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    payload = {
        "feature": feature_name,
        "threshold": model.threshold_,
        "direction": model.direction_,
        "train_accuracy": model.train_accuracy_,
        "test_accuracy": test_accuracy,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def main():
    df = load_data()
    train_df, test_df = preprocess(df, train_size=210)
    models = train(train_df)
    best_feature, best_model, metrics = evaluate(models, test_df)

    print("Evaluation results on test set (last 90 rows):")
    for col, acc in metrics.items():
        m = models[col]
        print(f"  - {col}: rule '{col} {m.direction_} {m.threshold_:.2f}' | test accuracy = {acc:.4f}")

    saved_path = save_model(best_feature, best_model, metrics[best_feature])
    print(f"\nBest model ({best_feature}) saved to {saved_path.name}")


if __name__ == "__main__":
    main()
