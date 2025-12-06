"""RQ3 pipeline: rating modeling via multiclass classification."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocess import (
    DEFAULT_DATASET_SLUG,
    DEFAULT_FILE_PATH,
    load_raw_dataset,
    preprocess_dataframe,
    save_splits,
    time_aware_split,
)

NUMERICAL_FEATURES = [
    "Booking Value",
    "hour_of_day",
    "day_of_week",
    "is_peak_hour",
    "Ride Distance",
]
CATEGORICAL_FEATURES = ["Vehicle Type"]
TARGET_COL = "Customer Rating"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RQ3 customer rating modeling experiments."
    )
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_DATASET_SLUG,
        help="Kaggle dataset slug passed to kagglehub.load_dataset",
    )
    parser.add_argument(
        "--file-path",
        default=DEFAULT_FILE_PATH,
        help="File path within the Kaggle dataset to load",
    )
    parser.add_argument(
        "--location-threshold",
        type=float,
        default=0.005,
        help="Frequency threshold for encoding pickup/drop locations",
    )
    parser.add_argument(
        "--train-end",
        default="2024-08-31",
        help="Inclusive date for the training split (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--val-end",
        default="2024-10-31",
        help="Inclusive date for the validation split (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional directory to write processed train/val/test CSV files",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        help="If provided, load precomputed train/val/test CSVs from this directory instead of downloading via Kaggle.",
    )
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=Path("reports") / "rq3_feature_importance.png",
        help="Destination for the RandomForest feature importance plot",
    )
    return parser.parse_args()


def load_splits_from_disk(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def _read(split: str) -> pd.DataFrame:
        csv_path = path / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing expected split file: {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["Date", "Datetime"])
        if "Time" in df.columns:
            df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.time
        return df

    print(f"Loading precomputed splits from '{path}' ...")
    return _read("train"), _read("val"), _read("test")


def prepare_target(df: pd.DataFrame) -> pd.Series:
    y = df[TARGET_COL]
    mask = y.notnull()
    dropped = (~mask).sum()
    if dropped:
        print(f"Dropped {dropped} rows with NaN '{TARGET_COL}'.")
    y = y[mask].round().astype(int)
    return y


def align_features(df: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    return X.loc[index]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    labels = np.sort(y_test.unique())
    for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        preds = pipeline.predict(X)
        acc = accuracy_score(y, preds)
        cm = confusion_matrix(y, preds, labels=labels)
        metrics[split_name] = {"accuracy": acc}
        print(
            f"\n{name} ({split_name}): accuracy={acc:.4f}\nConfusion matrix:\n{cm}"
        )
    return metrics


def summarize_results(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print("\nSummary (Validation/Test accuracy):")
    for name, split_metrics in results.items():
        print(
            f"- {name}: {split_metrics['val']['accuracy']:.4f} / {split_metrics['test']['accuracy']:.4f}"
        )


def plot_feature_importance(
    feature_names: np.ndarray,
    importances: np.ndarray,
    plot_path: Path,
    top_n: int = 10,
) -> None:
    order = np.argsort(importances)[::-1][:top_n]
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.barh(
        range(len(order)),
        importances[order][::-1],
        color="tab:blue",
    )
    plt.yticks(range(len(order)), feature_names[order][::-1])
    plt.xlabel("Importance")
    plt.title("RandomForest Top Feature Importances (RQ3)")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved feature-importance chart to '{plot_path}'.")


def main() -> None:
    args = parse_args()
    if args.splits_dir:
        df_train, df_val, df_test = load_splits_from_disk(args.splits_dir)
    else:
        df_raw = load_raw_dataset(args.dataset_slug, args.file_path)
        processed_df, _ = preprocess_dataframe(df_raw, args.location_threshold)
        df_train, df_val, df_test = time_aware_split(
            processed_df, args.train_end, args.val_end
        )
        if args.output_dir:
            save_splits(df_train, df_val, df_test, args.output_dir)

    y_train = prepare_target(df_train)
    y_val = prepare_target(df_val)
    y_test = prepare_target(df_test)

    X_train = align_features(df_train, y_train.index)
    X_val = align_features(df_val, y_val.index)
    X_test = align_features(df_test, y_test.index)

    preprocessor = build_preprocessor()

    baseline = DummyClassifier(strategy="most_frequent")
    logistic = LogisticRegression(
        random_state=42, solver="saga", max_iter=1000
    )
    decision_tree = DecisionTreeClassifier(random_state=42)
    random_forest = RandomForestClassifier(
        random_state=42, n_estimators=500, min_samples_leaf=20
    )
    models = {
        "Majority Baseline": baseline,
        "Logistic Regression": logistic,
        "Decision Tree": decision_tree,
        "Random Forest": random_forest,
    }

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        metrics = evaluate_model(
            name,
            pipeline,
            X_val,
            y_val,
            X_test,
            y_test,
        )
        results[name] = metrics

    summarize_results(results)

    rf_pipeline = trained_pipelines["Random Forest"]
    feature_names = rf_pipeline.named_steps["prep"].get_feature_names_out()
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    plot_feature_importance(feature_names, importances, args.feature_path)


if __name__ == "__main__":
    main()
