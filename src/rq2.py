"""RQ2 pipeline: cancellation prediction via logistic regression, decision tree, and Naive Bayes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from preprocess import (
    DEFAULT_DATASET_SLUG,
    DEFAULT_FILE_PATH,
    load_raw_dataset,
    preprocess_dataframe,
    save_splits,
    time_aware_split,
)

TARGET_MAP = {
    "Completed": 1,
    "Cancelled by Customer": 0,
    "Cancelled by Driver": 0,
    "No Driver Found": 0,
    "Incomplete": 0,
}

NUM_FEATURES = ["Ride Distance", "hour_of_day", "day_of_week", "is_peak_hour"]
CATEGORICAL_FEATURES = ["Pickup Location", "Drop Location", "Vehicle Type"]
STRATIFIED_COLUMNS = ["hour_of_day", "Vehicle Type"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RQ2 cancellation prediction experiments."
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
        "--roc-path",
        type=Path,
        default=Path("reports") / "rq2_roc.png",
        help="Destination for the ROC curve figure",
    )
    parser.add_argument(
        "--pr-path",
        type=Path,
        default=Path("reports") / "rq2_pr.png",
        help="Destination for the Precision-Recall curve figure",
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


def apply_target_mapping(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["target"] = df["Booking Status"].map(TARGET_MAP)
    before = len(df)
    df = df.dropna(subset=["target"])
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} rows with unmapped Booking Status values.")
    df["target"] = df["target"].astype(int)
    return df


def prepare_features(
    df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_train = df_train[NUM_FEATURES + CATEGORICAL_FEATURES].copy()
    y_train = df_train["target"].copy()
    X_val = df_val[NUM_FEATURES + CATEGORICAL_FEATURES].copy()
    y_val = df_val["target"].copy()
    X_test = df_test[NUM_FEATURES + CATEGORICAL_FEATURES].copy()
    y_test = df_test["target"].copy()
    return X_train, y_train, X_val, y_val, X_test, y_test


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_predictions(
    y_true: pd.Series,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_pred = (y_scores >= threshold).astype(int)
    metrics = {
        "ROC_AUC": roc_auc_score(y_true, y_scores),
        "PR_AUC": average_precision_score(y_true, y_scores),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }
    return metrics


def find_threshold_for_precision(
    y_true: pd.Series, y_scores: np.ndarray, target_precision: float = 0.6
) -> Tuple[float, float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    thresholds = np.append(thresholds, 1.0)  # ensure equal length
    for p, r, t in zip(precision, recall, thresholds):
        if p >= target_precision:
            return float(t), float(p), float(r)
    return float(thresholds[-1]), float(precision[-1]), float(recall[-1])


def plot_curves(
    curves: Dict[str, Dict[str, np.ndarray]],
    plot_path: Path,
    curve_type: str,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    for name, data in curves.items():
        if curve_type == "roc":
            plt.plot(
                data["fpr"],
                data["tpr"],
                label=f"{name} (AUC={data['auc']:.3f})",
            )
        else:
            plt.plot(
                data["recall"],
                data["precision"],
                label=f"{name} (AP={data['ap']:.3f})",
            )
    if curve_type == "roc":
        plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves")
    else:
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved {curve_type.upper()} curves to '{plot_path}'.")


def stratified_diagnostics(
    df: pd.DataFrame,
    y_true: pd.Series,
    y_scores: np.ndarray,
    model_name: str,
    threshold: float = 0.5,
) -> None:
    y_pred = (y_scores >= threshold).astype(int)
    diagnostics = df[STRATIFIED_COLUMNS].copy()
    diagnostics["y_true"] = y_true.values
    diagnostics["y_pred"] = y_pred
    diagnostics["score"] = y_scores
    print(f"\n{model_name} stratified metrics (threshold={threshold:.2f}):")
    for col in STRATIFIED_COLUMNS:
        grouped = diagnostics.groupby(col)
        for value, subset in grouped:
            if subset["y_true"].sum() == 0:
                continue
            precision = precision_score(
                subset["y_true"], subset["y_pred"], zero_division=0
            )
            recall = recall_score(subset["y_true"], subset["y_pred"], zero_division=0)
            support = len(subset)
            print(
                f"  {col}={value}: support={support:5d}, precision={precision:.3f}, recall={recall:.3f}"
            )


def summarize_results(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print("\nSummary (Validation/Test):")
    for name, split_metrics in results.items():
        val = split_metrics["val"]
        test = split_metrics["test"]
        print(
            f"- {name}: "
            f"ROC-AUC {val['ROC_AUC']:.3f}/{test['ROC_AUC']:.3f}, "
            f"PR-AUC {val['PR_AUC']:.3f}/{test['PR_AUC']:.3f}, "
            f"Precision {val['Precision']:.3f}/{test['Precision']:.3f}, "
            f"Recall {val['Recall']:.3f}/{test['Recall']:.3f}, "
            f"F1 {val['F1']:.3f}/{test['F1']:.3f}"
        )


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

    df_train = apply_target_mapping(df_train)
    df_val = apply_target_mapping(df_val)
    df_test = apply_target_mapping(df_test)

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_features(
        df_train, df_val, df_test
    )
    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42, class_weight="balanced", min_samples_leaf=10
        ),
        "Naive Bayes": GaussianNB(),
    }
    baseline = DummyClassifier(strategy="most_frequent")

    model_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    roc_curves: Dict[str, Dict[str, np.ndarray]] = {}
    pr_curves: Dict[str, Dict[str, np.ndarray]] = {}

    def build_pipeline(name: str, estimator) -> Pipeline:
        steps: List[Tuple[str, object]] = [("prep", preprocessor)]
        if name == "Naive Bayes":
            steps.append(
                (
                    "to_dense",
                    FunctionTransformer(lambda x: x.toarray(), accept_sparse=True),
                )
            )
        steps.append(("clf", estimator))
        return Pipeline(steps)

    for name, estimator in [("Majority Baseline", baseline), *models.items()]:
        pipe = build_pipeline(name, estimator)
        pipe.fit(X_train, y_train)
        for split_name, X, y in [
            ("val", X_val, y_val),
            ("test", X_test, y_test),
        ]:
            y_scores = pipe.predict_proba(X)[:, 1]
            metrics = evaluate_predictions(y, y_scores)
            model_results.setdefault(name, {})[split_name] = metrics
            if split_name == "test":
                roc = roc_curve(y, y_scores)
                pr = precision_recall_curve(y, y_scores)
                roc_curves[name] = {
                    "fpr": roc[0],
                    "tpr": roc[1],
                    "auc": metrics["ROC_AUC"],
                }
                pr_curves[name] = {
                    "recall": pr[0],
                    "precision": pr[1],
                    "ap": metrics["PR_AUC"],
                }
                threshold, precision, recall = find_threshold_for_precision(
                    y, y_scores, target_precision=0.6
                )
                print(
                    f"{name} threshold for >=60% precision on test: "
                    f"threshold={threshold:.3f}, precision={precision:.3f}, recall={recall:.3f}"
                )
                if name == "Decision Tree":
                    stratified_diagnostics(df_test, y, y_scores, name, threshold=0.5)

    summarize_results(model_results)
    plot_curves(roc_curves, args.roc_path, "roc")
    plot_curves(pr_curves, args.pr_path, "pr")


if __name__ == "__main__":
    main()
