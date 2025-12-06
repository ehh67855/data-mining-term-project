"""RQ1 pipeline: train tree-based and MLP regressors for Avg CTAT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from preprocess import (
    DEFAULT_DATASET_SLUG,
    DEFAULT_FILE_PATH,
    load_raw_dataset,
    preprocess_dataframe,
    save_splits,
    time_aware_split,
)

TARGET_COL = "Avg CTAT"
NUMERICAL_FEATURES = [
    "Ride Distance",
    "Booking Value",
    "hour_of_day",
    "day_of_week",
    "is_peak_hour",
]
CATEGORICAL_FEATURES = ["Pickup Location", "Drop Location", "Vehicle Type"]
STRATIFIED_COLUMNS = ["hour_of_day", "Vehicle Type"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RQ1 regression experiments for Avg CTAT prediction."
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
        "--plot-path",
        type=Path,
        default=Path("reports") / "rq1_feature_importance.png",
        help="Destination for the RandomForest feature-importance bar chart",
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


def prepare_feature_matrix(
    df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    print("\nPreparing data for RandomForest regression ...")
    y_train = df_train[TARGET_COL].copy()
    y_val = df_val[TARGET_COL].copy()
    y_test = df_test[TARGET_COL].copy()

    def _numerical_slice(df: pd.DataFrame) -> pd.DataFrame:
        df_slice = df[NUMERICAL_FEATURES].copy()
        if "is_peak_hour" in df_slice:
            df_slice["is_peak_hour"] = df_slice["is_peak_hour"].astype(int)
        return df_slice

    X_train = _numerical_slice(df_train)
    X_val = _numerical_slice(df_val)
    X_test = _numerical_slice(df_test)
    print("Numerical features copied to X matrices.")

    X_train_cat = pd.get_dummies(
        df_train[CATEGORICAL_FEATURES],
        prefix=CATEGORICAL_FEATURES,
        dtype=int,
    )
    X_val_cat = pd.get_dummies(
        df_val[CATEGORICAL_FEATURES],
        prefix=CATEGORICAL_FEATURES,
        dtype=int,
    )
    X_test_cat = pd.get_dummies(
        df_test[CATEGORICAL_FEATURES],
        prefix=CATEGORICAL_FEATURES,
        dtype=int,
    )
    print("Applied one-hot encoding to categorical features.")

    X_train = pd.concat([X_train, X_train_cat], axis=1)
    X_val = pd.concat([X_val, X_val_cat], axis=1).reindex(
        columns=X_train.columns, fill_value=0
    )
    X_test = pd.concat([X_test, X_test_cat], axis=1).reindex(
        columns=X_train.columns, fill_value=0
    )

    print(f"Shape of X_train: {X_train.shape}")
    print(f"Shape of X_val: {X_val.shape}")
    print(f"Shape of X_test: {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> Dict[str, float]:
    mae = mean_absolute_error(y_true, predictions)
    mse = mean_squared_error(y_true, predictions)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, predictions)
    numerator = np.sum((y_true - predictions) ** 2)
    denominator = np.sum((y_true - y_true.mean()) ** 2)
    rse = numerator / denominator if denominator else np.nan
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "RSE": rse}


def print_metrics(split_name: str, metrics: Dict[str, float]) -> None:
    print(
        f"\n{split_name} Metrics:\n"
        f"  Mean Absolute Error (MAE): {metrics['MAE']:.4f}\n"
        f"  Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f}\n"
        f"  R-squared (R2): {metrics['R2']:.4f}\n"
        f"  Relative Squared Error (RSE): {metrics['RSE']:.4f}"
    )


def evaluate_model(
    model, X: pd.DataFrame, y: pd.Series, split_name: str, return_predictions: bool = False
) -> Dict[str, float] | Tuple[Dict[str, float], np.ndarray]:
    predictions = model.predict(X)
    metrics = compute_regression_metrics(y, predictions)
    print_metrics(split_name, metrics)
    if return_predictions:
        return metrics, predictions
    return metrics


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    print("\nTraining RandomForestRegressor ...")
    model = RandomForestRegressor(random_state=42, n_estimators=500, n_jobs=-1)
    model.fit(X_train, y_train)
    print("RandomForest training complete.")
    return model


def summarize_feature_importance(
    model: RandomForestRegressor, feature_names: Iterable[str], top_n: int, plot_path: Path
) -> pd.Series:
    importances = pd.Series(model.feature_importances_, index=list(feature_names)).sort_values(
        ascending=False
    )
    print("\nTop 10 RandomForest feature importances:")
    print(importances.head(10))

    top_importances = importances.head(top_n)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 7))
    colors = sns.color_palette("viridis", len(top_importances))
    sns.barplot(
        x=top_importances.values,
        y=top_importances.index,
        palette=colors,
    )
    plt.title("Top Feature Importances for Avg CTAT Prediction (RandomForest)")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Feature-importance bar chart saved to '{plot_path}'.")
    return importances


def evaluate_mean_baseline(
    y_train: pd.Series, y_eval: pd.Series, split_name: str
) -> Dict[str, float]:
    mean_value = y_train.mean()
    predictions = np.full(shape=len(y_eval), fill_value=mean_value, dtype=float)
    print(f"\nEvaluating mean baseline on {split_name} (constant prediction = {mean_value:.4f})")
    metrics = compute_regression_metrics(y_eval, predictions)
    print_metrics(f"{split_name} (Mean Baseline)", metrics)
    return metrics


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    print("\nTraining LinearRegression baseline ...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("LinearRegression training complete.")
    return model


def scale_for_mlp(
    X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()
    scaler.fit(X_train[NUMERICAL_FEATURES])
    X_train_scaled[NUMERICAL_FEATURES] = scaler.transform(X_train[NUMERICAL_FEATURES])
    X_val_scaled[NUMERICAL_FEATURES] = scaler.transform(X_val[NUMERICAL_FEATURES])
    X_test_scaled[NUMERICAL_FEATURES] = scaler.transform(X_test[NUMERICAL_FEATURES])

    print("\nNumerical features scaled with StandardScaler for MLP.")
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def train_mlp(X_train: pd.DataFrame, y_train: pd.Series) -> MLPRegressor:
    print("\nTraining MLPRegressor ...")
    mlp = MLPRegressor(
        random_state=42,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        learning_rate_init=0.001,
        max_iter=1000,
    )
    mlp.fit(X_train, y_train)
    print("MLP training complete.")
    return mlp


def summarize_results(
    mean_baseline: Dict[str, Dict[str, float]],
    linear_baseline: Dict[str, Dict[str, float]],
    rf_metrics: Dict[str, float],
    rf_val_metrics: Dict[str, float],
    mlp_test_metrics: Dict[str, float],
    mlp_val_metrics: Dict[str, float],
    importance: pd.Series,
) -> None:
    print("\nSummary & Insights:")
    print(
        f"- Mean baseline R2 (val/test): "
        f"{mean_baseline['val']['R2']:.4f} / {mean_baseline['test']['R2']:.4f} "
        f"(RSE: {mean_baseline['val']['RSE']:.4f} / {mean_baseline['test']['RSE']:.4f})"
    )
    print(
        f"- LinearRegression R2 (val/test): "
        f"{linear_baseline['val']['R2']:.4f} / {linear_baseline['test']['R2']:.4f}"
    )
    print(
        f"- RandomForest R2 (val/test): {rf_val_metrics['R2']:.4f} / {rf_metrics['R2']:.4f}"
    )
    print(
        f"- MLP R2 (val/test): {mlp_val_metrics['R2']:.4f} / {mlp_test_metrics['R2']:.4f}"
    )
    print(
        "- Key drivers (RandomForest feature importance): "
        + ", ".join(f"{feat} ({score:.3f})" for feat, score in importance.head(5).items())
    )
    print(
        "- Note: MLPs do not expose intrinsic feature importances; "
        "use permutation, SHAP, or LIME for deeper interpretability if required."
    )


def report_stratified_errors(
    df: pd.DataFrame, y_true: pd.Series, predictions: np.ndarray, model_name: str
) -> None:
    diagnostics = df[STRATIFIED_COLUMNS].copy()
    diagnostics["y_true"] = y_true.values
    diagnostics["y_pred"] = predictions
    for col in STRATIFIED_COLUMNS:
        print(f"\n{model_name} test error grouped by {col}:")
        grouped = diagnostics.groupby(col)
        for value, subset in grouped:
            metrics = compute_regression_metrics(subset["y_true"], subset["y_pred"])
            support = len(subset)
            print(
                f"  {col}={value}: support={support:5d}, "
                f"MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, RSE={metrics['RSE']:.3f}"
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

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_feature_matrix(
        df_train, df_val, df_test
    )

    mean_val_metrics = evaluate_mean_baseline(y_train, y_val, "Validation")
    mean_test_metrics = evaluate_mean_baseline(y_train, y_test, "Test")
    linear_model = train_linear_regression(X_train, y_train)
    linear_val_metrics = evaluate_model(
        linear_model, X_val, y_val, "Validation (Linear Regression)"
    )
    linear_test_metrics = evaluate_model(
        linear_model, X_test, y_test, "Test (Linear Regression)"
    )

    rf_model = train_random_forest(X_train, y_train)
    rf_val_metrics = evaluate_model(rf_model, X_val, y_val, "Validation (RandomForest)")
    rf_test_metrics, rf_test_predictions = evaluate_model(
        rf_model, X_test, y_test, "Test (RandomForest)", return_predictions=True
    )
    importance = summarize_feature_importance(
        rf_model, X_train.columns, top_n=10, plot_path=args.plot_path
    )
    report_stratified_errors(df_test, y_test, rf_test_predictions, "RandomForest")

    X_train_mlp, X_val_mlp, X_test_mlp, _ = scale_for_mlp(X_train, X_val, X_test)
    mlp_model = train_mlp(X_train_mlp, y_train)
    mlp_val_metrics = evaluate_model(mlp_model, X_val_mlp, y_val, "Validation (MLP)")
    mlp_test_metrics, mlp_test_predictions = evaluate_model(
        mlp_model, X_test_mlp, y_test, "Test (MLP)", return_predictions=True
    )
    report_stratified_errors(df_test, y_test, mlp_test_predictions, "MLP")

    summarize_results(
        mean_baseline={"val": mean_val_metrics, "test": mean_test_metrics},
        linear_baseline={"val": linear_val_metrics, "test": linear_test_metrics},
        rf_metrics=rf_test_metrics,
        rf_val_metrics=rf_val_metrics,
        mlp_test_metrics=mlp_test_metrics,
        mlp_val_metrics=mlp_val_metrics,
        importance=importance,
    )


if __name__ == "__main__":
    main()
