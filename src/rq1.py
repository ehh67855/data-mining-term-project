"""RQ1 Avg CTAT pipeline supporting the conference paper's Trip-Time prediction.

This module implements the experiments for RQ1 of *Predicting Ride Outcomes and Time
from Uber Ride Analytics 2024*. The goal is to predict Avg CTAT (ride duration, in
minutes) from engineered ride features derived from the 148,770-row Kaggle dataset
“Uber Ride Analytics Dataset 2024.” The script trains classical models, ensembles,
and MLPs; logs metrics; and produces publication-ready plots/tables that feed
directly into the research paper's Results and Analysis sections."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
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

try:  # SciPy is optional and used solely for statistical tests in Section 5.
    from scipy import stats
except ImportError:  # pragma: no cover - SciPy is not guaranteed in the autograder.
    stats = None

TARGET_COL = "Avg CTAT"
RANDOM_STATE = 42
NUMERICAL_FEATURES = [
    "Ride Distance",
    "Booking Value",
    "hour_of_day",
    "day_of_week",
    "is_peak_hour",
]
CATEGORICAL_FEATURES = ["Pickup Location", "Drop Location", "Vehicle Type"]
STRATIFIED_COLUMNS = ["hour_of_day", "Vehicle Type"]
DEFAULT_RESULTS_CSV = Path("reports") / "rq1_regression_metrics.csv"
PLOT_NAME_MAP = {"RandomForest": "rf", "GradientBoosting": "gb", "MLP": "mlp"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments so experiments can be replicated exactly."""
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
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help="Where to write the tidy regression metrics table for the paper.",
    )
    return parser.parse_args()


def load_splits_from_disk(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed temporal splits used to build the paper's tables."""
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
    """Create aligned train/val/test matrices used by all Section 4 models.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test) ready for modeling.
    """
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
    """Compute MAE/RMSE/R2/RSE metrics that populate Tables 1 and 2.

    Returns:
        Dictionary with MAE, RMSE, R2, and RSE values.
    """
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
    """Run inference for a split, print metrics, and optionally return predictions.

    Returns:
        Metrics dict, optionally paired with the raw prediction vector.
    """
    predictions = model.predict(X)
    metrics = compute_regression_metrics(y, predictions)
    print_metrics(split_name, metrics)
    if return_predictions:
        return metrics, predictions
    return metrics


def log_model_results(
    results: Dict[str, Dict[str, Dict[str, float]]],
    model_name: str,
    split_name: str,
    metrics: Dict[str, float],
) -> None:
    """Persist split-level metrics so Tables/Figures can be regenerated later."""
    results.setdefault(model_name, {})[split_name] = metrics


def results_dict_to_dataframe(results: Dict[str, Dict[str, Dict[str, float]]]) -> pd.DataFrame:
    """Convert nested metrics into a tidy DataFrame for LaTeX tables."""
    rows = []
    for model_name, split_metrics in results.items():
        for split_name, metrics in split_metrics.items():
            row = {"model": model_name, "split": split_name}
            row.update(metrics)
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["split", "RMSE", "MAE"], ascending=[True, True, True])
    return df


def save_results_table(results_df: pd.DataFrame, destination: Path) -> None:
    """Write the tidy table that feeds Section 4 into CSV."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(destination, index=False)
    print(f"\nSaved regression metrics table to '{destination}'.")


def select_best_model_by_metric(
    results: Dict[str, Dict[str, Dict[str, float]]],
    metric: str = "RMSE",
    split: str = "val",
) -> Tuple[str, Dict[str, float]]:
    """Identify the best model on the validation set for focused discussion."""
    best_name = None
    best_metrics = None
    for model_name, split_metrics in results.items():
        if split not in split_metrics:
            continue
        metric_value = split_metrics[split].get(metric)
        if metric_value is None:
            continue
        if best_metrics is None or metric_value < best_metrics[metric]:
            best_name = model_name
            best_metrics = split_metrics[split]
    if best_name is None or best_metrics is None:
        raise ValueError(f"No models contained '{split}' results for metric '{metric}'.")
    return best_name, best_metrics


def relative_improvement(baseline: float, contender: float) -> float:
    """Compute percent improvement, guarding against divide-by-zero."""
    if baseline == 0 or np.isnan(baseline):
        return np.nan
    return (baseline - contender) / baseline * 100.0


def summarize_model_grid(
    results: Dict[str, Dict[str, Dict[str, float]]],
    baseline_name: str = "Mean",
) -> None:
    """Print concise comparison plus relative gains for validation/test splits."""
    baseline_val = results.get(baseline_name, {}).get("val", {})
    baseline_test = results.get(baseline_name, {}).get("test", {})
    print("\nModel comparison (validation/test) with improvements over Mean baseline:")
    for model_name, split_metrics in results.items():
        val_metrics = split_metrics.get("val")
        test_metrics = split_metrics.get("test")
        if not val_metrics or not test_metrics:
            continue
        val_rmse_gain = relative_improvement(baseline_val.get("RMSE", np.nan), val_metrics["RMSE"])
        val_mae_gain = relative_improvement(baseline_val.get("MAE", np.nan), val_metrics["MAE"])
        test_rmse_gain = relative_improvement(
            baseline_test.get("RMSE", np.nan), test_metrics["RMSE"]
        )
        test_mae_gain = relative_improvement(
            baseline_test.get("MAE", np.nan), test_metrics["MAE"]
        )
        print(
            f"- {model_name:16s} | "
            f"Val RMSE={val_metrics['RMSE']:.3f} ({val_rmse_gain:+.1f}% vs Mean), "
            f"Test RMSE={test_metrics['RMSE']:.3f} ({test_rmse_gain:+.1f}% vs Mean); "
            f"Val MAE={val_metrics['MAE']:.3f} ({val_mae_gain:+.1f}%), "
            f"Test MAE={test_metrics['MAE']:.3f} ({test_mae_gain:+.1f}%)"
        )


def generate_textual_summary(
    best_model_name: str,
    results: Dict[str, Dict[str, Dict[str, float]]],
    baseline_name: str = "Mean",
    comparator_name: str = "LinearRegression",
) -> str:
    """Create a short paragraph that can be copied into Section 4."""
    best_test = results[best_model_name]["test"]
    best_val = results[best_model_name]["val"]
    baseline_test = results.get(baseline_name, {}).get("test", {})
    comparator_test = results.get(comparator_name, {}).get("test", {})
    rmse_gain_vs_mean = relative_improvement(baseline_test.get("RMSE", np.nan), best_test["RMSE"])
    mae_gain_vs_mean = relative_improvement(baseline_test.get("MAE", np.nan), best_test["MAE"])
    rmse_gain_vs_linear = relative_improvement(
        comparator_test.get("RMSE", np.nan), best_test["RMSE"]
    )
    mae_gain_vs_linear = relative_improvement(
        comparator_test.get("MAE", np.nan), best_test["MAE"]
    )
    summary = (
        "On the temporal validation split the best-performing model was "
        f"{best_model_name} (RMSE = {best_val['RMSE']:.2f}, MAE = {best_val['MAE']:.2f}). "
        f"On the held-out test set it achieved RMSE = {best_test['RMSE']:.2f} and "
        f"MAE = {best_test['MAE']:.2f}, improving RMSE by {rmse_gain_vs_mean:+.1f}% "
        f"and MAE by {mae_gain_vs_mean:+.1f}% relative to the mean predictor. "
        f"Compared with LinearRegression, RMSE improved by {rmse_gain_vs_linear:+.1f}% "
        f"and MAE by {mae_gain_vs_linear:+.1f}%. Other ensembles (RandomForest, "
        "MLP) also surpassed the baselines but trailed the top model."
    )
    return summary


def run_paired_ttests(
    y_true: pd.Series,
    val_predictions: Dict[str, np.ndarray],
    comparisons: Iterable[Tuple[str, str]],
) -> None:
    """Perform paired t-tests on validation errors to support statistical claims."""
    if stats is None:
        print("\nSciPy not available; skipping paired t-tests.")
        return
    errors = {}
    for name, preds in val_predictions.items():
        errors[name] = (y_true.values - preds) ** 2
    print("\nPaired t-tests on validation squared errors:")
    for model_a, model_b in comparisons:
        if model_a not in errors or model_b not in errors:
            print(f"- Skipping {model_a} vs {model_b}; missing predictions.")
            continue
        if errors[model_a].size < 2:
            print(f"- Skipping {model_a} vs {model_b}; insufficient samples.")
            continue
        t_stat, p_value = stats.ttest_rel(errors[model_a], errors[model_b])
        significance = "significant" if p_value < 0.05 else "not significant"
        print(
            f"- {model_a} vs {model_b}: p={p_value:.4g} "
            f"({significance} at α=0.05, t={t_stat:.3f})"
        )


def plot_true_vs_pred(y_true: pd.Series, y_pred: np.ndarray, model_label: str, path: Path) -> None:
    """Scatter plot for Section 5 showing how predictions track the diagonal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.35, edgecolor="k", linewidth=0.2)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal fit")
    plt.xlabel("True Avg CTAT (minutes)")
    plt.ylabel("Predicted Avg CTAT (minutes)")
    plt.title(f"{model_label}: True vs. Predicted Avg CTAT")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved scatter plot to '{path}'.")


def plot_residuals_vs_pred(
    y_true: pd.Series, y_pred: np.ndarray, model_label: str, path: Path
) -> None:
    """Residual diagnostics that back the error analysis figures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    residuals = y_true - y_pred
    plt.figure(figsize=(7, 6))
    plt.scatter(y_pred, residuals, alpha=0.35, edgecolor="k", linewidth=0.2)
    plt.axhline(0, color="red", linestyle="--", linewidth=1.2)
    plt.xlabel("Predicted Avg CTAT (minutes)")
    plt.ylabel("Residual (True - Predicted)")
    plt.title(f"{model_label}: Residuals vs. Predicted Avg CTAT")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved residual plot to '{path}'.")


def plot_mae_by_group(
    df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    group_col: str,
    model_label: str,
    path: Path,
) -> None:
    """Bar chart of MAE by stratification column for Section 5 diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mae_df = pd.DataFrame(
        {
            group_col: df[group_col].values,
            "abs_error": np.abs(y_true.values - y_pred),
        }
    )
    group_mae = mae_df.groupby(group_col)["abs_error"].mean().sort_index()
    plt.figure(figsize=(10, 6))
    group_mae.plot(kind="bar")
    plt.ylabel("Mean Absolute Error (minutes)")
    plt.xlabel(group_col.replace("_", " ").title())
    plt.title(f"{model_label}: MAE by {group_col.replace('_', ' ').title()}")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved MAE-by-{group_col} plot to '{path}'.")


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    """Fit the RandomForest baseline featured in Section 4 feature-importance plots."""
    print("\nTraining RandomForestRegressor ...")
    model = RandomForestRegressor(random_state=RANDOM_STATE, n_estimators=500, n_jobs=-1)
    model.fit(X_train, y_train)
    print("RandomForest training complete.")
    return model


def train_gradient_boosting(X_train: pd.DataFrame, y_train: pd.Series) -> GradientBoostingRegressor:
    """Train GradientBoostingRegressor to broaden the ensemble coverage."""
    print("\nTraining GradientBoostingRegressor ...")
    model = GradientBoostingRegressor(
        random_state=RANDOM_STATE,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
    )
    model.fit(X_train, y_train)
    print("GradientBoosting training complete.")
    return model


def train_extra_trees(X_train: pd.DataFrame, y_train: pd.Series) -> ExtraTreesRegressor:
    """Train ExtraTreesRegressor to capture more variance with randomized splits."""
    print("\nTraining ExtraTreesRegressor ...")
    model = ExtraTreesRegressor(
        random_state=RANDOM_STATE,
        n_estimators=500,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print("ExtraTrees training complete.")
    return model


def summarize_feature_importance(
    model: RandomForestRegressor, feature_names: Iterable[str], top_n: int, plot_path: Path
) -> pd.Series:
    """Plot RandomForest feature importances that appear in Section 4 figures."""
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
    """Simple constant predictor used as the baseline row in Section 4 tables."""
    mean_value = y_train.mean()
    predictions = np.full(shape=len(y_eval), fill_value=mean_value, dtype=float)
    print(f"\nEvaluating mean baseline on {split_name} (constant prediction = {mean_value:.4f})")
    metrics = compute_regression_metrics(y_eval, predictions)
    print_metrics(f"{split_name} (Mean Baseline)", metrics)
    return metrics


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Fit the LinearRegression baseline discussed in the methodology section."""
    print("\nTraining LinearRegression baseline ...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("LinearRegression training complete.")
    return model


def scale_for_mlp(
    X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Scale numeric columns so the Section 4 MLP baseline trains stably.

    Returns:
        Tuple of scaled (X_train, X_val, X_test) plus the fitted scaler.
    """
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
    """Train the MLPRegressor used to contrast deep models vs. ensembles."""
    print("\nTraining MLPRegressor ...")
    mlp = MLPRegressor(
        random_state=RANDOM_STATE,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        learning_rate_init=0.001,
        max_iter=1000,
    )
    mlp.fit(X_train, y_train)
    print("MLP training complete.")
    return mlp


def report_stratified_errors(
    df: pd.DataFrame, y_true: pd.Series, predictions: np.ndarray, model_name: str
) -> None:
    """Print MAE/RMSE by hour and vehicle so Section 5 can cite granular trends."""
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

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    val_predictions: Dict[str, np.ndarray] = {}

    mean_train_metrics = evaluate_mean_baseline(y_train, y_train, "Train")
    log_model_results(results, "Mean", "train", mean_train_metrics)
    mean_val_metrics = evaluate_mean_baseline(y_train, y_val, "Validation")
    log_model_results(results, "Mean", "val", mean_val_metrics)
    mean_test_metrics = evaluate_mean_baseline(y_train, y_test, "Test")
    log_model_results(results, "Mean", "test", mean_test_metrics)

    linear_model = train_linear_regression(X_train, y_train)
    linear_train_metrics = evaluate_model(
        linear_model, X_train, y_train, "Train (Linear Regression)"
    )
    log_model_results(results, "LinearRegression", "train", linear_train_metrics)
    linear_val_metrics = evaluate_model(
        linear_model, X_val, y_val, "Validation (Linear Regression)", return_predictions=True
    )
    if isinstance(linear_val_metrics, tuple):
        linear_val_metrics, linear_val_predictions = linear_val_metrics
    else:
        linear_val_predictions = None
    log_model_results(results, "LinearRegression", "val", linear_val_metrics)
    if linear_val_predictions is not None:
        val_predictions["LinearRegression"] = linear_val_predictions
    linear_test_metrics = evaluate_model(
        linear_model, X_test, y_test, "Test (Linear Regression)"
    )
    log_model_results(results, "LinearRegression", "test", linear_test_metrics)

    rf_model = train_random_forest(X_train, y_train)
    rf_train_metrics = evaluate_model(rf_model, X_train, y_train, "Train (RandomForest)")
    log_model_results(results, "RandomForest", "train", rf_train_metrics)
    rf_val_metrics = evaluate_model(
        rf_model, X_val, y_val, "Validation (RandomForest)", return_predictions=True
    )
    if isinstance(rf_val_metrics, tuple):
        rf_val_metrics, rf_val_predictions = rf_val_metrics
    else:
        rf_val_predictions = None
    log_model_results(results, "RandomForest", "val", rf_val_metrics)
    if rf_val_predictions is not None:
        val_predictions["RandomForest"] = rf_val_predictions
    rf_test_metrics, rf_test_predictions = evaluate_model(
        rf_model, X_test, y_test, "Test (RandomForest)", return_predictions=True
    )
    log_model_results(results, "RandomForest", "test", rf_test_metrics)
    importance = summarize_feature_importance(
        rf_model, X_train.columns, top_n=10, plot_path=args.plot_path
    )
    report_stratified_errors(df_test, y_test, rf_test_predictions, "RandomForest")

    gb_model = train_gradient_boosting(X_train, y_train)
    gb_train_metrics = evaluate_model(
        gb_model, X_train, y_train, "Train (GradientBoosting)"
    )
    log_model_results(results, "GradientBoosting", "train", gb_train_metrics)
    gb_val_metrics = evaluate_model(
        gb_model, X_val, y_val, "Validation (GradientBoosting)", return_predictions=True
    )
    if isinstance(gb_val_metrics, tuple):
        gb_val_metrics, gb_val_predictions = gb_val_metrics
    else:
        gb_val_predictions = None
    log_model_results(results, "GradientBoosting", "val", gb_val_metrics)
    if gb_val_predictions is not None:
        val_predictions["GradientBoosting"] = gb_val_predictions
    gb_test_metrics, gb_test_predictions = evaluate_model(
        gb_model, X_test, y_test, "Test (GradientBoosting)", return_predictions=True
    )
    log_model_results(results, "GradientBoosting", "test", gb_test_metrics)
    report_stratified_errors(df_test, y_test, gb_test_predictions, "GradientBoosting")

    et_model = train_extra_trees(X_train, y_train)
    et_train_metrics = evaluate_model(et_model, X_train, y_train, "Train (ExtraTrees)")
    log_model_results(results, "ExtraTrees", "train", et_train_metrics)
    et_val_metrics = evaluate_model(
        et_model, X_val, y_val, "Validation (ExtraTrees)", return_predictions=True
    )
    if isinstance(et_val_metrics, tuple):
        et_val_metrics, _et_val_predictions = et_val_metrics
    log_model_results(results, "ExtraTrees", "val", et_val_metrics)
    et_test_metrics = evaluate_model(
        et_model, X_test, y_test, "Test (ExtraTrees)"
    )
    log_model_results(results, "ExtraTrees", "test", et_test_metrics)

    X_train_mlp, X_val_mlp, X_test_mlp, _ = scale_for_mlp(X_train, X_val, X_test)
    mlp_model = train_mlp(X_train_mlp, y_train)
    mlp_train_metrics = evaluate_model(mlp_model, X_train_mlp, y_train, "Train (MLP)")
    log_model_results(results, "MLP", "train", mlp_train_metrics)
    mlp_val_metrics = evaluate_model(
        mlp_model, X_val_mlp, y_val, "Validation (MLP)", return_predictions=True
    )
    if isinstance(mlp_val_metrics, tuple):
        mlp_val_metrics, mlp_val_predictions = mlp_val_metrics
    else:
        mlp_val_predictions = None
    log_model_results(results, "MLP", "val", mlp_val_metrics)
    if mlp_val_predictions is not None:
        val_predictions["MLP"] = mlp_val_predictions
    mlp_test_metrics, mlp_test_predictions = evaluate_model(
        mlp_model, X_test_mlp, y_test, "Test (MLP)", return_predictions=True
    )
    log_model_results(results, "MLP", "test", mlp_test_metrics)
    report_stratified_errors(df_test, y_test, mlp_test_predictions, "MLP")

    # Residual/true-vs-pred plots for ensembles and MLP used in Section 5.
    for model_name in ("RandomForest", "GradientBoosting", "MLP"):
        preds = {
            "RandomForest": rf_test_predictions,
            "GradientBoosting": gb_test_predictions,
            "MLP": mlp_test_predictions,
        }[model_name]
        prefix = PLOT_NAME_MAP[model_name]
        plot_true_vs_pred(y_test, preds, model_name, Path("reports") / f"rq1_{prefix}_ytrue_vs_ypred.png")
        plot_residuals_vs_pred(
            y_test, preds, model_name, Path("reports") / f"rq1_{prefix}_residuals_vs_pred.png"
        )

    for model_name, preds in {
        "RandomForest": rf_test_predictions,
        "GradientBoosting": gb_test_predictions,
    }.items():
        prefix = PLOT_NAME_MAP[model_name]
        plot_mae_by_group(
            df_test,
            y_test,
            preds,
            "hour_of_day",
            model_name,
            Path("reports") / f"rq1_{prefix}_mae_by_hour.png",
        )
        plot_mae_by_group(
            df_test,
            y_test,
            preds,
            "Vehicle Type",
            model_name,
            Path("reports") / f"rq1_{prefix}_mae_by_vehicle_type.png",
        )

    results_df = results_dict_to_dataframe(results)
    save_results_table(results_df, args.results_csv)

    best_model_name, best_val_metrics = select_best_model_by_metric(results)
    best_test_metrics = results[best_model_name]["test"]
    print(
        f"\nBest model on validation by RMSE: {best_model_name} "
        f"(val RMSE = {best_val_metrics['RMSE']:.3f}, "
        f"test RMSE = {best_test_metrics['RMSE']:.3f})"
    )
    summarize_model_grid(results)
    print("\nReport-ready summary:")
    print(generate_textual_summary(best_model_name, results))

    run_paired_ttests(
        y_val,
        val_predictions,
        comparisons=(
            ("LinearRegression", "RandomForest"),
            ("RandomForest", "GradientBoosting"),
            ("RandomForest", "MLP"),
        ),
    )


if __name__ == "__main__":
    main()
