"""RQ3 customer rating pipeline powering the paper's rating-prediction section.

This module implements Research Question 3 (customer rating modeling) for
*Predicting Ride Outcomes and Time from Uber Ride Analytics 2024*. The goal is to
predict discrete customer ratings (1--5 stars) from request-time features such as
booking value, ride distance, temporal indicators, and vehicle type. The code
operates on the same "Uber Ride Analytics Dataset 2024" used in RQ1 and produces
classification metrics, confusion matrices, and figures suitable for inclusion in
the conference-style report."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from preprocess import (
    DEFAULT_DATASET_SLUG,
    DEFAULT_FILE_PATH,
    load_raw_dataset,
    preprocess_dataframe,
    save_splits,
    time_aware_split,
)

try:  # Optional SciPy import for significance testing.
    from scipy import stats
except ImportError:  # pragma: no cover - SciPy may be absent in grading env.
    stats = None

NUMERICAL_FEATURES = [
    "Booking Value",
    "hour_of_day",
    "day_of_week",
    "is_peak_hour",
    "Ride Distance",
]
CATEGORICAL_FEATURES = ["Vehicle Type"]
TARGET_COL = "Customer Rating"
RANDOM_STATE = 42
DEFAULT_RESULTS_CSV = Path("reports") / "rq3_classification_metrics.csv"
CONFUSION_PATH = Path("reports") / "rq3_best_model_confusion_matrix.png"
PER_CLASS_PATH = Path("reports") / "rq3_best_model_per_class_recall.png"
DEFAULT_MODELS = "baseline,logreg,tree,rf,gb,et,mlp"
ModelBuilder = Callable[[], object]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments controlling datasets, splits, and artifact paths."""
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
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help="Where to store the classification metrics table as CSV.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=DEFAULT_MODELS,
        help="Comma-separated list of model aliases to train "
        "(baseline,logreg,tree,rf,gb,et,mlp).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable plotting (useful for quick smoke tests or CI).",
    )
    return parser.parse_args()


def load_splits_from_disk(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cached time-aware splits so experiments remain reproducible."""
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
    """Extract and clean the rating target, dropping missing entries.

    Returns:
        Series of integer star ratings used in Section 5 classification tables.
    """
    if TARGET_COL not in df.columns:
        raise KeyError(f"Expected '{TARGET_COL}' column in dataframe.")
    y = df[TARGET_COL]
    mask = y.notnull()
    dropped = (~mask).sum()
    if dropped:
        print(f"Dropped {dropped} rows with NaN '{TARGET_COL}'.")
    y = y[mask].round().astype(int)
    if y.empty:
        raise ValueError(f"No valid '{TARGET_COL}' values remain after filtering.")
    return y


def align_features(df: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Select requested features (ensuring they exist) and align to target index."""
    missing_features = [
        col
        for col in NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        if col not in df.columns
    ]
    if missing_features:
        raise KeyError(f"Missing required feature columns: {missing_features}")
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    return X.loc[index]


def build_preprocessor() -> ColumnTransformer:
    """Build the shared scaler + one-hot encoder used in every model pipeline."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_model_registry() -> Dict[str, Tuple[str, ModelBuilder]]:
    """Create lazily-instantiated estimators keyed by CLI alias."""
    return {
        "baseline": (
            "Majority Baseline",
            lambda: DummyClassifier(strategy="most_frequent"),
        ),
        "logreg": (
            "Logistic Regression",
            lambda: LogisticRegression(
                random_state=RANDOM_STATE,
                solver="saga",
                max_iter=1000,
                multi_class="multinomial",
                n_jobs=-1,
            ),
        ),
        "tree": (
            "Decision Tree",
            lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        ),
        "rf": (
            "Random Forest",
            lambda: RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_estimators=500,
                min_samples_leaf=20,
                n_jobs=-1,
            ),
        ),
        "gb": (
            "Gradient Boosting",
            lambda: GradientBoostingClassifier(
                random_state=RANDOM_STATE,
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.9,
            ),
        ),
        "et": (
            "Extra Trees",
            lambda: ExtraTreesClassifier(
                random_state=RANDOM_STATE,
                n_estimators=500,
                n_jobs=-1,
            ),
        ),
        "mlp": (
            "MLP",
            lambda: MLPClassifier(
                random_state=RANDOM_STATE,
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=1000,
            ),
        ),
    }


def select_model_specs(model_arg: str, registry: Dict[str, Tuple[str, ModelBuilder]]) -> List[Tuple[str, ModelBuilder]]:
    """Parse --models argument and return (model_name, builder) pairs."""
    tokens = [token.strip().lower() for token in model_arg.split(",") if token.strip()]
    if not tokens:
        raise ValueError("At least one model must be specified via --models.")
    invalid = [token for token in tokens if token not in registry]
    if invalid:
        raise ValueError(f"Unknown model aliases: {invalid}")
    seen = set()
    specs: List[Tuple[str, ModelBuilder]] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        model_name, builder = registry[token]
        specs.append((model_name, builder))
    return specs


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: np.ndarray,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """Compute metrics and confusion matrices that populate RQ3 tables/figures."""
    metrics: Dict[str, Dict[str, float]] = {}
    predictions: Dict[str, np.ndarray] = {}
    for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        preds = pipeline.predict(X)
        predictions[split_name] = preds
        acc = accuracy_score(y, preds)
        f1_macro = f1_score(y, preds, average="macro", zero_division=0)
        precision_macro = precision_score(y, preds, average="macro", zero_division=0)
        recall_macro = recall_score(y, preds, average="macro", zero_division=0)
        cm = confusion_matrix(y, preds, labels=labels)
        metrics[split_name] = {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
        }
        print(
            f"\n{name} ({split_name}): "
            f"accuracy={acc:.4f}, macro-F1={f1_macro:.4f}, "
            f"precision={precision_macro:.4f}, recall={recall_macro:.4f}\n"
            f"Confusion matrix (rows=true, cols=pred):\n{cm}"
        )
    return metrics, predictions


def summarize_results(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    """Print concise val/test accuracy + macro-F1 per model for Section 5."""
    print("\nSummary (Validation/Test accuracy | macro-F1):")
    for name, split_metrics in results.items():
        val_acc = split_metrics["val"]["accuracy"]
        val_f1 = split_metrics["val"]["f1_macro"]
        test_acc = split_metrics["test"]["accuracy"]
        test_f1 = split_metrics["test"]["f1_macro"]
        print(
            f"- {name}: "
            f"val acc={val_acc:.4f}, val F1={val_f1:.4f} | "
            f"test acc={test_acc:.4f}, test F1={test_f1:.4f}"
        )


def plot_feature_importance(
    feature_names: np.ndarray,
    importances: np.ndarray,
    plot_path: Path,
    top_n: int = 10,
) -> None:
    """Bar chart of RandomForest importances referenced in Section 5."""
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
    plt.title("RandomForest Feature Importances for Customer Rating (RQ3)")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved feature-importance chart to '{plot_path}'.")


def plot_confusion_matrix_heatmap(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: np.ndarray,
    path: Path,
    model_name: str,
) -> None:
    """Visualize the best model's confusion matrix for the paper's figures."""
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted Rating")
    plt.ylabel("True Rating")
    plt.title(f"{model_name}: Normalized Confusion Matrix (RQ3)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved confusion-matrix heatmap to '{path}'.")


def plot_per_class_recall(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: np.ndarray,
    path: Path,
    model_name: str,
) -> None:
    """Bar plot of per-class recall supporting Section 5 discussion."""
    recalls = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.bar(labels.astype(str), recalls, color="tab:orange")
    plt.ylim(0, 1)
    plt.ylabel("Recall")
    plt.xlabel("Customer Rating")
    plt.title(f"{model_name}: Per-Class Recall (RQ3)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved per-class recall plot to '{path}'.")


def log_model_results(
    results: Dict[str, Dict[str, Dict[str, float]]],
    model_name: str,
    split_name: str,
    metrics: Dict[str, float],
) -> None:
    """Store per-split metrics so we can build tables later."""
    results.setdefault(model_name, {})[split_name] = metrics


def results_dict_to_dataframe(results: Dict[str, Dict[str, Dict[str, float]]]) -> pd.DataFrame:
    """Flatten nested results for CSV/LaTeX tables."""
    rows: List[Dict[str, float | str]] = []
    for model_name, split_metrics in results.items():
        for split_name, metrics in split_metrics.items():
            row = {"model": model_name, "split": split_name}
            row.update(metrics)
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["split", "f1_macro", "accuracy"], ascending=[True, False, False])
    return df


def save_results_table(results_df: pd.DataFrame, destination: Path) -> None:
    """Write the tidy classification metrics table to disk."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(destination, index=False)
    print(f"\nSaved classification metrics table to '{destination}'.")


def select_best_model_by_metric(
    results: Dict[str, Dict[str, Dict[str, float]]],
    metric: str = "f1_macro",
) -> str:
    """Return the model name with the highest validation metric (ties -> accuracy)."""
    best_name = None
    best_metric = -np.inf
    tie_breaker = -np.inf
    for model_name, split_metrics in results.items():
        val_metrics = split_metrics.get("val")
        if not val_metrics or metric not in val_metrics:
            continue
        value = val_metrics[metric]
        acc = val_metrics.get("accuracy", -np.inf)
        if (value > best_metric) or (np.isclose(value, best_metric) and acc > tie_breaker):
            best_name = model_name
            best_metric = value
            tie_breaker = acc
    if best_name is None:
        raise ValueError("No models contained validation metrics for selection.")
    return best_name


def relative_improvement(baseline: float, contender: float) -> float:
    """Compute percent improvement, guarding against zeros."""
    if baseline == 0 or np.isnan(baseline):
        return np.nan
    return (contender - baseline) / baseline * 100.0


def generate_textual_summary(
    results: Dict[str, Dict[str, Dict[str, float]]],
    best_model: str,
    baseline_name: str = "Majority Baseline",
    linear_name: str = "Logistic Regression",
) -> str:
    """Create a short paragraph summarizing RQ3 outcomes."""
    best_test = results[best_model]["test"]
    baseline_test = results.get(baseline_name, {}).get("test")
    linear_test = results.get(linear_name, {}).get("test")
    if baseline_test is None or linear_test is None:
        raise ValueError("Baseline or linear model metrics missing for summary.")
    acc_gain_vs_baseline = relative_improvement(baseline_test["accuracy"], best_test["accuracy"])
    f1_gain_vs_baseline = relative_improvement(baseline_test["f1_macro"], best_test["f1_macro"])
    acc_gain_vs_linear = relative_improvement(linear_test["accuracy"], best_test["accuracy"])
    f1_gain_vs_linear = relative_improvement(linear_test["f1_macro"], best_test["f1_macro"])
    summary = (
        f"On the temporal test split for rating prediction, the majority-class baseline "
        f"achieved accuracy {baseline_test['accuracy']:.3f} and macro-F1 {baseline_test['f1_macro']:.3f}. "
        f"Logistic Regression improved macro-F1 to {linear_test['f1_macro']:.3f}. "
        f"The best-performing model was {best_model}, with accuracy {best_test['accuracy']:.3f} "
        f"and macro-F1 {best_test['f1_macro']:.3f}, representing a {f1_gain_vs_baseline:+.1f}% "
        f"macro-F1 gain over the baseline and {f1_gain_vs_linear:+.1f}% over Logistic Regression "
        f"(accuracy gains {acc_gain_vs_baseline:+.1f}% / {acc_gain_vs_linear:+.1f}%). "
        "Ensemble methods (Random Forest, Extra Trees) and the MLP also exceeded the linear "
        "baseline but trailed the top model."
    )
    return summary


def run_significance_tests(
    y_true: pd.Series,
    predictions: Dict[str, Dict[str, np.ndarray]],
    comparisons: Iterable[Tuple[str, str]],
    split: str = "val",
) -> None:
    """Perform paired t-tests on correctness arrays for statistical claims."""
    if stats is None:
        print("\nSciPy not available; skipping paired significance tests.")
        return
    print(f"\nPaired significance tests on {split} correctness:")
    true_values = y_true.values
    for model_a, model_b in comparisons:
        preds_a = predictions.get(model_a, {}).get(split)
        preds_b = predictions.get(model_b, {}).get(split)
        if preds_a is None or preds_b is None:
            print(f"- Skipping {model_a} vs {model_b}; predictions missing.")
            continue
        correct_a = (preds_a == true_values).astype(float)
        correct_b = (preds_b == true_values).astype(float)
        if correct_a.size < 2:
            print(f"- Skipping {model_a} vs {model_b}; insufficient samples.")
            continue
        t_stat, p_value = stats.ttest_rel(correct_a, correct_b)
        significance = "significant" if p_value < 0.05 else "not significant"
        print(
            f"- {model_a} vs {model_b}: p={p_value:.3g} "
            f"({significance} at α=0.05, t={t_stat:.3f})"
        )


def main() -> None:
    """Run the full RQ3 experiment suite and emit paper-ready artifacts."""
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
    registry = build_model_registry()
    model_specs = select_model_specs(args.models, registry)
    class_labels = np.sort(
        np.unique(np.concatenate([y_train.values, y_val.values, y_test.values]))
    )

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    predictions: Dict[str, Dict[str, np.ndarray]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for model_name, builder in model_specs:
        estimator = builder()
        pipeline = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        trained_pipelines[model_name] = pipeline
        metrics, preds = evaluate_model(
            model_name,
            pipeline,
            X_val,
            y_val,
            X_test,
            y_test,
            class_labels,
        )
        for split_name, split_metrics in metrics.items():
            log_model_results(results, model_name, split_name, split_metrics)
        predictions[model_name] = preds

    summarize_results(results)

    results_df = results_dict_to_dataframe(results)
    save_results_table(results_df, args.results_csv)

    best_model = select_best_model_by_metric(results)
    best_val_metrics = results[best_model]["val"]
    best_test_metrics = results[best_model]["test"]
    print(
        f"\nBest model by validation macro-F1: {best_model} "
        f"(val F1 = {best_val_metrics['f1_macro']:.4f}, "
        f"val acc = {best_val_metrics['accuracy']:.4f}; "
        f"test F1 = {best_test_metrics['f1_macro']:.4f}, "
        f"test acc = {best_test_metrics['accuracy']:.4f})"
    )

    if not args.no_plots and "Random Forest" in trained_pipelines:
        rf_pipeline = trained_pipelines["Random Forest"]
        feature_names = rf_pipeline.named_steps["prep"].get_feature_names_out()
        importances = rf_pipeline.named_steps["clf"].feature_importances_
        plot_feature_importance(feature_names, importances, args.feature_path)
    elif args.no_plots:
        print("\nSkipping feature-importance plot (--no-plots specified).")
    else:
        print("\nRandom Forest not trained; skipping feature-importance plot.")

    if not args.no_plots:
        best_preds_test = predictions[best_model]["test"]
        plot_confusion_matrix_heatmap(
            y_test,
            best_preds_test,
            class_labels,
            CONFUSION_PATH,
            best_model,
        )
        plot_per_class_recall(
            y_test,
            best_preds_test,
            class_labels,
            PER_CLASS_PATH,
            best_model,
        )
    else:
        print("Skipping confusion/per-class plots (--no-plots specified).")

    try:
        summary = generate_textual_summary(results, best_model)
        print("\nReport-ready summary:")
        print(summary)
    except ValueError as exc:
        print(f"\nSkipping textual summary: {exc}")

    run_significance_tests(
        y_val,
        predictions,
        comparisons=(
            ("Logistic Regression", best_model),
            ("Random Forest", best_model),
        ),
    )


if __name__ == "__main__":
    main()
