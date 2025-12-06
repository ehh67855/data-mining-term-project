"""Utilities for reproducing the Kaggle notebook preprocessing pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from kagglehub import KaggleDatasetAdapter, load_dataset

DEFAULT_DATASET_SLUG = "yashdevladdha/uber-ride-analytics-dashboard"
DEFAULT_FILE_PATH = "ncr_ride_bookings.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load and preprocess the NCR ride bookings dataset."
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
        help="Minimum frequency to keep pickup/drop locations before bucketting as Other",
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
    return parser.parse_args()


def load_raw_dataset(dataset_slug: str, file_path: str) -> pd.DataFrame:
    print(f"Loading '{file_path}' from dataset '{dataset_slug}' ...")
    df = load_dataset(
        KaggleDatasetAdapter.PANDAS,
        dataset_slug,
        file_path,
    )
    print("Displaying the head of the DataFrame after loading:")
    print(df.head())
    print("\nDisplaying DataFrame info after loading:")
    df.info()
    return df.copy()


def preprocess_dataframe(
    df: pd.DataFrame, location_threshold: float
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    print("\nStarting preprocessing pipeline ...")
    df = df.copy()
    initial_rows = df.shape[0]
    df.drop_duplicates(subset="Booking ID", keep="first", inplace=True)
    duplicates_removed = initial_rows - df.shape[0]
    print(
        f"Number of duplicate rows removed based on 'Booking ID': {duplicates_removed}"
    )

    df["Date"] = pd.to_datetime(df["Date"])
    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.time
    df["Datetime"] = df.apply(
        lambda row: pd.to_datetime(f"{row['Date'].date()} {row['Time']}"), axis=1
    )
    print(
        "\nConverted 'Date' to datetime object, 'Time' to time object, and created a combined 'Datetime' column."
    )

    df["hour_of_day"] = df["Datetime"].dt.hour
    df["day_of_week"] = df["Datetime"].dt.dayofweek
    peak_morning = (df["hour_of_day"] >= 6) & (df["hour_of_day"] <= 9)
    peak_evening = (df["hour_of_day"] >= 16) & (df["hour_of_day"] <= 19)
    df["is_peak_hour"] = peak_morning | peak_evening
    print("Derived 'hour_of_day', 'day_of_week', and 'is_peak_hour' features.")

    imputation_strategies: Dict[str, str] = {}
    numerical_cols_median = [
        "Avg VTAT",
        "Avg CTAT",
        "Booking Value",
        "Ride Distance",
        "Driver Ratings",
        "Customer Rating",
    ]
    for col in numerical_cols_median:
        if col in df and df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            imputation_strategies[col] = f"median ({median_val})"

    flag_cols_zero = [
        "Cancelled Rides by Customer",
        "Cancelled Rides by Driver",
        "Incomplete Rides",
    ]
    for col in flag_cols_zero:
        if col in df and df[col].isnull().any():
            df[col] = df[col].fillna(0.0)
            imputation_strategies[col] = "0.0"

    categorical_cols_unknown = [
        "Reason for cancelling by Customer",
        "Driver Cancellation Reason",
        "Incomplete Rides Reason",
        "Payment Method",
    ]
    for col in categorical_cols_unknown:
        if col in df and df[col].isnull().any():
            df[col] = df[col].fillna("Unknown")
            imputation_strategies[col] = "Unknown"

    print("\nMissing values handled using specified imputation strategies.")
    if imputation_strategies:
        print("Imputation Strategies:")
        for col, strategy in imputation_strategies.items():
            print(f"- {col}: {strategy}")
    else:
        print("No imputations were required for the configured columns.")

    location_cols = ["Pickup Location", "Drop Location"]
    for col in location_cols:
        if col not in df:
            continue
        value_counts = df[col].value_counts(normalize=True)
        frequent_locations = value_counts[value_counts >= location_threshold].index
        df[col] = df[col].apply(
            lambda x: x if x in frequent_locations else "Other"
        )
        print(
            f"\nEncoded '{col}' into categories. Number of unique values: {df[col].nunique()}"
        )

    print("\nAll preprocessing steps completed.")
    df.info()
    return df, imputation_strategies


def time_aware_split(
    df: pd.DataFrame, train_end: str, val_end: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end_date = pd.to_datetime(train_end)
    val_end_date = pd.to_datetime(val_end)
    df_train = df[df["Datetime"] <= train_end_date]
    df_val = df[
        (df["Datetime"] > train_end_date) & (df["Datetime"] <= val_end_date)
    ]
    df_test = df[df["Datetime"] > val_end_date]

    print("\nData split into training, validation, and testing sets.")
    print(
        f"Training set size: {len(df_train)} records (up to {train_end_date.date()})"
    )
    print(
        f"Validation set size: {len(df_val)} records (from {train_end_date.date()} to {val_end_date.date()})"
    )
    print(
        f"Testing set size: {len(df_test)} records (after {val_end_date.date()})"
    )
    return df_train, df_val, df_test


def save_splits(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"\nSaved train/val/test splits to '{output_dir}'")


def main() -> None:
    args = parse_args()
    df_raw = load_raw_dataset(args.dataset_slug, args.file_path)
    processed_df, _ = preprocess_dataframe(df_raw, args.location_threshold)
    df_train, df_val, df_test = time_aware_split(
        processed_df, args.train_end, args.val_end
    )
    if args.output_dir:
        save_splits(df_train, df_val, df_test, args.output_dir)


if __name__ == "__main__":
    main()
