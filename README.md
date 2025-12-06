# Data Term Project

Python translation of the preprocessing work that previously lived in a Google Colab notebook.  
It downloads the **NCR Ride Bookings** data from Kaggle via `kagglehub`, performs the same cleaning/feature engineering steps, and optionally writes time-aware splits to disk.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The script uses [`kagglehub`](https://github.com/Kaggle/kagglehub), so make sure your Kaggle credentials are configured on this machine.

## Usage

```bash
python src/preprocess.py \
  --dataset-slug yashdevladdha/uber-ride-analytics-dashboard \
  --file-path ncr_ride_bookings.csv \
  --output-dir data_splits
```

- The default arguments already match the notebook configuration.
- `--output-dir` is optional; when provided, the processed `train.csv`, `val.csv`, and `test.csv` files are created inside that directory.
- Use `--location-threshold`, `--train-end`, or `--val-end` to tweak preprocessing or split boundaries without editing the code.

Running the script prints the same diagnostics as the Colab notebook (DataFrame head/info, dedup counts, imputation summary, location encoding counts, and split sizes).

## RQ1 Modeling (Avg CTAT Regression)

`src/rq1.py` reproduces the first research question: predicting `Avg CTAT` with a mean baseline, Linear Regression, RandomForestRegressor, and an MLPRegressor.  
It reports MAE/RMSE/R²/RSE on validation + test splits, prints stratified errors by hour of day and vehicle type, and optionally persists the RandomForest feature-importance chart.

```bash
python src/rq1.py \
  --splits-dir data_splits \
  --plot-path reports/rq1_feature_importance.png
```

- Omit `--splits-dir` to automatically re-download + preprocess the Kaggle data before modeling.
- The script prints baseline comparisons, tree/MLP metrics, stratified diagnostics, and saves the RandomForest top-feature plot.

## RQ2 Modeling (Cancellation Prediction)

`src/rq2.py` tackles the second research question: classifying whether a booking will complete or cancel using logistic regression, decision trees, and Gaussian Naive Bayes, along with a majority baseline.  
It evaluates ROC-AUC, PR-AUC, precision/recall/F1 at 0.5 threshold, finds a threshold that attains ≥60% precision, logs stratified metrics (hour of day, vehicle type), and saves ROC/PR curve figures.

```bash
python src/rq2.py \
  --splits-dir data_splits \
  --roc-path reports/rq2_roc.png \
  --pr-path reports/rq2_pr.png
```

- Each model shares the same preprocessing pipeline (scaling + one-hot encoding); Naive Bayes automatically densifies the features inside its pipeline.
- Set `--splits-dir` to reuse existing CSVs; leave it unset to re-download and preprocess from Kaggle as part of the run.

## RQ3 Modeling (Customer Rating Prediction)

`src/rq3.py` tackles the third research question by predicting rounded customer ratings (classes 3/4/5) from booking value, temporal features, ride distance, and vehicle type.  
It evaluates a majority-class baseline, logistic regression, decision tree, and random forest classifiers, reporting validation/test accuracy, confusion matrices, and random-forest feature importances.

```bash
python src/rq3.py \
  --splits-dir data_splits \
  --feature-path reports/rq3_feature_importance.png
```

- Targets are rounded to the nearest integer before modeling; rows with missing ratings are dropped.
- The script prints metrics for each split and saves the top feature-importance plot for the RandomForest model.
