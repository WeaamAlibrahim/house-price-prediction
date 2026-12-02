"""Train, compare and evaluate models that predict California house prices.

Usage:
    python train.py            # full run (about 1-3 minutes)
    python train.py --quick    # faster run for a sanity check

Outputs:
    results/*.png, results/model_comparison.csv, results/metrics.json
    models/best_model.joblib
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, RAW_FEATURES, TARGET, add_features

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42
DOLLARS_PER_UNIT = 100_000  # the target is expressed in $100,000


# --------------------------------------------------------------------------
# 1. Data loading and cleaning
# --------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load the California Housing dataset (downloaded automatically once)."""
    frame = datasets.fetch_california_housing(as_frame=True).frame
    print(f"Loaded dataset: {frame.shape[0]:,} rows x {frame.shape[1]} columns")
    return frame


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, rows with missing values and obviously wrong records."""
    n_start = len(df)
    print(f"Missing values: {int(df.isna().sum().sum())}")
    df = df.dropna().drop_duplicates()

    # Some block groups are vacation/hotel areas with absurd averages
    # (e.g. 1,243 people per household). They are data quirks, not houses.
    mask = (df["AveRooms"] <= 15) & (df["AveBedrms"] <= 5) & (df["AveOccup"] <= 10)
    df = df[mask].reset_index(drop=True)
    removed = n_start - len(df)
    print(f"Cleaning removed {removed:,} rows ({removed / n_start:.1%} of the data)")
    return df


# --------------------------------------------------------------------------
# 2. Plots
# --------------------------------------------------------------------------
def plot_eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(df[TARGET] * DOLLARS_PER_UNIT, bins=50, color="#4C78A8", edgecolor="white")
    axes[0].set_title("Distribution of median house value")
    axes[0].set_xlabel("Median house value ($)")
    axes[0].set_ylabel("Number of block groups")

    corr = df[RAW_FEATURES + [TARGET]].corr()
    im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    axes[1].set_yticks(range(len(corr)), corr.columns)
    axes[1].set_title("Correlation matrix")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "01_eda.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame) -> None:
    ordered = results.sort_values("Test RMSE ($)", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(ordered["Model"], ordered["Test RMSE ($)"], color="#4C78A8")
    for y, v in enumerate(ordered["Test RMSE ($)"]):
        ax.text(v + 300, y, f"${v:,.0f}", va="center")
    ax.set_xlabel("Test RMSE ($) - lower is better")
    ax.set_title("Model comparison on the held-out test set")
    ax.set_xlim(0, ordered["Test RMSE ($)"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "02_model_comparison.png", dpi=150)
    plt.close(fig)


def plot_predictions(y_true, y_pred, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y_true_d, y_pred_d = y_true * DOLLARS_PER_UNIT, y_pred * DOLLARS_PER_UNIT

    axes[0].scatter(y_true_d, y_pred_d, s=6, alpha=0.3, color="#4C78A8")
    lims = [0, max(y_true_d.max(), y_pred_d.max())]
    axes[0].plot(lims, lims, "r--", label="Perfect prediction")
    axes[0].set_xlabel("Actual price ($)")
    axes[0].set_ylabel("Predicted price ($)")
    axes[0].set_title(f"Actual vs predicted - {model_name}")
    axes[0].legend()

    residuals = y_true_d - y_pred_d
    axes[1].hist(residuals, bins=60, color="#F58518", edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Error: actual - predicted ($)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Distribution of prediction errors")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "03_predictions.png", dpi=150)
    plt.close(fig)


def plot_importance(importances: pd.Series, model_name: str) -> None:
    importances = importances.sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(importances.index, importances.values * DOLLARS_PER_UNIT, color="#54A24B")
    ax.set_xlabel("Increase in test RMSE ($) when the feature is shuffled")
    ax.set_title(f"Permutation feature importance - {model_name}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "04_feature_importance.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Evaluation helper
# --------------------------------------------------------------------------
def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
    }


# --------------------------------------------------------------------------
# 4. Main pipeline
# --------------------------------------------------------------------------
def main(quick: bool = False) -> None:
    start = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    cv_folds = 3 if quick else 5
    n_trees = 60 if quick else 150
    search_iters = 6 if quick else 20

    # --- data ---
    df = clean_data(load_data())
    plot_eda(df)

    X = add_features(df)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows | Features: {len(FEATURES)}")

    # --- baseline models (compared with cross-validation on the TRAIN set only) ---
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=n_trees, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    cv_rmse = {}
    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train, cv=cv_folds,
            scoring="neg_root_mean_squared_error", n_jobs=1,
        )
        cv_rmse[name] = -scores.mean()
        print(f"  [CV] {name:<20} RMSE = ${cv_rmse[name] * DOLLARS_PER_UNIT:,.0f}")
        model.fit(X_train, y_train)

    # --- hyperparameter tuning of gradient boosting ---
    print(f"Tuning Gradient Boosting ({search_iters} random configurations)...")
    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        param_distributions={
            "learning_rate": [0.03, 0.05, 0.1, 0.2],
            "max_iter": [200, 400, 600],
            "max_leaf_nodes": [15, 31, 63],
            "min_samples_leaf": [10, 20, 40],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
        n_iter=search_iters,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    tuned_name = "Gradient Boosting (tuned)"
    models[tuned_name] = search.best_estimator_
    cv_rmse[tuned_name] = -search.best_score_
    print(f"  Best parameters: {search.best_params_}")
    print(f"  [CV] {tuned_name:<20} RMSE = ${cv_rmse[tuned_name] * DOLLARS_PER_UNIT:,.0f}")

    # --- final report on the untouched test set ---
    rows = []
    for name, model in models.items():
        m = evaluate(model, X_test, y_test)
        rows.append({
            "Model": name,
            "CV RMSE ($)": round(cv_rmse[name] * DOLLARS_PER_UNIT),
            "Test RMSE ($)": round(m["rmse"] * DOLLARS_PER_UNIT),
            "Test MAE ($)": round(m["mae"] * DOLLARS_PER_UNIT),
            "Test R2": round(m["r2"], 3),
        })
    results = pd.DataFrame(rows).sort_values("CV RMSE ($)").reset_index(drop=True)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(results)

    # The best model is chosen by cross-validation, NOT by looking at the test set.
    best_name = results.loc[0, "Model"]
    best_model = models[best_name]
    best_metrics = evaluate(best_model, X_test, y_test)
    plot_predictions(y_test.values, best_model.predict(X_test), best_name)

    # --- which features matter? ---
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    importances = pd.Series(perm.importances_mean, index=FEATURES)
    plot_importance(importances, best_name)

    # --- save everything ---
    joblib.dump({"model": best_model, "name": best_name, "features": FEATURES},
                MODELS_DIR / "best_model.joblib")
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump({
            "best_model": best_name,
            "test_rmse_usd": round(best_metrics["rmse"] * DOLLARS_PER_UNIT),
            "test_mae_usd": round(best_metrics["mae"] * DOLLARS_PER_UNIT),
            "test_r2": round(best_metrics["r2"], 4),
            "best_params": {k: (v.item() if hasattr(v, "item") else v)
                            for k, v in search.best_params_.items()},
            "top_features": importances.sort_values(ascending=False).head(5).round(4).to_dict(),
        }, f, indent=2)

    print("\n" + "=" * 70)
    print(results.to_string(index=False))
    print("=" * 70)
    print(f"Best model: {best_name}")
    print(f"Test RMSE: ${best_metrics['rmse'] * DOLLARS_PER_UNIT:,.0f} | "
          f"MAE: ${best_metrics['mae'] * DOLLARS_PER_UNIT:,.0f} | R2: {best_metrics['r2']:.3f}")
    print("Top features:", ", ".join(importances.sort_values(ascending=False).head(3).index))
    print(f"Done in {time.time() - start:.0f}s. See the 'results/' folder.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="faster run with less cross-validation/tuning")
    main(quick=parser.parse_args().quick)
