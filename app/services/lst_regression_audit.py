"""Robustness checks for the experimental Landsat LST regression dataset.

This module deliberately keeps the LST regression experiment separate from
the synthetic human heat-risk classification prototype.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "vegetation",
    "built_up_density",
]
SEASONAL_FEATURES = BASE_FEATURES + ["doy_sin", "doy_cos"]
TARGET_COLUMN = "target_lst_c"
DEFAULT_COVERAGE_THRESHOLDS = (20.0, 50.0, 80.0, 90.0, 95.0)

REQUIRED_COLUMNS = [
    "sample_id",
    "city",
    "area_name",
    "observation_datetime",
    TARGET_COLUMN,
    "lst_valid_pixel_percentage",
    *BASE_FEATURES,
]


def prepare_audit_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the modelling inputs and add cyclic day-of-year features."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("Dataset is empty.")

    missing = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )

    prepared = data.copy()

    if prepared["sample_id"].isna().any():
        raise ValueError("sample_id contains missing values.")
    if prepared["sample_id"].duplicated().any():
        raise ValueError("sample_id contains duplicate values.")

    timestamps = pd.to_datetime(
        prepared["observation_datetime"], utc=True, errors="coerce"
    )
    if timestamps.isna().any():
        raise ValueError(
            "observation_datetime contains invalid or missing timestamps."
        )

    numeric_columns = [
        TARGET_COLUMN,
        "lst_valid_pixel_percentage",
        *BASE_FEATURES,
    ]
    for column in numeric_columns:
        prepared[column] = pd.to_numeric(
            prepared[column], errors="coerce"
        )
        values = prepared[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"{column} contains missing or non-finite values."
            )

        coverage = prepared["lst_valid_pixel_percentage"]
    if not coverage.between(0, 100).all():
        raise ValueError(
            "lst_valid_pixel_percentage must be between 0 and 100."
        )

    percentage_columns = [
        "humidity",
        "vegetation",
        "built_up_density",
    ]

    for column in percentage_columns:
        if not prepared[column].between(0, 100).all():
            raise ValueError(
                f"{column} must be between 0 and 100."
            )

    if (prepared["wind_speed"] < 0).any():
        raise ValueError("wind_speed cannot be negative.")

    prepared["observation_datetime"] = timestamps
    prepared["date"] = timestamps.dt.date
    day_of_year = timestamps.dt.day_of_year.astype(float)
    prepared["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    prepared["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    if prepared[["city", "area_name"]].isna().any().any():
        raise ValueError("city and area_name must not contain missing values.")

    return prepared.sort_values(
        ["date", "sample_id"], kind="stable"
    ).reset_index(drop=True)


def split_development_and_reserved_dates(
    data: pd.DataFrame,
    holdout_dates: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set aside the latest acquisition dates before development CV."""
    if holdout_dates < 1:
        raise ValueError("holdout_dates must be at least 1.")

    dates = sorted(data["date"].unique())
    if len(dates) <= holdout_dates:
        raise ValueError(
            "There must be more unique acquisition dates than reserved dates."
        )

    reserved = set(dates[-holdout_dates:])
    development = data[~data["date"].isin(reserved)].copy()
    reserved_data = data[data["date"].isin(reserved)].copy()

    if set(development["date"]) & set(reserved_data["date"]):
        raise RuntimeError("Development and reserved dates overlap.")

    return development.reset_index(drop=True), reserved_data.reset_index(drop=True)


def build_temporal_date_splits(
    data: pd.DataFrame,
    n_splits: int = 3,
) -> list[tuple[set, set]]:
    """Create expanding-window folds while keeping each date intact."""
    dates = np.array(sorted(data["date"].unique()), dtype=object)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if len(dates) <= n_splits:
        raise ValueError(
            "Not enough unique dates for the requested temporal folds."
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    return [
        (set(dates[train_idx]), set(dates[valid_idx]))
        for train_idx, valid_idx in splitter.split(dates)
    ]



def build_grouped_splits(
    data: pd.DataFrame,
    group_columns=("city", "area_name"),
    n_splits: int = 4,
) -> list[tuple[list[int], list[int], set[str], set[str]]]:
    """Build deterministic folds that keep each spatial group in one side.

    With ("city", "area_name"), validation neighbourhoods are entirely unseen
    during training. With ("city",), each validation fold is an unseen city.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("Dataset is empty.")

    if isinstance(group_columns, str):
        group_columns = (group_columns,)
    else:
        group_columns = tuple(group_columns)

    if not group_columns:
        raise ValueError("At least one grouping column is required.")

    missing = [column for column in group_columns if column not in data.columns]
    if missing:
        raise ValueError(
            "Dataset is missing grouping columns: " + ", ".join(missing)
        )
    if data[list(group_columns)].isna().any().any():
        raise ValueError("Grouping columns must not contain missing values.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    groups = data[list(group_columns)].astype(str).agg(" | ".join, axis=1)
    unique_group_count = int(groups.nunique())
    if unique_group_count < n_splits:
        raise ValueError(
            f"Need at least {n_splits} unique groups; found {unique_group_count}."
        )

    splitter = GroupKFold(n_splits=n_splits)
    folds = []
    for train_indices, validation_indices in splitter.split(
        data, groups=groups.to_numpy()
    ):
        train_groups = set(groups.iloc[train_indices])
        validation_groups = set(groups.iloc[validation_indices])

        if train_groups & validation_groups:
            raise RuntimeError("Grouped fold contains overlapping spatial groups.")

        folds.append((
            train_indices.tolist(),
            validation_indices.tolist(),
            train_groups,
            validation_groups,
        ))

    return folds


def evaluate_grouped_cv(
    development: pd.DataFrame,
    group_columns=("city", "area_name"),
    n_splits: int = 4,
    coverage_threshold: float = 20.0,
) -> pd.DataFrame:
    """Evaluate the regression models on entirely held-out spatial groups.

    This measures transfer to unseen neighbourhoods or cities. It is a spatial
    diagnostic, not a forward-in-time test: acquisition dates can overlap
    between training and validation groups.
    """
    if not 0 <= coverage_threshold <= 100:
        raise ValueError("coverage_threshold must be between 0 and 100.")

    folds = build_grouped_splits(
        development,
        group_columns=group_columns,
        n_splits=n_splits,
    )
    fold_rows = []

    for fold_number, (
        train_indices,
        validation_indices,
        train_groups,
        validation_groups,
    ) in enumerate(folds, start=1):
        training = development.iloc[train_indices]
        validation = development.iloc[validation_indices]

        training = training[
            training["lst_valid_pixel_percentage"] >= coverage_threshold
        ]
        validation = validation[
            validation["lst_valid_pixel_percentage"] >= coverage_threshold
        ]

        if training.empty or validation.empty:
            raise ValueError(
                f"Coverage threshold {coverage_threshold:g}% leaves an "
                f"empty train/validation partition in grouped fold {fold_number}."
            )

        X_train = training[SEASONAL_FEATURES]
        X_valid = validation[SEASONAL_FEATURES]
        y_train = training[TARGET_COLUMN]
        y_valid = validation[TARGET_COLUMN]

        for model_name, model in _new_models().items():
            model.fit(X_train, y_train)
            prediction = model.predict(X_valid)
            fold_rows.append({
                "fold": fold_number,
                "model": model_name,
                "group_columns": ", ".join(group_columns)
                if not isinstance(group_columns, str)
                else group_columns,
                "train_groups": len(train_groups),
                "validation_groups": len(validation_groups),
                "train_rows": len(training),
                "validation_rows": len(validation),
                **_regression_metrics(y_valid, prediction),
            })

    return pd.DataFrame(fold_rows)



def evaluate_spatiotemporal_holdout(
    data: pd.DataFrame,
    holdout_dates: int = 7,
    group_columns=("city", "area_name"),
    coverage_threshold: float = 20.0,
) -> pd.DataFrame:
    """Test later observations from groups excluded completely from training.

    Training rows must be both earlier than the reserved date window and from
    a different spatial group. Validation rows must belong to the held-out
    group and fall inside the latest date window. This tests joint spatial and
    temporal transfer. The result remains exploratory when the reserved dates
    have already been inspected during model development.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("Dataset is empty.")
    if holdout_dates < 1:
        raise ValueError("holdout_dates must be at least 1.")
    if not 0 <= coverage_threshold <= 100:
        raise ValueError("coverage_threshold must be between 0 and 100.")

    if isinstance(group_columns, str):
        group_columns = (group_columns,)
    else:
        group_columns = tuple(group_columns)
    if not group_columns:
        raise ValueError("At least one grouping column is required.")

    required = {"date", "lst_valid_pixel_percentage", *group_columns}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )
    if data[list(group_columns)].isna().any().any():
        raise ValueError("Grouping columns must not contain missing values.")

    dates = sorted(data["date"].dropna().unique())
    if data["date"].isna().any():
        raise ValueError("date contains missing values.")
    if len(dates) <= holdout_dates:
        raise ValueError(
            "There must be more unique dates than reserved holdout dates."
        )

    reserved_dates = set(dates[-holdout_dates:])
    first_reserved_date = min(reserved_dates)
    groups = data[list(group_columns)].astype(str).agg(" | ".join, axis=1)

    fold_rows = []
    skipped_groups = []
    pooled_targets = {}
    pooled_predictions = {}
    candidate_groups = sorted(groups[data["date"].isin(reserved_dates)].unique())

    for held_out_group in candidate_groups:
        training = data[
            (data["date"] < first_reserved_date)
            & (groups != held_out_group)
            & (data["lst_valid_pixel_percentage"] >= coverage_threshold)
        ]
        validation = data[
            data["date"].isin(reserved_dates)
            & (groups == held_out_group)
            & (data["lst_valid_pixel_percentage"] >= coverage_threshold)
        ]

        if training.empty or validation.empty:
            skipped_groups.append(held_out_group)
            continue

        if groups.loc[training.index].eq(held_out_group).any():
            raise RuntimeError("Held-out spatial group leaked into training.")
        if set(training["date"]) & set(validation["date"]):
            raise RuntimeError("Spatiotemporal holdout contains overlapping dates.")
        if max(training["date"]) >= min(validation["date"]):
            raise RuntimeError("Training dates must precede validation dates.")

        X_train = training[SEASONAL_FEATURES]
        X_valid = validation[SEASONAL_FEATURES]
        y_train = training[TARGET_COLUMN]
        y_valid = validation[TARGET_COLUMN]

        for model_name, model in _new_models().items():
            model.fit(X_train, y_train)
            prediction = model.predict(X_valid)
            pooled_targets.setdefault(model_name, []).extend(
                y_valid.to_numpy(dtype=float).tolist()
            )
            pooled_predictions.setdefault(model_name, []).extend(
                np.asarray(prediction, dtype=float).tolist()
            )
            fold_rows.append({
                "aggregation": "group",
                "held_out_group": held_out_group,
                "group_columns": ", ".join(group_columns),
                "model": model_name,
                "train_groups": int(groups.loc[training.index].nunique()),
                "train_rows": len(training),
                "validation_rows": len(validation),
                "train_max_date": max(training["date"]),
                "validation_min_date": min(validation["date"]),
                "validation_max_date": max(validation["date"]),
                **_regression_metrics(y_valid, prediction),
            })

    if not fold_rows:
        raise ValueError(
            "No spatial groups had both eligible historical training rows "
            "and observations in the reserved recent-date window."
        )

    # Each observation appears once in the pooled result, predicted by a
    # model that has never seen its spatial group and has only earlier dates.
    # Pooling is more interpretable than averaging per-group R² values when
    # some groups have only one validation observation.
    pooled_rows = []
    for model_name in pooled_targets:
        actual = np.asarray(pooled_targets[model_name], dtype=float)
        predicted = np.asarray(pooled_predictions[model_name], dtype=float)
        pooled_rows.append({
            "aggregation": "pooled",
            "held_out_group": "ALL HELD-OUT GROUPS",
            "group_columns": ", ".join(group_columns),
            "model": model_name,
            "train_groups": np.nan,
            "validation_groups": len(
                set(candidate_groups) - set(skipped_groups)
            ),
            "train_rows": np.nan,
            "validation_rows": len(actual),
            "train_max_date": None,
            "validation_min_date": min(reserved_dates),
            "validation_max_date": max(reserved_dates),
            **_regression_metrics(actual, predicted),
        })

    result = pd.concat(
        [pd.DataFrame(fold_rows), pd.DataFrame(pooled_rows)],
        ignore_index=True,
    )
    result.attrs["reserved_dates"] = sorted(reserved_dates)
    result.attrs["skipped_groups"] = skipped_groups
    return result


def _new_models() -> dict:
    return {
        "Mean Baseline": DummyRegressor(strategy="mean"),
        "Ridge Seasonal": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "RF Seasonal": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=42,
            n_jobs=-1,
        ),
    }


def _regression_metrics(actual, predicted) -> dict:
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": (
            float(r2_score(actual, predicted))
            if len(actual) >= 2 and np.unique(actual).size > 1
            else float("nan")
        ),
    }


def evaluate_temporal_cv(
    development: pd.DataFrame,
    n_splits: int = 3,
    coverage_threshold: float = 20.0,
    permutation_repeats: int = 20,
    calculate_importance: bool = False,
) -> dict:
    """Evaluate models on expanding date folds, optionally auditing Ridge."""
    if not 0 <= coverage_threshold <= 100:
        raise ValueError("coverage_threshold must be between 0 and 100.")
    if permutation_repeats < 1 and calculate_importance:
        raise ValueError("permutation_repeats must be at least 1.")

    date_splits = build_temporal_date_splits(development, n_splits)
    fold_rows = []
    importance_rows = []
    coefficient_rows = []

    for fold_number, (train_dates, valid_dates) in enumerate(
        date_splits, start=1
    ):
        training = development[
            development["date"].isin(train_dates)
            & (
                development["lst_valid_pixel_percentage"]
                >= coverage_threshold
            )
        ]
        validation = development[
            development["date"].isin(valid_dates)
            & (
                development["lst_valid_pixel_percentage"]
                >= coverage_threshold
            )
        ]

        if training.empty or validation.empty:
            raise ValueError(
                f"Coverage threshold {coverage_threshold:g}% leaves an "
                f"empty train/validation partition in fold {fold_number}."
            )
        if set(training["date"]) & set(validation["date"]):
            raise RuntimeError("Temporal fold contains overlapping dates.")

        X_train = training[SEASONAL_FEATURES]
        X_valid = validation[SEASONAL_FEATURES]
        y_train = training[TARGET_COLUMN]
        y_valid = validation[TARGET_COLUMN]

        for model_name, model in _new_models().items():
            model.fit(X_train, y_train)
            prediction = model.predict(X_valid)

            fold_rows.append({
                "fold": fold_number,
                "model": model_name,
                "coverage_threshold": float(coverage_threshold),
                "train_rows": len(training),
                "validation_rows": len(validation),
                "train_dates": len(train_dates),
                "validation_dates": len(valid_dates),
                **_regression_metrics(y_valid, prediction),
            })

            if model_name == "Ridge Seasonal":
                ridge = model.named_steps["ridge"]
                for feature, coefficient in zip(
                    SEASONAL_FEATURES, ridge.coef_
                ):
                    coefficient_rows.append({
                        "fold": fold_number,
                        "feature": feature,
                        "standardized_coefficient": float(coefficient),
                    })

                if calculate_importance:
                    importance = permutation_importance(
                        model,
                        X_valid,
                        y_valid,
                        scoring="neg_mean_absolute_error",
                        n_repeats=permutation_repeats,
                        random_state=42 + fold_number,
                        n_jobs=1,
                    )
                    for feature, mean_value, std_value in zip(
                        SEASONAL_FEATURES,
                        importance.importances_mean,
                        importance.importances_std,
                    ):
                        importance_rows.append({
                            "fold": fold_number,
                            "feature": feature,
                            "mae_increase_c": float(mean_value),
                            "permutation_std_c": float(std_value),
                        })

    return {
        "fold_metrics": pd.DataFrame(fold_rows),
        "permutation_importance": pd.DataFrame(importance_rows),
        "ridge_coefficients": pd.DataFrame(coefficient_rows),
    }


def summarize_fold_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize fold-level metrics without weighting larger folds more."""
    return (
        fold_metrics.groupby("model")[["MAE", "RMSE", "R2"]]
        .agg(["mean", "std"])
        .round(3)
    )


def summarize_feature_importance(
    importance_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize exploratory, fold-based permutation importance."""
    if importance_rows.empty:
        return pd.DataFrame(
            columns=["mean_mae_increase_c", "fold_std_c"]
        )

    return (
        importance_rows.groupby("feature")["mae_increase_c"]
        .agg(
            mean_mae_increase_c="mean",
            fold_std_c="std",
        )
        .sort_values("mean_mae_increase_c", ascending=False)
        .round(3)
    )


def summarize_ridge_coefficients(
    coefficient_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Show standardized coefficient magnitude and sign consistency."""
    if coefficient_rows.empty:
        return pd.DataFrame(
            columns=["mean_coefficient", "fold_std", "sign_consistency"]
        )

    def sign_consistency(values):
        signs = np.sign(values)
        nonzero = signs[signs != 0]
        if nonzero.size == 0:
            return 0.0
        return float(max(
            np.mean(nonzero > 0),
            np.mean(nonzero < 0),
        ))

    summary = coefficient_rows.groupby("feature")[
        "standardized_coefficient"
    ].agg(
        mean_coefficient="mean",
        fold_std="std",
    )
    summary["sign_consistency"] = coefficient_rows.groupby(
        "feature"
    )["standardized_coefficient"].apply(sign_consistency)

    return summary.sort_values(
        "mean_coefficient", key=lambda values: values.abs(),
        ascending=False,
    ).round(3)
