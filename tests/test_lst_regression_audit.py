import numpy as np
import pandas as pd
import pytest

from app.services.lst_regression_audit import (
    SEASONAL_FEATURES,
    build_grouped_splits,
    evaluate_grouped_cv,
    evaluate_spatiotemporal_holdout,
    build_temporal_date_splits,
    evaluate_temporal_cv,
    prepare_audit_dataset,
    split_development_and_reserved_dates,
    summarize_feature_importance,
    summarize_ridge_coefficients,
)


def _sample_dataset(num_dates=12):
    rows = []
    timestamps = pd.date_range(
        "2026-01-01T05:30:00Z",
        periods=num_dates,
        freq="15D",
    )

    for date_index, timestamp in enumerate(timestamps):
        for area_index, area in enumerate(("Area A", "Area B")):
            temperature = 25 + date_index * 0.7 + area_index
            vegetation = 15 + area_index * 12 + date_index * 0.2
            rows.append({
                "sample_id": f"sample-{date_index}-{area_index}",
                "city": "Test City",
                "area_name": area,
                "observation_datetime": timestamp.isoformat(),
                "target_lst_c": (
                    20 + temperature * 0.45
                    - vegetation * 0.08
                    + date_index * 0.1
                ),
                "lst_valid_pixel_percentage": (
                    100.0 if area_index == 0 else 85.0
                ),
                "temperature": temperature,
                "humidity": 55 + date_index % 4,
                "wind_speed": 2 + area_index * 0.5,
                "vegetation": vegetation,
                "built_up_density": 60 + area_index * 8,
            })

    return pd.DataFrame(rows)


def test_prepare_audit_dataset_adds_cyclic_season_features():
    prepared = prepare_audit_dataset(_sample_dataset())

    assert {"date", "doy_sin", "doy_cos"}.issubset(prepared.columns)
    assert prepared["doy_sin"].between(-1, 1).all()
    assert prepared["doy_cos"].between(-1, 1).all()
    assert len(prepared) == 24


def test_prepare_audit_dataset_rejects_duplicate_sample_ids():
    data = _sample_dataset()
    data.loc[1, "sample_id"] = data.loc[0, "sample_id"]

    with pytest.raises(ValueError, match="duplicate"):
        prepare_audit_dataset(data)


def test_prepare_audit_dataset_rejects_missing_required_columns():
    data = _sample_dataset().drop(columns=["wind_speed"])

    with pytest.raises(ValueError, match="wind_speed"):
        prepare_audit_dataset(data)


def test_prepare_audit_dataset_rejects_invalid_coverage():
    data = _sample_dataset()
    data.loc[0, "lst_valid_pixel_percentage"] = 120

    with pytest.raises(ValueError, match="between 0 and 100"):
        prepare_audit_dataset(data)


def test_reserved_dates_do_not_overlap_development_dates():
    prepared = prepare_audit_dataset(_sample_dataset())
    development, reserved = split_development_and_reserved_dates(
        prepared,
        holdout_dates=2,
    )

    assert len(reserved) == 4
    assert reserved["date"].nunique() == 2
    assert len(development) == 20
    assert set(development["date"]).isdisjoint(set(reserved["date"]))


def test_temporal_folds_keep_each_acquisition_date_intact():
    prepared = prepare_audit_dataset(_sample_dataset())
    development, _ = split_development_and_reserved_dates(
        prepared,
        holdout_dates=2,
    )

    folds = build_temporal_date_splits(development, n_splits=3)

    assert len(folds) == 3
    for train_dates, validation_dates in folds:
        assert train_dates
        assert validation_dates
        assert max(train_dates) < min(validation_dates)
        assert train_dates.isdisjoint(validation_dates)



def test_grouped_splits_keep_each_neighbourhood_out_of_training():
    data = _sample_dataset(num_dates=8)
    prepared = prepare_audit_dataset(data)

    folds = build_grouped_splits(
        prepared,
        group_columns=("city", "area_name"),
        n_splits=2,
    )

    assert len(folds) == 2
    for train_indices, validation_indices, train_groups, validation_groups in folds:
        assert train_indices
        assert validation_indices
        assert train_groups
        assert validation_groups
        assert train_groups.isdisjoint(validation_groups)


def test_grouped_cv_evaluates_all_models_on_unseen_neighbourhoods():
    prepared = prepare_audit_dataset(_sample_dataset(num_dates=8))

    metrics = evaluate_grouped_cv(
        prepared,
        group_columns=("city", "area_name"),
        n_splits=2,
        coverage_threshold=80,
    )

    assert len(metrics) == 6
    assert set(metrics["model"]) == {
        "Mean Baseline",
        "Ridge Seasonal",
        "RF Seasonal",
    }
    assert (metrics["train_groups"] == 1).all()
    assert (metrics["validation_groups"] == 1).all()
    assert (metrics["train_rows"] > 0).all()
    assert (metrics["validation_rows"] > 0).all()



def test_spatiotemporal_holdout_keeps_groups_and_dates_disjoint():
    prepared = prepare_audit_dataset(_sample_dataset(num_dates=12))

    metrics = evaluate_spatiotemporal_holdout(
        prepared,
        holdout_dates=2,
        group_columns=("city", "area_name"),
        coverage_threshold=80,
    )

    group_metrics = metrics[metrics["aggregation"] == "group"]
    pooled_metrics = metrics[metrics["aggregation"] == "pooled"]

    assert group_metrics["held_out_group"].nunique() == 2
    assert len(group_metrics) == 2 * 3
    assert len(pooled_metrics) == 3
    assert set(metrics["model"]) == {
        "Mean Baseline",
        "Ridge Seasonal",
        "RF Seasonal",
    }
    assert (group_metrics["train_max_date"] < group_metrics["validation_min_date"]).all()
    assert (group_metrics["train_rows"] > 0).all()
    assert (group_metrics["validation_rows"] > 0).all()
    assert (pooled_metrics["validation_rows"] == group_metrics.groupby("model")["validation_rows"].sum().values).all()
    assert pooled_metrics["R2"].notna().all()


def test_spatiotemporal_city_holdout_uses_unseen_cities():
    data = _sample_dataset(num_dates=10)
    data["city"] = data["area_name"].map({
        "Area A": "City A",
        "Area B": "City B",
    })
    prepared = prepare_audit_dataset(data)

    metrics = evaluate_spatiotemporal_holdout(
        prepared,
        holdout_dates=2,
        group_columns=("city",),
        coverage_threshold=80,
    )

    group_metrics = metrics[metrics["aggregation"] == "group"]
    pooled_metrics = metrics[metrics["aggregation"] == "pooled"]

    assert group_metrics["held_out_group"].nunique() == 2
    assert len(pooled_metrics) == 3
    assert (group_metrics["train_max_date"] < group_metrics["validation_min_date"]).all()
    assert (group_metrics["train_rows"] > 0).all()
    assert (pooled_metrics["validation_rows"] > 0).all()
    assert (pooled_metrics["validation_groups"] == 2).all()



def test_spatiotemporal_holdout_rejects_too_many_reserved_dates():
    prepared = prepare_audit_dataset(_sample_dataset(num_dates=4))

    with pytest.raises(ValueError, match="more unique dates"):
        evaluate_spatiotemporal_holdout(
            prepared,
            holdout_dates=4,
            group_columns=("city", "area_name"),
        )



def test_grouped_cv_rejects_missing_grouping_columns():
    prepared = prepare_audit_dataset(_sample_dataset())

    with pytest.raises(ValueError, match="grouping columns"):
        build_grouped_splits(
            prepared,
            group_columns=("region",),
            n_splits=2,
        )



def test_temporal_audit_returns_metrics_importance_and_coefficients():
    prepared = prepare_audit_dataset(_sample_dataset())
    development, _ = split_development_and_reserved_dates(
        prepared,
        holdout_dates=2,
    )

    result = evaluate_temporal_cv(
        development,
        n_splits=3,
        coverage_threshold=80,
        permutation_repeats=2,
        calculate_importance=True,
    )

    assert set(result["fold_metrics"]["model"]) == {
        "Mean Baseline",
        "Ridge Seasonal",
        "RF Seasonal",
    }
    assert len(result["fold_metrics"]) == 9
    assert set(result["permutation_importance"]["feature"]) == set(
        SEASONAL_FEATURES
    )
    assert len(result["ridge_coefficients"]) == 3 * len(SEASONAL_FEATURES)

    importance_summary = summarize_feature_importance(
        result["permutation_importance"]
    )
    coefficient_summary = summarize_ridge_coefficients(
        result["ridge_coefficients"]
    )
    assert not importance_summary.empty
    assert not coefficient_summary.empty


def test_temporal_audit_applies_coverage_filter_without_changing_dates():
    prepared = prepare_audit_dataset(_sample_dataset())
    development, _ = split_development_and_reserved_dates(
        prepared,
        holdout_dates=2,
    )

    result = evaluate_temporal_cv(
        development,
        n_splits=3,
        coverage_threshold=95,
        calculate_importance=False,
    )

    assert (result["fold_metrics"]["train_rows"] < 20).all()
    assert (result["fold_metrics"]["validation_rows"] > 0).all()
    assert result["permutation_importance"].empty


def test_temporal_audit_rejects_impossible_coverage_threshold():
    prepared = prepare_audit_dataset(_sample_dataset())
    development, _ = split_development_and_reserved_dates(
        prepared,
        holdout_dates=2,
    )

    with pytest.raises(ValueError, match="between 0 and 100"):
        evaluate_temporal_cv(
            development,
            coverage_threshold=101,
        )

@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("humidity", 101),
        ("humidity", -1),
        ("wind_speed", -0.1),
        ("vegetation", 101),
        ("vegetation", -1),
        ("built_up_density", 101),
        ("built_up_density", -1),
    ],
)
def test_prepare_audit_dataset_rejects_invalid_feature_ranges(
    column, value
):
    data = _sample_dataset()
    data.loc[0, column] = value

    with pytest.raises(ValueError, match=column):
        prepare_audit_dataset(data)