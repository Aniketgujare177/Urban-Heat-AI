"""Run robustness checks for the experimental LST regression model.

Run from the repository root:
    python -m models.audit_lst_regression
"""

import argparse
from pathlib import Path

import pandas as pd

from app.services.lst_regression_audit import (
    DEFAULT_COVERAGE_THRESHOLDS,
    SEASONAL_FEATURES,
    TARGET_COLUMN,
    evaluate_temporal_cv,
    evaluate_grouped_cv,
    evaluate_spatiotemporal_holdout,
    prepare_audit_dataset,
    split_development_and_reserved_dates,
    summarize_feature_importance,
    summarize_fold_metrics,
    summarize_ridge_coefficients,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "real_world_training_data.csv"


def _thresholds(values):
    parsed = tuple(float(value) for value in values)
    if not parsed:
        raise argparse.ArgumentTypeError(
            "At least one coverage threshold is required."
        )
    if any(value < 0 or value > 100 for value in parsed):
        raise argparse.ArgumentTypeError(
            "Coverage thresholds must be between 0 and 100."
        )
    return tuple(sorted(set(parsed)))


def run_audit(
    input_path=DEFAULT_INPUT,
    holdout_dates=7,
    n_splits=3,
    permutation_repeats=20,
    coverage_thresholds=DEFAULT_COVERAGE_THRESHOLDS,
):
    """Run the audit and print reproducible summaries."""
    raw = pd.read_csv(input_path)
    data = prepare_audit_dataset(raw)

    development, reserved = split_development_and_reserved_dates(
        data,
        holdout_dates=holdout_dates,
    )

    print("=" * 72)
    print("URBAN HEAT AI - LST REGRESSION ROBUSTNESS AUDIT")
    print("=" * 72)
    print(f"Input CSV: {input_path}")
    print(f"Total observations: {len(data)}")
    print(f"Cities: {data['city'].nunique()}")
    print(f"Neighbourhoods: {data[['city', 'area_name']].drop_duplicates().shape[0]}")
    print(f"Unique acquisition dates: {data['date'].nunique()}")
    print(f"Development observations: {len(development)}")
    print(f"Development dates: {development['date'].nunique()}")
    print(f"Reserved recent observations: {len(reserved)}")
    print(
        "Reserved date range: "
        f"{min(reserved['date'])} to {max(reserved['date'])}"
    )
    print(f"Target: {TARGET_COLUMN}")
    print(f"Features: {', '.join(SEASONAL_FEATURES)}")

    print("\nNOTE: The reserved dates were inspected in earlier experiments.")
    print(
        "They are kept out of this audit's cross-validation, but are not "
        "an untouched external test set."
    )

    base_threshold = 20.0
    if base_threshold not in coverage_thresholds:
        evaluation_thresholds = (base_threshold, *coverage_thresholds)
    else:
        evaluation_thresholds = coverage_thresholds

    audit_results = {}
    for threshold in evaluation_thresholds:
        calculate_importance = threshold == base_threshold
        result = evaluate_temporal_cv(
            development,
            n_splits=n_splits,
            coverage_threshold=threshold,
            permutation_repeats=permutation_repeats,
            calculate_importance=calculate_importance,
        )
        audit_results[threshold] = result

    base = audit_results[base_threshold]

    print("\n" + "=" * 72)
    print(f"TEMPORAL CROSS-VALIDATION AT {base_threshold:.0f}% MINIMUM COVERAGE")
    print("=" * 72)
    print("\nFold metrics:")
    print(
        base["fold_metrics"][
            [
                "fold", "model", "train_rows", "validation_rows",
                "train_dates", "validation_dates", "MAE", "RMSE", "R2"
            ]
        ].round(3).to_string(index=False)
    )
    print("\nMean and standard deviation across folds:")
    print(summarize_fold_metrics(base["fold_metrics"]))

    print("\n" + "=" * 72)
    print("RIDGE SEASONAL - EXPLORATORY FEATURE IMPORTANCE")
    print("=" * 72)
    print(
        summarize_feature_importance(
            base["permutation_importance"]
        ).to_string()
    )
    print(
        "\nImportance is the increase in validation MAE after permuting one "
        "feature. Correlated inputs can share or mask importance; this is "
        "not a causal effect."
    )

    print("\n" + "=" * 72)
    print("RIDGE SEASONAL - COEFFICIENT STABILITY")
    print("=" * 72)
    print(summarize_ridge_coefficients(
        base["ridge_coefficients"]
    ).to_string())
    print(
        "\nCoefficients are measured per standardized feature. "
        "Sign consistency is the fraction of non-zero fold coefficients "
        "that share the majority sign."
    )

    print("\n" + "=" * 72)
    print("SPATIAL GENERALIZATION — HELD-OUT NEIGHBOURHOODS")
    print("=" * 72)
    neighbourhood_count = development[["city", "area_name"]].drop_duplicates().shape[0]
    neighbourhood_splits = min(4, neighbourhood_count)
    if neighbourhood_splits >= 2:
        neighbourhood_metrics = evaluate_grouped_cv(
            development,
            group_columns=("city", "area_name"),
            n_splits=neighbourhood_splits,
            coverage_threshold=base_threshold,
        )
        print(
            f"Groups: {neighbourhood_count} neighbourhoods; "
            f"{neighbourhood_splits} grouped folds"
        )
        print(neighbourhood_metrics.round(3).to_string(index=False))
        print("\nMean and standard deviation across folds:")
        print(summarize_fold_metrics(neighbourhood_metrics))
    else:
        print("Skipped: at least two neighbourhood groups are required.")

    print("\n" + "=" * 72)
    print("SPATIAL GENERALIZATION — HELD-OUT CITIES")
    print("=" * 72)
    city_count = development["city"].nunique()
    city_splits = min(4, city_count)
    if city_splits >= 2:
        city_metrics = evaluate_grouped_cv(
            development,
            group_columns=("city",),
            n_splits=city_splits,
            coverage_threshold=base_threshold,
        )
        print(
            f"Groups: {city_count} cities; {city_splits} leave-city-out folds"
        )
        print(city_metrics.round(3).to_string(index=False))
        print("\nMean and standard deviation across folds:")
        print(summarize_fold_metrics(city_metrics))
    else:
        print("Skipped: at least two city groups are required.")

    print(
        "\nSpatial grouped validation holds out all rows for a neighbourhood "
        "or city. Acquisition dates can still overlap across spatial groups, "
        "so interpret it as a spatial-transfer diagnostic, not a future-time test."
    )

    print("\n" + "=" * 72)
    print("JOINT SPATIOTEMPORAL HOLDOUT — UNSEEN NEIGHBOURHOODS")
    print("=" * 72)
    neighbourhood_holdout = evaluate_spatiotemporal_holdout(
        data,
        holdout_dates=holdout_dates,
        group_columns=("city", "area_name"),
        coverage_threshold=base_threshold,
    )
    neighbourhood_group_metrics = neighbourhood_holdout[
        neighbourhood_holdout["aggregation"] == "group"
    ]
    eligible_neighbourhood_count = neighbourhood_group_metrics[
        "held_out_group"
    ].nunique()
    print(
        f"Eligible neighbourhoods: {eligible_neighbourhood_count}; "
        f"reserved dates: {len(neighbourhood_holdout.attrs['reserved_dates'])}"
    )
    neighbourhood_pooled_metrics = neighbourhood_holdout[
        neighbourhood_holdout["aggregation"] == "pooled"
    ]
    print("\nPer-neighbourhood metrics (R² is undefined for single-row groups):")
    print(neighbourhood_group_metrics.round(3).to_string(index=False))
    print("\nPooled out-of-sample metrics across held-out neighbourhoods:")
    print(
        neighbourhood_pooled_metrics[
            ["model", "validation_groups", "validation_rows", "MAE", "RMSE", "R2"]
        ].round(3).to_string(index=False)
    )
    if neighbourhood_holdout.attrs["skipped_groups"]:
        print(
            "Skipped groups with insufficient eligible rows: "
            + ", ".join(neighbourhood_holdout.attrs["skipped_groups"])
        )

    print("\n" + "=" * 72)
    print("JOINT SPATIOTEMPORAL HOLDOUT — UNSEEN CITIES")
    print("=" * 72)
    city_holdout = evaluate_spatiotemporal_holdout(
        data,
        holdout_dates=holdout_dates,
        group_columns=("city",),
        coverage_threshold=base_threshold,
    )
    city_group_metrics = city_holdout[
        city_holdout["aggregation"] == "group"
    ]
    eligible_city_count = city_group_metrics["held_out_group"].nunique()
    print(
        f"Eligible cities: {eligible_city_count}; "
        f"reserved dates: {len(city_holdout.attrs['reserved_dates'])}"
    )
    city_pooled_metrics = city_holdout[
        city_holdout["aggregation"] == "pooled"
    ]
    print("\nPer-city metrics:")
    print(city_group_metrics.round(3).to_string(index=False))
    print("\nPooled out-of-sample metrics across held-out cities:")
    print(
        city_pooled_metrics[
            ["model", "validation_groups", "validation_rows", "MAE", "RMSE", "R2"]
        ].round(3).to_string(index=False)
    )
    if city_holdout.attrs["skipped_groups"]:
        print(
            "Skipped cities with insufficient eligible rows: "
            + ", ".join(city_holdout.attrs["skipped_groups"])
        )

    print(
        "\nThis joint diagnostic excludes the held-out group entirely from "
        "training and uses only earlier training dates. The reserved dates "
        "were inspected in earlier experiments, so this is not an untouched "
        "final test set."
    )

    print("\n" + "=" * 72)
    print("LANDSAT COVERAGE THRESHOLD SENSITIVITY")
    print("=" * 72)
    sensitivity_rows = []

    for threshold in evaluation_thresholds:
        result = audit_results[threshold]
        filtered = development[
            development["lst_valid_pixel_percentage"] >= threshold
        ]
        summary = result["fold_metrics"].groupby("model")[
            ["MAE", "RMSE", "R2"]
        ].mean()

        for model_name, metrics in summary.iterrows():
            sensitivity_rows.append({
                "coverage_threshold_pct": threshold,
                "development_rows_retained": len(filtered),
                "development_dates_retained": filtered["date"].nunique(),
                "model": model_name,
                "mean_fold_MAE": metrics["MAE"],
                "mean_fold_RMSE": metrics["RMSE"],
                "mean_fold_R2": metrics["R2"],
            })

    sensitivity = pd.DataFrame(sensitivity_rows)
    print(
        sensitivity.round(3).to_string(index=False)
    )
    print(
        "\nCoverage filtering is a sensitivity analysis, not an automatic "
        "recommendation to discard lower-coverage observations. The same "
        "chronological date folds are used at every threshold."
    )

    print("\n" + "=" * 72)
    print("AUDIT COMPLETE")
    print("=" * 72)
    print(
        "No model was saved, no production classifier was changed, and "
        "the input CSV was not modified."
    )
    return audit_results


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Audit temporal stability, Ridge feature sensitivity and "
            "Landsat valid-pixel coverage sensitivity for the experimental "
            "LST regression dataset."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input CSV path (default: data/real_world_training_data.csv).",
    )
    parser.add_argument(
        "--holdout-dates",
        type=int,
        default=7,
        help="Latest acquisition dates to reserve outside development CV.",
    )
    parser.add_argument(
        "--splits",
        type=int,
        default=3,
        help="Number of expanding-window temporal folds (default: 3).",
    )
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=20,
        help="Permutation repeats per feature and validation fold.",
    )
    parser.add_argument(
        "--coverage-thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_COVERAGE_THRESHOLDS),
        help="Valid Landsat pixel coverage thresholds in percent.",
    )
    args = parser.parse_args()

    try:
        thresholds = _thresholds(args.coverage_thresholds)
        run_audit(
            input_path=args.input,
            holdout_dates=args.holdout_dates,
            n_splits=args.splits,
            permutation_repeats=args.permutation_repeats,
            coverage_thresholds=thresholds,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")


if __name__ == "__main__":
    main()
