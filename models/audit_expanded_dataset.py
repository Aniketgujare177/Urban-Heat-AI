"""Audit the expanded experimental Landsat LST dataset without network calls."""

import argparse
from pathlib import Path

import pandas as pd

from app.routes import CITY_DATA
from app.services.training_dataset_service import DATASET_FIELDS


DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "real_world_training_data_expanded_pilot.csv"
)

NUMERIC_COLUMNS = (
    "latitude",
    "longitude",
    "target_lst_c",
    "lst_median_c",
    "lst_p90_c",
    "lst_valid_pixel_percentage",
    "temperature",
    "humidity",
    "wind_speed",
    "weather_time_difference_minutes",
    "weather_grid_latitude",
    "weather_grid_longitude",
    "vegetation",
    "mean_ndvi",
    "sentinel_cloud_cover",
    "sentinel_valid_pixels",
    "built_up_density",
    "worldcover_dataset_year",
)


def build_dataset_audit(frame, expected_areas=None):
    """Return reproducible integrity and coverage diagnostics for a CSV frame."""
    missing_columns = [
        column for column in DATASET_FIELDS if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    data = frame.copy()
    rows = len(data)
    if rows == 0:
        raise ValueError("Dataset contains no observations.")

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["_observation_time"] = pd.to_datetime(
        data["observation_datetime"], errors="coerce", utc=True
    )
    data["_sentinel_time"] = pd.to_datetime(
        data["sentinel_satellite_date"], errors="coerce", utc=True
    )
    data["_weather_time"] = pd.to_datetime(
        data["weather_matched_datetime"], errors="coerce", utc=True
    )

    missing_cells = int(data[DATASET_FIELDS].isna().sum().sum())
    invalid_observation_times = int(data["_observation_time"].isna().sum())
    invalid_sentinel_times = int(data["_sentinel_time"].isna().sum())
    invalid_weather_times = int(data["_weather_time"].isna().sum())

    duplicate_sample_ids = int(data["sample_id"].duplicated().sum())
    scene_key_columns = ["city", "area_name", "landsat_scene_id"]
    duplicate_scene_keys = int(
        data.duplicated(scene_key_columns).sum()
    )

    range_issues = {
        "latitude_out_of_range": int(
            (~data["latitude"].between(-90, 90)).sum()
        ),
        "longitude_out_of_range": int(
            (~data["longitude"].between(-180, 180)).sum()
        ),
        "landsat_coverage_below_20_or_above_100": int(
            (~data["lst_valid_pixel_percentage"].between(20, 100)).sum()
        ),
        "humidity_out_of_range": int(
            (~data["humidity"].between(0, 100)).sum()
        ),
        "vegetation_out_of_range": int(
            (~data["vegetation"].between(0, 100)).sum()
        ),
        "ndvi_out_of_range": int(
            (~data["mean_ndvi"].between(-1, 1)).sum()
        ),
        "built_up_density_out_of_range": int(
            (~data["built_up_density"].between(0, 100)).sum()
        ),
        "sentinel_cloud_cover_out_of_range": int(
            (~data["sentinel_cloud_cover"].between(0, 100)).sum()
        ),
        "negative_wind_speed": int((data["wind_speed"] < 0).sum()),
        "weather_offset_over_90_minutes": int(
            (data["weather_time_difference_minutes"] > 90).sum()
        ),
    }

    sentinel_offset_days = (
        data["_observation_time"] - data["_sentinel_time"]
    ).dt.total_seconds() / 86400
    range_issues["sentinel_not_within_previous_15_days"] = int(
        (~sentinel_offset_days.between(0, 15)).sum()
    )

    per_area = (
        data.groupby(["city", "area_name"], dropna=False)
        .agg(
            observations=("landsat_scene_id", "count"),
            unique_scenes=("landsat_scene_id", "nunique"),
            first_observation=("_observation_time", "min"),
            last_observation=("_observation_time", "max"),
            mean_lst_c=("target_lst_c", "mean"),
            mean_valid_coverage=("lst_valid_pixel_percentage", "mean"),
        )
        .reset_index()
        .sort_values(["city", "area_name"])
    )

    data["_year"] = data["_observation_time"].dt.year
    data["_month"] = data["_observation_time"].dt.month

    year_counts = (
        data["_year"].value_counts(dropna=False)
        .sort_index()
        .rename_axis("year")
        .reset_index(name="observations")
    )
    month_counts = (
        data["_month"].value_counts(dropna=False)
        .reindex(range(1, 13), fill_value=0)
        .sort_index()
        .rename_axis("month")
        .reset_index(name="observations")
    )
    month_by_area = (
        data.groupby(["city", "area_name", "_month"])
        .size()
        .unstack("_month", fill_value=0)
        .reindex(columns=range(1, 13), fill_value=0)
    )

    present_areas = set(zip(data["city"], data["area_name"]))
    expected_areas = set(expected_areas or [])
    missing_areas = sorted(expected_areas - present_areas)

    return {
        "rows": rows,
        "cities": int(data["city"].nunique()),
        "neighbourhoods": int(data["area_name"].nunique()),
        "unique_landsat_scenes": int(data["landsat_scene_id"].nunique()),
        "first_observation": data["_observation_time"].min(),
        "last_observation": data["_observation_time"].max(),
        "missing_cells": missing_cells,
        "invalid_observation_times": invalid_observation_times,
        "invalid_sentinel_times": invalid_sentinel_times,
        "invalid_weather_times": invalid_weather_times,
        "duplicate_sample_ids": duplicate_sample_ids,
        "duplicate_scene_keys": duplicate_scene_keys,
        "range_issues": range_issues,
        "per_area": per_area,
        "year_counts": year_counts,
        "month_counts": month_counts,
        "month_by_area": month_by_area,
        "missing_configured_areas": missing_areas,
    }


def print_dataset_audit(report):
    """Print a human-readable audit report."""
    print("\nEXPANDED DATASET INTEGRITY AUDIT")
    print("=" * 72)
    print(f"Rows: {report['rows']}")
    print(f"Cities: {report['cities']}")
    print(f"Neighbourhoods represented: {report['neighbourhoods']}")
    print(f"Unique Landsat scenes: {report['unique_landsat_scenes']}")
    print(
        f"Observation range: {report['first_observation']} "
        f"to {report['last_observation']}"
    )

    print("\nINTEGRITY")
    print(f"Missing cells: {report['missing_cells']}")
    print(f"Invalid Landsat timestamps: {report['invalid_observation_times']}")
    print(f"Invalid Sentinel timestamps: {report['invalid_sentinel_times']}")
    print(f"Invalid weather timestamps: {report['invalid_weather_times']}")
    print(f"Duplicate sample IDs: {report['duplicate_sample_ids']}")
    print(f"Duplicate city-area-scene keys: {report['duplicate_scene_keys']}")

    print("\nRANGE / ALIGNMENT ISSUES")
    for name, count in report["range_issues"].items():
        print(f"{name}: {count}")

    print("\nOBSERVATIONS PER NEIGHBOURHOOD")
    area_output = report["per_area"].copy()
    if not area_output.empty:
        area_output["mean_lst_c"] = area_output["mean_lst_c"].round(2)
        area_output["mean_valid_coverage"] = (
            area_output["mean_valid_coverage"].round(2)
        )
    print(area_output.to_string(index=False))

    print("\nOBSERVATIONS PER YEAR")
    print(report["year_counts"].to_string(index=False))

    print("\nOBSERVATIONS BY CALENDAR MONTH (ALL YEARS COMBINED)")
    print(report["month_counts"].to_string(index=False))

    print("\nMONTH COVERAGE PER NEIGHBOURHOOD (MONTH NUMBERS 1-12)")
    month_output = report["month_by_area"].copy()
    month_output.columns = [f"{int(column):02d}" for column in month_output.columns]
    print(month_output.to_string())

    if report["missing_configured_areas"]:
        print("\nCONFIGURED AREAS WITH NO RECORDS")
        for city, area in report["missing_configured_areas"]:
            print(f"  - {city} / {area}")
    else:
        print("\nAll configured neighbourhoods have at least one record.")

    issue_total = (
        report["missing_cells"]
        + report["invalid_observation_times"]
        + report["invalid_sentinel_times"]
        + report["invalid_weather_times"]
        + report["duplicate_sample_ids"]
        + report["duplicate_scene_keys"]
        + sum(report["range_issues"].values())
    )
    if issue_total:
        print(f"\nAudit flags found: {issue_total}. Review the details above.")
    else:
        print("\nNo integrity or configured-range issues detected.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Audit the expanded experimental LST dataset locally; "
            "no external services are called and no files are modified."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Input CSV path (default: expanded pilot dataset).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        parser.exit(1, f"Dataset file not found: {args.input}\n")

    try:
        frame = pd.read_csv(args.input)
        expected = [
            (city, location["name"])
            for city, city_data in CITY_DATA.items()
            for location in city_data["locations"]
        ]
        report = build_dataset_audit(frame, expected_areas=expected)
    except Exception as exc:
        parser.exit(1, f"Dataset audit failed: {exc}\n")

    print(f"Input CSV: {args.input}")
    print_dataset_audit(report)


if __name__ == "__main__":
    main()
