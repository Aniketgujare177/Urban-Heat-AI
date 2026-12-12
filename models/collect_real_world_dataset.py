"""Collect date-aligned environmental observations for ML experiments.

Run from the repository root:
    python -m models.collect_real_world_dataset --city Nashik \
        --area "College Road" --years 1
"""

import argparse
from datetime import datetime
from pathlib import Path

from app.routes import CITY_DATA
from app.services.historical_weather_service import (
    get_historical_weather_at_time,
)
from app.services.satellite_service import (
    analyze_built_up_coverage,
    analyze_land_surface_temperature_history,
    analyze_vegetation,
)
from app.services.training_dataset_service import (
    append_real_world_training_records,
    build_real_world_training_record,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "real_world_training_data.csv"
)


def collect_area_records(city, area_name, years=1):
    """Collect complete aligned records for one configured neighbourhood."""
    if city not in CITY_DATA:
        raise ValueError(f"Unsupported city: {city}")

    area = next(
        (
            item for item in CITY_DATA[city]["locations"]
            if item["name"] == area_name
        ),
        None,
    )
    if area is None:
        available = ", ".join(
            item["name"] for item in CITY_DATA[city]["locations"]
        )
        raise ValueError(
            f"Unknown area {area_name!r} in {city}. Available areas: {available}"
        )

    latitude = area["lat"]
    longitude = area["lon"]

    print(f"\nCollecting historical observations: {city} / {area_name}")
    print(f"Coordinates: {latitude}, {longitude}")
    print(f"Historical period: {years} year(s)")

    history = analyze_land_surface_temperature_history(
        area_name=area_name,
        latitude=latitude,
        longitude=longitude,
        years=years,
        min_valid_coverage=0.20,
        max_candidates_per_month=2,
    )
    built_up = analyze_built_up_coverage(
        area_name=area_name,
        latitude=latitude,
        longitude=longitude,
    )

    records = []
    skipped = []

    for index, lst_observation in enumerate(
        history["observations"], start=1
    ):
        observation_time = lst_observation["observation_date"]
        month = lst_observation["month"]

        print(
            f"[{index}/{len(history['observations'])}] "
            f"Aligning {month} ({observation_time})..."
        )

        try:
            weather = get_historical_weather_at_time(
                latitude,
                longitude,
                observation_time,
            )
            vegetation = analyze_vegetation(
                area_name=area_name,
                latitude=latitude,
                longitude=longitude,
                observation_datetime=observation_time,
            )
            record = build_real_world_training_record(
                city=city,
                area_name=area_name,
                latitude=latitude,
                longitude=longitude,
                lst_observation=lst_observation,
                weather_observation=weather,
                vegetation_observation=vegetation,
                built_up_observation=built_up,
            )
            records.append(record)
            sentinel_offset_days = abs(
                (
                    datetime.fromisoformat(record["sentinel_satellite_date"])
                    - datetime.fromisoformat(record["observation_datetime"])
                ).total_seconds()
            ) / 86400
            print(
                f"  Added: LST={record['target_lst_c']:.2f} °C, "
                f"weather offset={record['weather_time_difference_minutes']:.1f} min, "
                f"Sentinel offset={sentinel_offset_days:.1f} days"
            )
        except Exception as exc:
            skipped.append((month, str(exc)))
            print(f"  Skipped {month}: {exc}")

    return records, history, skipped


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect real satellite and historical weather observations "
            "for an experimental LST regression dataset."
        )
    )
    parser.add_argument(
        "--city",
        choices=sorted(CITY_DATA),
        default="Nashik",
        help="Configured city to collect (default: Nashik).",
    )
    parser.add_argument(
        "--area",
        required=True,
        help="Exact neighbourhood name from the selected city configuration.",
    )
    parser.add_argument(
        "--years",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Historical Landsat period in years (default: 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV output path (default: data/real_world_training_data.csv).",
    )
    args = parser.parse_args()

    try:
        records, history, skipped = collect_area_records(
            args.city,
            args.area,
            years=args.years,
        )
        if not records:
            raise RuntimeError(
                "No complete aligned records were collected. "
                "No dataset file was written."
            )

        result = append_real_world_training_records(
            records,
            args.output,
        )
    except Exception as exc:
        parser.exit(1, f"Collection failed: {exc}\n")

    print("\nCollection summary")
    print("------------------")
    print(f"Landsat monthly observations: {history['months_with_data']}")
    print(f"Complete aligned records: {len(records)}")
    print(f"Skipped observations: {len(skipped)}")
    print(f"Dataset rows after upsert: {result['records_written']}")
    print(f"CSV: {result['path']}")
    print(
        "\nThis CSV is an experimental LST regression dataset. "
        "It is not yet a validated heat-risk training set."
    )


if __name__ == "__main__":
    main()
