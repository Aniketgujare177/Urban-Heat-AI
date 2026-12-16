"""Validation and persistence for real-world Urban Heat AI observations."""

import csv
from pathlib import Path
from math import isfinite
from datetime import datetime, timezone


DATASET_FIELDS = [
    "sample_id",
    "city",
    "area_name",
    "latitude",
    "longitude",
    "observation_datetime",
    "landsat_scene_id",
    "target_lst_c",
    "lst_median_c",
    "lst_p90_c",
    "lst_valid_pixel_percentage",
    "temperature",
    "humidity",
    "wind_speed",
    "weather_matched_datetime",
    "weather_time_difference_minutes",
    "weather_model",
    "weather_temperature_unit",
    "weather_humidity_unit",
    "weather_wind_speed_unit",
    "weather_grid_latitude",
    "weather_grid_longitude",
    "vegetation",
    "mean_ndvi",
    "sentinel_satellite_date",
    "sentinel_scene_id",
    "sentinel_cloud_cover",
    "sentinel_valid_pixels",
    "built_up_density",
    "worldcover_dataset_year",
    "weather_source",
    "vegetation_source",
    "built_up_source",
    "lst_source",
]

def load_existing_landsat_scene_keys(output_path):
    """Read completed city/area/Landsat-scene keys from an existing CSV.

    A missing output file is treated as an empty dataset. Existing files must
    use the current schema so collection never silently skips scenes using
    malformed or incompatible keys.
    """
    output_path = Path(output_path)
    if not output_path.exists():
        return set()

    with output_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != DATASET_FIELDS:
            raise ValueError(
                "Existing training CSV schema does not match the "
                "current dataset schema; export to a new file."
            )

        keys = set()
        for row_number, row in enumerate(reader, start=2):
            key = (
                (row.get("city") or "").strip(),
                (row.get("area_name") or "").strip(),
                (row.get("landsat_scene_id") or "").strip(),
            )
            if not all(key):
                raise ValueError(
                    "Existing training CSV contains an empty city, area or "
                    f"Landsat scene ID on row {row_number}."
                )
            keys.add(key)

    return keys



def _parse_aware_datetime(value, field_name):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO-8601 timestamp."
            ) from exc
    else:
        raise ValueError(
            f"{field_name} must be a timezone-aware ISO-8601 timestamp."
        )

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"{field_name} must include a timezone offset."
        )

    return parsed.astimezone(timezone.utc)


def _finite_number(value, field_name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric.") from exc

    if not isfinite(number):
        raise ValueError(f"{field_name} must be finite.")
    return number


def _percentage(value, field_name):
    number = _finite_number(value, field_name)
    if not 0 <= number <= 100:
        raise ValueError(f"{field_name} must be between 0 and 100.")
    return number


def build_real_world_training_record(
    city,
    area_name,
    latitude,
    longitude,
    lst_observation,
    weather_observation,
    vegetation_observation,
    built_up_observation,
):
    """Combine one Landsat target with temporally aligned source features.

    The target is Landsat mean land-surface temperature (°C), not an
    independently validated human heat-risk label. Historical weather must
    match the Landsat timestamp; Sentinel-2 must be from the 15 days before it.
    """
    observation_time = _parse_aware_datetime(
        lst_observation.get("observation_date"),
        "Landsat observation_date",
    )
    weather_time = _parse_aware_datetime(
        weather_observation.get("observation_datetime"),
        "Weather observation_datetime",
    )
    weather_match_time = _parse_aware_datetime(
        weather_observation.get("matched_datetime"),
        "Weather matched_datetime",
    )
    sentinel_time = _parse_aware_datetime(
        vegetation_observation.get("satellite_date"),
        "Sentinel-2 satellite_date",
    )

    if abs((weather_time - observation_time).total_seconds()) > 1:
        raise ValueError(
            "Historical weather request time does not match the Landsat "
            "observation timestamp."
        )

    weather_difference = abs(
        (weather_match_time - observation_time).total_seconds()
    ) / 60
    reported_difference = _finite_number(
        weather_observation.get("time_difference_minutes"),
        "Weather time_difference_minutes",
    )
    if weather_difference > 90 or abs(
        weather_difference - reported_difference
    ) > 1:
        raise ValueError(
            "Historical weather timestamp is outside the 90-minute "
            "alignment limit or its reported offset is inconsistent."
        )

    vegetation_age_days = (
        observation_time - sentinel_time
    ).total_seconds() / 86400
    if not 0 <= vegetation_age_days <= 15:
        raise ValueError(
            "Sentinel-2 observation must be from the 15 days before "
            "the Landsat acquisition; future scenes are not allowed."
        )

    features = {
        "temperature": _finite_number(
            weather_observation.get("temperature"), "temperature"
        ),
        "humidity": _percentage(
            weather_observation.get("humidity"), "humidity"
        ),
        "wind_speed": _finite_number(
            weather_observation.get("wind_speed"), "wind_speed"
        ),
        "vegetation": _percentage(
            vegetation_observation.get("vegetation_percentage"),
            "vegetation_percentage",
        ),
        "built_up_density": _percentage(
            built_up_observation.get("built_up_percentage"),
            "built_up_percentage",
        ),
    }
    if features["wind_speed"] < 0:
        raise ValueError("wind_speed cannot be negative.")

    target_lst = _finite_number(
        lst_observation.get("mean_lst_c"), "mean_lst_c"
    )
    latitude = _finite_number(latitude, "latitude")
    longitude = _finite_number(longitude, "longitude")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is outside its valid range.")

    scene_id = lst_observation.get("scene_id")
    sentinel_scene_id = vegetation_observation.get("scene_id")
    if not scene_id or not sentinel_scene_id:
        raise ValueError("Landsat and Sentinel-2 scene IDs are required.")

    dataset_year = built_up_observation.get("dataset_year")
    if dataset_year is None:
        raise ValueError("WorldCover dataset year is required.")

    mean_ndvi = _finite_number(
        vegetation_observation.get("mean_ndvi"), "mean_ndvi"
    )
    if not -1 <= mean_ndvi <= 1:
        raise ValueError("mean_ndvi must be between -1 and 1.")

    expected_weather_units = {
        "temperature_unit": "°C",
        "humidity_unit": "%",
        "wind_speed_unit": "m/s",
    }
    for field, expected_unit in expected_weather_units.items():
        if weather_observation.get(field) != expected_unit:
            raise ValueError(
                f"{field} must be {expected_unit!r} for this dataset."
            )

    weather_model = str(weather_observation.get("model", "")).strip()
    weather_source = str(weather_observation.get("source", "")).strip()
    vegetation_source = str(vegetation_observation.get("source", "")).strip()
    built_up_source = str(built_up_observation.get("source", "")).strip()
    if not all((weather_model, weather_source, vegetation_source, built_up_source)):
        raise ValueError("Weather, Sentinel-2 and WorldCover source metadata are required.")

    sample_id = f"{city}|{area_name}|{scene_id}"

    return {
        "sample_id": sample_id,
        "city": str(city),
        "area_name": str(area_name),
        "latitude": latitude,
        "longitude": longitude,
        "observation_datetime": observation_time.isoformat(),
        "landsat_scene_id": str(scene_id),
        "target_lst_c": target_lst,
        "lst_median_c": _finite_number(
            lst_observation.get("median_lst_c"), "median_lst_c"
        ),
        "lst_p90_c": _finite_number(
            lst_observation.get("p90_lst_c"), "p90_lst_c"
        ),
        "lst_valid_pixel_percentage": _percentage(
            lst_observation.get("valid_pixel_percentage"),
            "lst_valid_pixel_percentage",
        ),
        **features,
        "weather_matched_datetime": weather_match_time.isoformat(),
        "weather_time_difference_minutes": round(weather_difference, 1),
        "weather_model": weather_model,
        "weather_temperature_unit": str(weather_observation.get("temperature_unit", "")),
        "weather_humidity_unit": str(weather_observation.get("humidity_unit", "")),
        "weather_wind_speed_unit": str(weather_observation.get("wind_speed_unit", "")),
        "weather_grid_latitude": weather_observation.get(
            "weather_grid_latitude"
        ),
        "weather_grid_longitude": weather_observation.get(
            "weather_grid_longitude"
        ),
        "mean_ndvi": mean_ndvi,
        "sentinel_satellite_date": sentinel_time.isoformat(),
        "sentinel_scene_id": str(sentinel_scene_id),
        "sentinel_cloud_cover": vegetation_observation.get("cloud_cover"),
        "sentinel_valid_pixels": int(
            vegetation_observation.get("valid_pixels", 0)
        ),
        "worldcover_dataset_year": int(dataset_year),
        "weather_source": weather_source,
        "vegetation_source": vegetation_source,
        "built_up_source": built_up_source,
        "lst_source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
    }


def append_real_world_training_records(records, output_path):
    """Upsert validated observations by city, area and Landsat scene ID."""
    records = list(records)
    if not records:
        raise ValueError("No validated real-world training records were supplied.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = {}
    if output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and reader.fieldnames != DATASET_FIELDS:
                raise ValueError(
                    "Existing training CSV schema does not match the "
                    "current dataset schema; export to a new file."
                )
            for row in reader:
                existing[row["sample_id"]] = row

    for record in records:
        missing = [
            field for field in DATASET_FIELDS
            if field not in record
        ]
        if missing:
            raise ValueError(
                "Training record is missing fields: " + ", ".join(missing)
            )
        existing[record["sample_id"]] = record

    ordered_records = sorted(
        existing.values(),
        key=lambda row: (
            row["city"],
            row["area_name"],
            row["observation_datetime"],
        ),
    )

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=DATASET_FIELDS,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(ordered_records)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return {
        "path": str(output_path),
        "records_written": len(ordered_records),
        "new_or_updated_records": len(records),
    }
