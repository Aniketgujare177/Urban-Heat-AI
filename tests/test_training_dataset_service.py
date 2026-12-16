import csv
from copy import deepcopy

import pytest

from app.services.training_dataset_service import (
    DATASET_FIELDS,
    append_real_world_training_records,
    build_real_world_training_record,
    load_existing_landsat_scene_keys,
)


def _observations():
    lst = {
        "observation_date": "2026-11-08T05:00:00+00:00",
        "scene_id": "LC09_TEST_SCENE",
        "mean_lst_c": 34.22,
        "median_lst_c": 33.90,
        "p90_lst_c": 35.88,
        "valid_pixel_percentage": 100.0,
    }
    weather = {
        "observation_datetime": "2026-11-08T05:00:00+00:00",
        "matched_datetime": "2026-11-08T06:00:00+00:00",
        "time_difference_minutes": 60.0,
        "temperature": 31.2,
        "humidity": 48.0,
        "wind_speed": 2.4,
        "temperature_unit": "°C",
        "humidity_unit": "%",
        "wind_speed_unit": "m/s",
        "model": "era5_seamless",
        "weather_grid_latitude": 20.0,
        "weather_grid_longitude": 73.75,
        "source": "Open-Meteo Historical Weather API (ERA5-Seamless reanalysis)",
    }
    vegetation = {
        "satellite_date": "2026-11-03T05:00:00+00:00",
        "scene_id": "S2_TEST_SCENE",
        "vegetation_percentage": 23.4,
        "mean_ndvi": 0.45,
        "valid_pixels": 875,
        "cloud_cover": 7.2,
        "source": "Sentinel-2 L2A",
    }
    built_up = {
        "built_up_percentage": 71.2,
        "dataset_year": 2021,
        "source": "ESA WorldCover 2021 v200",
    }
    return lst, weather, vegetation, built_up


def _build_record(observations=None):
    observations = observations or _observations()
    return build_real_world_training_record(
        city="Nashik",
        area_name="College Road",
        latitude=20.0059,
        longitude=73.7621,
        lst_observation=observations[0],
        weather_observation=observations[1],
        vegetation_observation=observations[2],
        built_up_observation=observations[3],
    )


def test_build_real_world_record_uses_landsat_lst_as_regression_target():
    record = _build_record()

    assert record["target_lst_c"] == 34.22
    assert record["temperature"] == 31.2
    assert record["humidity"] == 48.0
    assert record["wind_speed"] == 2.4
    assert record["vegetation"] == 23.4
    assert record["built_up_density"] == 71.2
    assert record["landsat_scene_id"] == "LC09_TEST_SCENE"
    assert record["sentinel_scene_id"] == "S2_TEST_SCENE"
    assert record["worldcover_dataset_year"] == 2021
    assert record["weather_model"] == "era5_seamless"


def test_build_real_world_record_rejects_weather_from_a_different_pass_time():
    observations = _observations()
    observations[1]["observation_datetime"] = "2026-11-08T08:00:00+00:00"

    with pytest.raises(ValueError, match="does not match the Landsat"):
        _build_record(observations)


def test_build_real_world_record_rejects_weather_outside_time_tolerance():
    observations = _observations()
    observations[1]["matched_datetime"] = "2026-11-08T07:00:00+00:00"
    observations[1]["time_difference_minutes"] = 120.0

    with pytest.raises(ValueError, match="90-minute alignment limit"):
        _build_record(observations)


def test_build_real_world_record_rejects_sentinel_scene_outside_date_window():
    observations = _observations()
    observations[2]["satellite_date"] = "2026-10-22T05:00:00+00:00"

    with pytest.raises(ValueError, match="15 days before"):
        _build_record(observations)


def test_build_real_world_record_rejects_invalid_percentages():
    observations = _observations()
    observations[2]["vegetation_percentage"] = 125

    with pytest.raises(ValueError, match="between 0 and 100"):
        _build_record(observations)


def test_dataset_csv_upserts_duplicate_satellite_observations(tmp_path):
    output_path = tmp_path / "real_world_training_data.csv"
    first_record = _build_record()

    result = append_real_world_training_records(
        [first_record],
        output_path,
    )

    assert result["records_written"] == 1
    assert result["new_or_updated_records"] == 1

    updated_record = deepcopy(first_record)
    updated_record["temperature"] = 32.5
    result = append_real_world_training_records(
        [updated_record],
        output_path,
    )

    assert result["records_written"] == 1

    with output_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["sample_id"] == first_record["sample_id"]
    assert rows[0]["temperature"] == "32.5"
    assert list(rows[0].keys()) == DATASET_FIELDS


def test_dataset_csv_refuses_an_unexpected_existing_schema(tmp_path):
    output_path = tmp_path / "real_world_training_data.csv"
    output_path.write_text("old_column\nvalue\n", encoding="utf-8")

    with pytest.raises(ValueError, match="schema does not match"):
        append_real_world_training_records(
            [_build_record()],
            output_path,
        )


def test_build_real_world_record_rejects_mixed_weather_units():
    observations = _observations()
    observations[1]["wind_speed_unit"] = "km/h"

    with pytest.raises(ValueError, match="wind_speed_unit must be 'm/s'"):
        _build_record(observations)



def test_load_existing_landsat_scene_keys_returns_empty_for_missing_file(tmp_path):
    output_path = tmp_path / "not-created.csv"

    assert load_existing_landsat_scene_keys(output_path) == set()


def test_load_existing_landsat_scene_keys_reads_completed_scene_keys(tmp_path):
    output_path = tmp_path / "real_world_training_data.csv"
    record = _build_record()
    append_real_world_training_records([record], output_path)

    keys = load_existing_landsat_scene_keys(output_path)

    assert keys == {
        ("Nashik", "College Road", "LC09_TEST_SCENE")
    }


def test_load_existing_landsat_scene_keys_rejects_wrong_schema(tmp_path):
    output_path = tmp_path / "old.csv"
    output_path.write_text("city,area_name\nNashik,College Road\n", encoding="utf-8")

    with pytest.raises(ValueError, match="schema does not match"):
        load_existing_landsat_scene_keys(output_path)
