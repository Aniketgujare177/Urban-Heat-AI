from copy import deepcopy

import pandas as pd
import pytest

from app.services.training_dataset_service import DATASET_FIELDS
from models.audit_expanded_dataset import build_dataset_audit


def _row(
    city="Nashik",
    area="College Road",
    sample_id="sample-1",
    scene_id="LC08_TEST_1",
    observation_time="2024-02-28T05:00:00+00:00",
):
    row = {field: "test" for field in DATASET_FIELDS}
    row.update(
        {
            "sample_id": sample_id,
            "city": city,
            "area_name": area,
            "latitude": 20.0,
            "longitude": 73.0,
            "observation_datetime": observation_time,
            "landsat_scene_id": scene_id,
            "target_lst_c": 38.5,
            "lst_median_c": 38.0,
            "lst_p90_c": 41.0,
            "lst_valid_pixel_percentage": 95.0,
            "temperature": 31.0,
            "humidity": 45.0,
            "wind_speed": 2.5,
            "weather_matched_datetime": "2024-02-28T05:30:00+00:00",
            "weather_time_difference_minutes": 30.0,
            "weather_model": "era5_seamless",
            "weather_temperature_unit": "°C",
            "weather_humidity_unit": "%",
            "weather_wind_speed_unit": "m/s",
            "weather_grid_latitude": 20.0,
            "weather_grid_longitude": 73.0,
            "vegetation": 25.0,
            "mean_ndvi": 0.35,
            "sentinel_satellite_date": "2024-02-25T05:00:00+00:00",
            "sentinel_scene_id": "S2_TEST_1",
            "sentinel_cloud_cover": 5.0,
            "sentinel_valid_pixels": 500,
            "built_up_density": 60.0,
            "worldcover_dataset_year": 2021,
            "weather_source": "Open-Meteo",
            "vegetation_source": "Sentinel-2 L2A",
            "built_up_source": "ESA WorldCover 2021 v200",
        }
    )
    return row


def test_audit_reports_clean_rows_and_missing_configured_areas():
    first = _row()
    second = _row(
        city="Pune",
        area="Aundh",
        sample_id="sample-2",
        scene_id="LC09_TEST_2",
        observation_time="2025-03-28T05:00:00+00:00",
    )
    frame = pd.DataFrame([first, second], columns=DATASET_FIELDS)

    report = build_dataset_audit(
        frame,
        expected_areas=[
            ("Nashik", "College Road"),
            ("Pune", "Aundh"),
            ("Mumbai", "Dadar"),
        ],
    )

    assert report["rows"] == 2
    assert report["cities"] == 2
    assert report["neighbourhoods"] == 2
    assert report["duplicate_sample_ids"] == 0
    assert report["duplicate_scene_keys"] == 0
    assert report["missing_cells"] == 0
    assert report["range_issues"]["weather_offset_over_90_minutes"] == 0
    assert report["month_counts"].set_index("month").loc[2, "observations"] == 1
    assert report["month_counts"].set_index("month").loc[3, "observations"] == 1
    assert len(report["month_by_area"]) == 2
    assert report["month_by_area"].loc[("Nashik", "College Road"), 2] == 1
    assert report["month_by_area"].loc[("Pune", "Aundh"), 3] == 1
    assert report["missing_configured_areas"] == [("Mumbai", "Dadar")]


def test_audit_detects_duplicate_keys_and_invalid_measurement_ranges():
    first = _row()
    second = deepcopy(first)
    second["observation_datetime"] = "2024-03-28T05:00:00+00:00"
    second["humidity"] = 120
    second["lst_valid_pixel_percentage"] = 10
    second["weather_time_difference_minutes"] = 100
    second["sentinel_satellite_date"] = "2024-02-01T05:00:00+00:00"
    frame = pd.DataFrame([first, second], columns=DATASET_FIELDS)

    report = build_dataset_audit(frame)

    assert report["duplicate_sample_ids"] == 1
    assert report["duplicate_scene_keys"] == 1
    assert report["range_issues"]["humidity_out_of_range"] == 1
    assert report["range_issues"]["landsat_coverage_below_20_or_above_100"] == 1
    assert report["range_issues"]["weather_offset_over_90_minutes"] == 1
    assert report["range_issues"]["sentinel_not_within_previous_15_days"] == 1


def test_audit_rejects_missing_required_schema_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        build_dataset_audit(pd.DataFrame({"city": ["Nashik"]}))


def test_audit_rejects_empty_dataset():
    with pytest.raises(ValueError, match="no observations"):
        build_dataset_audit(pd.DataFrame(columns=DATASET_FIELDS))
