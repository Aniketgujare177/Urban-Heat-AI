import pytest

from models import collect_real_world_dataset as collector


def _history():
    return {
        "months_with_data": 1,
        "observations": [
            {
                "month": "2026-11",
                "observation_date": "2026-11-08T05:00:00+00:00",
                "scene_id": "LC09_TEST_SCENE",
                "mean_lst_c": 34.22,
                "median_lst_c": 33.90,
                "p90_lst_c": 35.88,
                "valid_pixel_percentage": 100.0,
            }
        ],
    }


def _weather():
    return {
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
        "source": "Open-Meteo Historical Weather API (ERA5-Seamless: ERA5-Land temperature/humidity + ERA5 wind reanalysis)",
    }


def _vegetation():
    return {
        "satellite_date": "2026-11-03T05:00:00+00:00",
        "scene_id": "S2_TEST_SCENE",
        "vegetation_percentage": 23.4,
        "mean_ndvi": 0.45,
        "valid_pixels": 875,
        "cloud_cover": 7.2,
        "source": "Sentinel-2 L2A",
    }


def test_collector_aligns_weather_and_vegetation_to_each_landsat_pass(
    monkeypatch,
):
    calls = {}

    monkeypatch.setattr(
        collector,
        "analyze_land_surface_temperature_history",
        lambda **kwargs: _history(),
    )
    monkeypatch.setattr(
        collector,
        "analyze_built_up_coverage",
        lambda **kwargs: {
            "built_up_percentage": 71.2,
            "dataset_year": 2021,
            "source": "ESA WorldCover 2021 v200",
        },
    )

    def fake_weather(latitude, longitude, observation_datetime):
        calls["weather_time"] = observation_datetime
        return _weather()

    def fake_vegetation(**kwargs):
        calls["vegetation_time"] = kwargs["observation_datetime"]
        return _vegetation()

    monkeypatch.setattr(
        collector, "get_historical_weather_at_time", fake_weather
    )
    monkeypatch.setattr(
        collector, "analyze_vegetation", fake_vegetation
    )

    records, history, skipped = collector.collect_area_records(
        "Nashik",
        "College Road",
        years=1,
    )

    assert len(records) == 1
    assert history["months_with_data"] == 1
    assert skipped == []
    assert calls["weather_time"] == "2026-11-08T05:00:00+00:00"
    assert calls["vegetation_time"] == "2026-11-08T05:00:00+00:00"
    assert records[0]["target_lst_c"] == 34.22


def test_collector_skips_incomplete_observations_without_filling_them(
    monkeypatch,
):
    monkeypatch.setattr(
        collector,
        "analyze_land_surface_temperature_history",
        lambda **kwargs: _history(),
    )
    monkeypatch.setattr(
        collector,
        "analyze_built_up_coverage",
        lambda **kwargs: {
            "built_up_percentage": 71.2,
            "dataset_year": 2021,
            "source": "ESA WorldCover 2021 v200",
        },
    )
    monkeypatch.setattr(
        collector,
        "get_historical_weather_at_time",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Historical weather unavailable")
        ),
    )

    records, _history_result, skipped = collector.collect_area_records(
        "Nashik",
        "College Road",
        years=1,
    )

    assert records == []
    assert len(skipped) == 1
    assert skipped[0][0] == "2026-11"


def test_collector_rejects_unknown_neighbourhood():
    with pytest.raises(ValueError, match="Unknown area"):
        collector.collect_area_records(
            "Nashik",
            "Unknown Road",
            years=1,
        )
