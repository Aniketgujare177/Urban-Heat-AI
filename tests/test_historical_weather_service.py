from datetime import datetime, timezone

import pytest

from app.services.historical_weather_service import (
    get_historical_weather_at_time,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _payload():
    return {
        "latitude": 20.0,
        "longitude": 73.75,
        "hourly": {
            "time": [
                "2026-11-08T05:00",
                "2026-11-08T06:00",
            ],
            "temperature_2m": [31.2, 32.1],
            "relative_humidity_2m": [48, 45],
            "wind_speed_10m": [2.4, 2.8],
        },
    }


def test_historical_weather_matches_nearest_hour_and_keeps_provenance(
    monkeypatch,
):
    captured = {}

    def fake_get(url, params, timeout):
        captured.update({"url": url, "params": params, "timeout": timeout})
        return FakeResponse(_payload())

    monkeypatch.setattr(
        "app.services.historical_weather_service.requests.get", fake_get
    )

    result = get_historical_weather_at_time(
        20.0059,
        73.7621,
        "2026-11-08T05:40:00Z",
    )

    assert result["temperature"] == 32.1
    assert result["humidity"] == 45.0
    assert result["wind_speed"] == 2.8
    assert result["time_difference_minutes"] == 20.0
    assert result["matched_datetime"] == "2026-11-08T06:00:00+00:00"
    assert result["model"] == "era5_seamless"
    assert "reanalysis" in result["source"]
    assert result["wind_speed_unit"] == "m/s"

    assert captured["params"]["models"] == "era5_seamless"
    assert captured["params"]["timezone"] == "UTC"
    assert captured["params"]["wind_speed_unit"] == "ms"
    assert captured["params"]["start_date"] == "2026-11-08"
    assert captured["params"]["end_date"] == "2026-11-08"


def test_historical_weather_rejects_a_distant_hour(monkeypatch):
    monkeypatch.setattr(
        "app.services.historical_weather_service.requests.get",
        lambda *args, **kwargs: FakeResponse(_payload()),
    )

    with pytest.raises(ValueError, match="close enough to the satellite pass"):
        get_historical_weather_at_time(
            20.0059,
            73.7621,
            "2026-11-08T08:00:00Z",
            max_time_difference_minutes=90,
        )


def test_historical_weather_requires_timezone_aware_satellite_time():
    with pytest.raises(ValueError, match="timezone offset"):
        get_historical_weather_at_time(
            20.0059,
            73.7621,
            "2026-11-08T05:40:00",
        )


def test_historical_weather_rejects_misaligned_api_arrays(monkeypatch):
    payload = _payload()
    payload["hourly"]["wind_speed_10m"] = [2.4]

    monkeypatch.setattr(
        "app.services.historical_weather_service.requests.get",
        lambda *args, **kwargs: FakeResponse(payload),
    )

    with pytest.raises(ValueError, match="aligned hourly values"):
        get_historical_weather_at_time(
            20.0059,
            73.7621,
            "2026-11-08T05:40:00Z",
        )


def test_historical_weather_rejects_missing_values(monkeypatch):
    payload = _payload()
    payload["hourly"]["temperature_2m"][1] = None

    monkeypatch.setattr(
        "app.services.historical_weather_service.requests.get",
        lambda *args, **kwargs: FakeResponse(payload),
    )

    with pytest.raises(ValueError, match="missing the temperature"):
        get_historical_weather_at_time(
            20.0059,
            73.7621,
            datetime(2026, 11, 8, 5, 40, tzinfo=timezone.utc),
        )


def test_historical_weather_rejects_invalid_coordinates_and_tolerance():
    with pytest.raises(ValueError, match="outside its valid range"):
        get_historical_weather_at_time(
            120,
            73.7621,
            "2026-11-08T05:40:00Z",
        )

    with pytest.raises(ValueError, match="non-negative"):
        get_historical_weather_at_time(
            20.0059,
            73.7621,
            "2026-11-08T05:40:00Z",
            max_time_difference_minutes=-5,
        )


def test_historical_weather_retries_transient_connection_failure(monkeypatch):
    import requests

    from app.services import network_retry

    attempts = []

    def flaky_get(url, params, timeout):
        attempts.append(1)
        if len(attempts) == 1:
            raise requests.exceptions.ConnectionError(
                "Could not resolve host"
            )
        return FakeResponse(_payload())

    delays = []
    monkeypatch.setattr(
        "app.services.historical_weather_service.requests.get",
        flaky_get,
    )
    monkeypatch.setattr(network_retry.time, "sleep", delays.append)

    result = get_historical_weather_at_time(
        20.0059,
        73.7621,
        "2026-11-08T05:40:00Z",
    )

    assert result["temperature"] == 32.1
    assert len(attempts) == 2
    assert delays == [2]
