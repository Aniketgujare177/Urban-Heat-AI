"""Historical weather observations aligned to satellite acquisition times.

ERA5-Seamless combines ERA5-Land temperature/humidity with ERA5 wind data.
These are reanalysis estimates, not neighbourhood weather-station readings.
Returned values must retain this mixed-model provenance in any dataset.
"""

from datetime import datetime, timezone
from math import isfinite

import requests

from app.services.network_retry import retry_transient_network


HISTORICAL_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_WEATHER_MODEL = "era5_seamless"
DEFAULT_MAX_TIME_DIFFERENCE_MINUTES = 90


def _parse_observation_datetime(value):
    """Parse an ISO-8601 timestamp and require an explicit UTC offset."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                "Satellite observation time must be a valid ISO-8601 timestamp."
            ) from exc
    else:
        raise TypeError(
            "Satellite observation time must be a datetime or ISO-8601 string."
        )

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Satellite observation time must include a timezone offset."
        )

    return parsed.astimezone(timezone.utc)


@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def get_historical_weather_at_time(
    latitude,
    longitude,
    observation_datetime,
    max_time_difference_minutes=DEFAULT_MAX_TIME_DIFFERENCE_MINUTES,
):
    """Return the nearest hourly ERA5-Seamless weather values to a satellite pass.

    The requested weather timestamp is matched in UTC. A result is rejected
    when the nearest available hourly value is farther away than the supplied
    tolerance, rather than silently pairing unrelated weather conditions.
    """
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be numeric.") from exc

    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Latitude or longitude is outside its valid range.")

    try:
        tolerance = float(max_time_difference_minutes)
    except (TypeError, ValueError) as exc:
        raise ValueError("Time-match tolerance must be numeric.") from exc

    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Time-match tolerance must be a non-negative number.")

    target_time = _parse_observation_datetime(observation_datetime)
    date_text = target_time.date().isoformat()

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": date_text,
        "end_date": date_text,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "wind_speed_10m"
        ),
        "models": HISTORICAL_WEATHER_MODEL,
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "cell_selection": "land",
    }

    response = requests.get(
        HISTORICAL_WEATHER_URL,
        params=params,
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()

    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temperatures = hourly.get("temperature_2m") or []
    humidities = hourly.get("relative_humidity_2m") or []
    wind_speeds = hourly.get("wind_speed_10m") or []

    lengths = {
        len(times),
        len(temperatures),
        len(humidities),
        len(wind_speeds),
    }
    if not times or len(lengths) != 1:
        raise ValueError(
            "Historical weather response is missing aligned hourly values."
        )

    parsed_times = []
    for value in times:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        parsed_times.append(parsed.astimezone(timezone.utc))

    nearest_index = min(
        range(len(parsed_times)),
        key=lambda index: abs(
            (parsed_times[index] - target_time).total_seconds()
        ),
    )
    matched_time = parsed_times[nearest_index]
    difference_minutes = abs(
        (matched_time - target_time).total_seconds()
    ) / 60

    if difference_minutes > tolerance:
        raise ValueError(
            "No historical weather hour is close enough to the satellite "
            f"pass ({difference_minutes:.0f} minutes away; "
            f"maximum allowed is {tolerance:g} minutes)."
        )

    values = {
        "temperature": temperatures[nearest_index],
        "humidity": humidities[nearest_index],
        "wind_speed": wind_speeds[nearest_index],
    }
    for name, value in values.items():
        if value is None:
            raise ValueError(
                f"Historical weather is missing the {name} value "
                "at the matched hour."
            )
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Historical weather returned an invalid {name} value."
            ) from exc
        if not isfinite(numeric_value):
            raise ValueError(
                f"Historical weather returned a non-finite {name} value."
            )
        values[name] = numeric_value

    return {
        **values,
        "observation_datetime": target_time.isoformat(),
        "matched_datetime": matched_time.isoformat(),
        "time_difference_minutes": round(difference_minutes, 1),
        "requested_latitude": latitude,
        "requested_longitude": longitude,
        "weather_grid_latitude": payload.get("latitude"),
        "weather_grid_longitude": payload.get("longitude"),
        "model": HISTORICAL_WEATHER_MODEL,
        "source": ("Open-Meteo Historical Weather API (ERA5-Seamless: "
                   "ERA5-Land temperature/humidity + ERA5 wind reanalysis)"),
        "temperature_unit": "°C",
        "humidity_unit": "%",
        "wind_speed_unit": "m/s",
    }
