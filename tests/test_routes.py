import pytest

from app import create_app
from app import routes


@pytest.fixture
def client(monkeypatch):
    """Create a test client without making live weather API requests."""
    sample_weather = {
        "temperature": 34.2,
        "humidity": 55,
        "feels_like": 35.0,
        "wind_speed": 8.0,
        "weather_code": 1,
        "time": "2026-12-09T09:00",
        "source": "Test fixture",
        "is_live": True,
    }

    def fake_locations(city):
        locations = []
        for area in routes.CITY_DATA[city]["locations"]:
            item = area.copy()
            item["weather"] = sample_weather.copy()
            item["live_temp"] = sample_weather["temperature"]
            locations.append(item)
        return locations

    monkeypatch.setattr(
        routes, "get_city_locations_with_weather", fake_locations
    )
    monkeypatch.setattr(
        routes, "get_live_weather", lambda city: sample_weather.copy()
    )

    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/heat-map",
        "/area-analysis",
        "/predictions",
        "/recommendations",
        "/reports",
    ],
)
def test_main_pages_render(client, path):
    response = client.get(path)
    assert response.status_code == 200


def test_city_query_falls_back_to_supported_city(client):
    response = client.get("/?city=NotARealCity")
    assert response.status_code == 200
    assert b"Nashik" in response.data


def test_report_download_returns_pdf(client):
    response = client.get("/reports/download?city=Nashik")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.data.startswith(b"%PDF")
