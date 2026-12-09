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



def test_prediction_post_displays_exact_model_inputs(client, monkeypatch):
    sample_weather = {
        "temperature": 34.2,
        "humidity": 55,
        "feels_like": 35.0,
        "wind_speed": 8.0,
        "weather_code": 1,
        "time": "2026-12-09T09:00",
        "source": "Open-Meteo",
        "is_live": True,
    }
    captured_inputs = {}

    monkeypatch.setattr(
        routes, "get_location_weather",
        lambda latitude, longitude: sample_weather.copy()
    )

    def fake_predict_heat_risk(**kwargs):
        captured_inputs.update(kwargs)
        return {
            "risk": "Medium",
            "confidence": 72.5,
            "probabilities": {
                "High": 10.0,
                "Medium": 72.5,
                "Low": 17.5,
            },
            "model_type": "Random Forest",
            "data_type": "Synthetic training data",
        }

    monkeypatch.setattr(
        routes, "predict_heat_risk", fake_predict_heat_risk
    )

    response = client.post(
        "/predictions",
        data={
            "city": "Nashik",
            "area": "College Road",
            "vegetation": "24",
            "built_up_density": "85",
        },
    )

    assert response.status_code == 200
    assert captured_inputs == {
        "temperature": 34.2,
        "humidity": 55,
        "vegetation": 24.0,
        "wind_speed": 8.0,
        "built_up_density": 85.0,
    }
    assert b"Top-class probability" in response.data
    assert b"Input Data Used" in response.data
    assert b"Open-Meteo" in response.data
    assert b"Manual input" in response.data
