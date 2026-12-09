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



def test_prediction_post_uses_satellite_environmental_inputs(client, monkeypatch):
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
    vegetation_data = {
        "vegetation_percentage": 32.5,
        "mean_ndvi": 0.43,
        "satellite_date": "2026-12-08T05:12:00Z",
        "cloud_cover": 2.1,
        "source": "Sentinel-2 L2A",
    }
    built_up_data = {
        "built_up_percentage": 61.2,
        "dataset_year": 2021,
        "product_version": "v200",
        "source": "ESA WorldCover 2021 v200",
        "attribution": "© ESA WorldCover project 2021",
    }
    lst_data = {
        "mean_lst_c": 36.4,
        "median_lst_c": 35.8,
        "p90_lst_c": 39.2,
        "valid_pixels": 8,
        "total_pixels": 10,
        "valid_pixel_percentage": 80.0,
        "observation_date": "2026-12-01T05:00:00Z",
        "scene_id": "LC09_L2SP_TEST",
        "scene_cloud_cover": 4.2,
        "product_grid_resolution_m": 30,
        "native_thermal_resolution_m": 100,
        "scenes_evaluated": 5,
        "usable_scenes_compared": 3,
        "selection_strategy": "Highest valid-pixel coverage; newest acquisition wins ties",
        "max_st_uncertainty_k": 3.5,
        "source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
        "qa_mask": "cloud and uncertainty masks applied",
        "image": None,
    }
    captured_inputs = {}

    monkeypatch.setattr(
        routes, "get_location_weather",
        lambda latitude, longitude: sample_weather.copy()
    )
    monkeypatch.setattr(
        routes, "analyze_vegetation",
        lambda area_name, latitude, longitude: vegetation_data.copy()
    )
    monkeypatch.setattr(
        routes, "analyze_built_up_coverage",
        lambda area_name, latitude, longitude: built_up_data.copy()
    )
    monkeypatch.setattr(
        routes, "analyze_land_surface_temperature",
        lambda area_name, latitude, longitude: lst_data.copy()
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
        data={"city": "Nashik", "area": "College Road"},
    )

    assert response.status_code == 200
    assert captured_inputs == {
        "temperature": 34.2,
        "humidity": 55,
        "vegetation": 32.5,
        "wind_speed": 8.0,
        "built_up_density": 61.2,
    }
    assert b"Top-class probability" in response.data
    assert b"Input Data Used" in response.data
    assert b"Sentinel-2 L2A" in response.data
    assert b"ESA WorldCover 2021 v200" in response.data
    assert b"ESA WorldCover project 2021" in response.data
    assert b"Share of valid mapped pixels" in response.data
    assert b"Land Surface Temperature (Landsat)" in response.data
    assert "36.4°C".encode("utf-8") in response.data
    assert b"30 m product grid" in response.data
    assert b"native resolution: 100 m" in response.data
    assert b"Highest valid-pixel coverage" in response.data
    assert b"Evaluated 5 scene(s)" in response.data
    assert b"Maximum accepted ST_QA uncertainty:" in response.data
    assert b"not yet an input to the existing Random Forest model" in response.data
    assert b"32.5%" in response.data
    assert b"61.2%" in response.data
    assert b"Manual input" not in response.data


def test_prediction_is_blocked_when_satellite_data_is_missing(client, monkeypatch):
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
    predictor_called = False

    monkeypatch.setattr(
        routes, "get_location_weather",
        lambda latitude, longitude: sample_weather.copy()
    )

    def unavailable_vegetation(*args, **kwargs):
        raise RuntimeError("Sentinel-2 unavailable")

    monkeypatch.setattr(
        routes, "analyze_vegetation", unavailable_vegetation
    )
    monkeypatch.setattr(
        routes, "analyze_built_up_coverage",
        lambda *args, **kwargs: {"built_up_percentage": 55.0}
    )
    monkeypatch.setattr(
        routes, "analyze_land_surface_temperature",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Landsat unavailable")
        )
    )

    def fake_predict_heat_risk(**kwargs):
        nonlocal predictor_called
        predictor_called = True
        return {}

    monkeypatch.setattr(
        routes, "predict_heat_risk", fake_predict_heat_risk
    )

    response = client.post(
        "/predictions",
        data={"city": "Nashik", "area": "College Road"},
    )

    assert response.status_code == 200
    assert not predictor_called
    assert b"Prediction was not run" in response.data
    assert b"Sentinel-2 vegetation analysis is unavailable" in response.data
