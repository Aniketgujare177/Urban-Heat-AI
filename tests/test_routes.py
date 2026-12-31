from pathlib import Path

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


def test_health_endpoint_returns_status(client):
    """Health checks must not trigger weather or satellite network requests."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "ok",
        "service": "urban-heat-ai",
    }


def test_translation_script_is_served_with_three_locales(client):
    response = client.get("/static/js/translations.js")

    assert response.status_code == 200
    script = response.get_data(as_text=True)
    assert "pageTextTranslations" in script
    assert "mr:" in script
    assert "hi:" in script
    assert "Object.entries(translations.en)" in script
    assert "translations.mr[key]" in script
    assert "translations.hi[key]" in script
    assert "pageTextTranslations[englishText]" in script
    assert "Object.prototype.hasOwnProperty.call(pageTextTranslations, englishText)" in script
    assert "ऐतिहासिक भूपृष्ठ तापमान" in script
    assert "ऐतिहासिक भूमि सतह तापमान" in script
    assert "Satellite Environmental Analysis" in script
    assert "cityReportPageTitle" in script
    assert "reportGenerateButton" in script
    assert "शहरस्तरीय पर्यावरणीय माहिती" in script
    assert "शहर-स्तरीय पर्यावरणीय जानकारी" in script
    assert "profileSourceAvailability" in script
    assert "profileHistoryNotLoaded" in script
    assert "वस्ती पर्यावरण माहिती" in script
    assert "मोहल्ला पर्यावरण जानकारी" in script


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


def test_city_comparison_chart_styles_use_shared_theme_tokens():
    city_template_path = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "templates"
        / "city_comparison.html"
    )
    city_template = city_template_path.read_text(encoding="utf-8")

    assert "background: var(--surface);" in city_template
    assert "color: var(--text);" in city_template
    assert "background: var(--primary-soft);" in city_template
    assert "border: 1px solid var(--border);" in city_template
    assert "color: var(--muted);" in city_template
    assert "box-shadow: var(--focus-ring);" in city_template


def test_recommendations_navigation_link_is_well_formed_on_mobile_dock(client):
    response = client.get("/recommendations?city=Nashik")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'href="/recommendations"' in html
    assert 'class="nav-link active"' in html
    assert '<i class="bi bi-lightbulb"></i>' in html
    assert "<span>Recommendations</span>" in html


def test_shared_loading_feedback_is_added_to_long_running_forms():
    root = Path(__file__).resolve().parents[1] / "app" / "templates"
    base = (root / "base.html").read_text(encoding="utf-8")
    environmental = (root / "environmental_intelligence.html").read_text(encoding="utf-8")
    predictions = (root / "predictions.html").read_text(encoding="utf-8")
    comparison = (root / "city_comparison.html").read_text(encoding="utf-8")
    reports = (root / "reports.html").read_text(encoding="utf-8")

    assert 'form.hasAttribute("data-loading-feedback")' in base
    assert 'form.setAttribute("aria-busy", "true")' in base
    assert 'button.setAttribute("aria-busy", "true")' in base
    assert 'spinner.className = "spinner-border spinner-border-sm me-2"' in base

    assert 'class="environment-selector-form" data-loading-feedback' in environmental
    assert 'class="environment-history-form" data-loading-feedback' in environmental
    assert 'method="GET" data-loading-feedback' in predictions
    assert 'method="POST" data-loading-feedback' in predictions
    assert 'class="city-comparison-settings-form" data-loading-feedback' in comparison
    assert 'class="report-run-form" data-loading-feedback' in reports
    assert 'data-i18n="reportGenerateButton"' in reports


def test_brand_favicon_is_served_and_linked_from_workspace_pages(client):
    page = client.get("/")

    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'rel="icon" type="image/svg+xml"' in html
    assert "/static/favicon.svg" in html

    favicon = client.get("/static/favicon.svg")
    assert favicon.status_code == 200
    assert favicon.mimetype == "image/svg+xml"
    assert "<svg" in favicon.get_data(as_text=True)


def test_city_query_falls_back_to_supported_city(client):
    response = client.get("/?city=NotARealCity")
    assert response.status_code == 200
    assert b"Nashik" in response.data


def test_report_download_returns_pdf(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "add_ai_predictions_to_locations",
        lambda locations: 0,
    )
    response = client.get("/reports/download?city=Nashik")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.data.startswith(b"%PDF")
    assert "Urban_Heat_Environmental_Report_Nashik.pdf" in response.headers["Content-Disposition"]


def test_reports_do_not_fetch_external_data_until_generate_action(client, monkeypatch):
    def unexpected_fetch(city):
        raise AssertionError("Reports must wait for the explicit Generate action")

    monkeypatch.setattr(routes, "get_city_locations_with_weather", unexpected_fetch)

    response = client.get("/reports?city=Nashik")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "City-wide Environmental Insights" in html
    assert "Ready to generate a city report" in html
    assert "ON-DEMAND ANALYSIS" in html
    assert "Generate environmental report" in html


def test_reports_generates_live_city_environmental_insights(client, monkeypatch):
    def fake_predictions(locations):
        for index, area in enumerate(locations):
            if index < 2:
                area["ai_prediction_inputs"] = {
                    "temperature": area["weather"]["temperature"],
                    "humidity": area["weather"]["humidity"],
                    "vegetation": 20.0 + index * 10,
                    "wind_speed": 3.0,
                    "built_up_density": 60.0 - index * 10,
                }
                area["ai_prediction_sources"] = {
                    "weather": "Test Open-Meteo",
                    "weather_time": "2026-12-11T10:00",
                    "vegetation": "Sentinel-2 L2A",
                    "vegetation_date": "2026-12-10T05:00:00Z",
                    "built_up": "ESA WorldCover 2021 v200",
                    "built_up_reference_year": 2021,
                }
                area["ai_prediction"] = {
                    "risk": "High" if index == 0 else "Medium",
                    "confidence": 80.0,
                    "probabilities": {
                        "High": 80.0 if index == 0 else 10.0,
                        "Medium": 10.0 if index == 0 else 80.0,
                        "Low": 10.0,
                    },
                    "model_type": "Random Forest",
                    "data_type": "Synthetic training data",
                }
            else:
                area["ai_prediction_inputs"] = None
                area["ai_prediction_sources"] = None
                area["ai_prediction"] = None
        return 2

    monkeypatch.setattr(routes, "add_ai_predictions_to_locations", fake_predictions)

    response = client.get("/reports?city=Nashik&run=1")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Nashik" in html
    assert "environmental overview" in html
    assert "FRESH DATA SNAPSHOT" in html
    assert "LIVE WEATHER" in html
    assert "SENTINEL-2" in html
    assert "ESA WORLDCOVER" in html
    assert "COMPLETE SATELLITE INPUTS" in html
    assert "2 / 4" in html
    assert "City environmental findings" in html
    assert "Independent metric highlights" in html
    assert "Neighbourhood environmental measurements" in html
    assert "College Road" in html
    assert "Gangapur Road" in html
    assert "View" in html
    assert "synthetic training data" in html.lower()
    assert "Download environmental PDF" in html


def test_build_city_report_rows_excludes_demo_and_invalid_measurements():
    locations = [
        {
            "name": "Area A",
            "weather": {"is_live": False, "temperature": 44.0},
            "ai_prediction_inputs": {
                "vegetation": 120.0,
                "built_up_density": 70.0,
            },
            "ai_prediction": {
                "risk": "High",
                "confidence": -2.0,
                "probabilities": {"High": 20.0, "Medium": 30.0, "Low": 50.0},
            },
        },
        {
            "name": "Area B",
            "weather": {"is_live": True, "temperature": float("nan")},
            "ai_prediction_inputs": None,
            "ai_prediction": None,
        },
    ]

    rows = routes.build_city_report_rows(locations)

    assert rows[0]["temperature"] is None
    assert rows[0]["vegetation"] is None
    assert rows[0]["built_up"] == 70.0
    assert rows[0]["risk"] == "High"
    assert rows[0]["confidence"] is None
    assert rows[0]["intensity"] == 35.0
    assert rows[1]["temperature"] is None


def test_responsive_design_system_supports_tablet_and_mobile_navigation():
    css_path = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "static"
        / "css"
        / "design-system.css"
    )
    css = css_path.read_text(encoding="utf-8")

    assert "@media (max-width: 768px)" in css
    assert "height: calc(70px + env(safe-area-inset-bottom))" in css
    assert "display: block !important;" in css
    assert "width: 100%;" in css
    assert "overflow-x: auto;" in css
    assert ".report-table-wrap" in css
    assert "@media (max-width: 360px)" in css
    assert "flex: 0 1 auto;" in css
    assert "flex: 0 0 68px;" in css
    assert "-webkit-line-clamp: 2;" in css
    assert "scrollbar-color: var(--primary) transparent;" in css
    assert ".environment-history-form" in css
    assert ".city-comparison-settings-form" in css
    assert "@media (min-width: 769px) and (max-width: 900px)" in css
    assert "grid-template-columns: minmax(0, 0.85fr) minmax(0, 1.35fr);" in css
    assert "grid-column: 1 / -1;" in css
    assert ".environment-selector-form > button" in css
    assert ".city-ranking-grid" in css
    assert "grid-template-columns: minmax(0, 1fr) !important;" in css
    assert ".city-ranking-row" in css
    assert "grid-template-columns: 25px minmax(0, 1fr) max-content;" in css

    city_template_path = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "templates"
        / "city_comparison.html"
    )
    city_template = city_template_path.read_text(encoding="utf-8")
    assert 'class="stats-grid city-ranking-grid"' in city_template
    assert 'class="city-ranking-value"' in city_template
    assert "grid-template-columns: minmax(0, 1fr);" in css
    assert "/* Mobile dashboard overflow correction */" in css
    assert ".topbar-actions .theme-button" in css
    assert "align-self: stretch;" in css
    assert ".weather-overview > .card-heading .status-tag" in css


def test_dashboard_weather_snapshot_uses_only_finite_live_observations():
    locations = [
        {
            "name": "Cooler Area",
            "weather": {"temperature": 28.2, "is_live": True},
        },
        {
            "name": "Warmest Area",
            "weather": {"temperature": 32.6, "is_live": True},
        },
        {
            "name": "Demo Area",
            "weather": {"temperature": 41.0, "is_live": False},
        },
        {
            "name": "Invalid Area",
            "weather": {"temperature": float("nan"), "is_live": True},
        },
    ]

    snapshot = routes.build_dashboard_weather_snapshot(locations)

    assert snapshot == {
        "total_count": 4,
        "live_count": 2,
        "average_temperature": 30.4,
        "warmest_area": "Warmest Area",
        "warmest_temperature": 32.6,
    }


def test_dashboard_renders_live_neighbourhood_weather_snapshot(client):
    response = client.get("/?city=Nagpur")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Neighbourhood Weather Snapshot" in html
    assert "4 / 4" in html
    assert "34.2°C" in html
    assert "not satellite land-surface temperature" in html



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


def test_historical_analysis_renders_monthly_landsat_observations(
    client, monkeypatch
):
    sample_history = {
        "area_name": "College Road",
        "source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
        "period_start": "2023-12-09",
        "period_end": "2026-12-09",
        "years_requested": 3,
        "observations": [
            {
                "month": "2025-11",
                "observation_date": "2025-11-08T05:00:00Z",
                "scene_id": "LC09_L2SP_TEST_NOV_2025",
                "mean_lst_c": 33.5,
                "median_lst_c": 33.2,
                "p90_lst_c": 35.1,
                "valid_pixels": 900,
                "total_pixels": 1295,
                "valid_pixel_percentage": 69.5,
                "scene_cloud_cover": 5.0,
            },
            {
                "month": "2026-10",
                "observation_date": "2026-10-15T05:00:00Z",
                "scene_id": "LC08_L2SP_TEST_OCT",
                "mean_lst_c": 33.4,
                "median_lst_c": 33.1,
                "p90_lst_c": 35.0,
                "valid_pixels": 1000,
                "total_pixels": 1295,
                "valid_pixel_percentage": 77.22,
                "scene_cloud_cover": 8.0,
            },
            {
                "month": "2026-11",
                "observation_date": "2026-11-08T05:00:00Z",
                "scene_id": "LC09_L2SP_TEST_NOV",
                "mean_lst_c": 34.2,
                "median_lst_c": 33.9,
                "p90_lst_c": 35.88,
                "valid_pixels": 1295,
                "total_pixels": 1295,
                "valid_pixel_percentage": 100.0,
                "scene_cloud_cover": 0.53,
            },
        ],
        "months_with_data": 2,
        "months_without_usable_data": ["2026-09"],
        "scenes_evaluated": 6,
        "usable_scenes_compared": 2,
        "minimum_valid_coverage_percentage": 20.0,
        "max_candidates_per_month": 2,
        "selection_strategy": (
            "Best valid-pixel coverage per calendar month; "
            "newest acquisition wins coverage ties"
        ),
        "product_grid_resolution_m": 30,
        "native_thermal_resolution_m": 100,
        "max_st_uncertainty_k": 3.5,
        "qa_mask": "quality filters",
    }
    captured = {}

    def fake_history(**kwargs):
        captured.update(kwargs)
        return sample_history

    monkeypatch.setattr(
        routes,
        "analyze_land_surface_temperature_history",
        fake_history,
    )

    response = client.get(
        "/historical-analysis?city=Nashik&area=College%20Road&load=1&years=3"
    )

    assert response.status_code == 200
    assert captured["area_name"] == "College Road"
    assert captured["years"] == 3
    assert captured["min_valid_coverage"] == 0.20
    assert b"Historical Land Surface Temperature" in response.data
    assert b"2026-10" in response.data
    assert b"2026-11" in response.data
    assert b"Same-month comparison across years" in response.data
    assert b"Seasonal heat comparison" in response.data
    assert b"Southwest monsoon" in response.data
    assert b"at least two-thirds of its months" in response.data
    assert b"November" in response.data
    assert b"2025" in response.data
    assert b"2026" in response.data
    assert b"34.2" in response.data
    assert b"1000/1295" in response.data
    assert b"Do not interpret this chart alone" in response.data


def test_historical_analysis_requires_a_selected_neighbourhood(client):
    response = client.get("/historical-analysis?city=Nashik")

    assert response.status_code == 200
    assert b"Select Neighbourhood" in response.data
    assert b"Choose neighbourhood" in response.data


def test_historical_navigation_does_not_start_archive_scan(client, monkeypatch):
    def unexpected_archive_scan(**kwargs):
        raise AssertionError("Archive scan must wait for explicit Load action")

    monkeypatch.setattr(
        routes,
        "analyze_land_surface_temperature_history",
        unexpected_archive_scan,
    )

    response = client.get(
        "/historical-analysis?city=Nashik&area=College%20Road"
    )

    assert response.status_code == 200
    assert b"Ready to scan the Landsat archive" in response.data
    assert b"1 year" in response.data
    assert b"Load Historical Analysis" in response.data


def test_historical_analysis_accepts_selected_one_year_period(client, monkeypatch):
    captured = {}

    def fake_history(**kwargs):
        captured.update(kwargs)
        return {
            "area_name": "College Road",
            "source": "Landsat",
            "period_start": "2025-12-09",
            "period_end": "2026-12-09",
            "observations": [],
            "months_with_data": 0,
            "months_without_usable_data": [],
            "scenes_evaluated": 0,
            "usable_scenes_compared": 0,
            "minimum_valid_coverage_percentage": 20.0,
            "max_candidates_per_month": 1,
            "product_grid_resolution_m": 30,
            "native_thermal_resolution_m": 100,
        }

    monkeypatch.setattr(
        routes,
        "analyze_land_surface_temperature_history",
        fake_history,
    )

    response = client.get(
        "/historical-analysis?city=Nashik&area=College%20Road&load=1&years=1"
    )

    assert response.status_code == 200
    assert captured["years"] == 1
    assert captured["max_candidates_per_month"] == 2
    assert b"Historical LST" in response.data


def test_historical_chart_uses_real_month_spacing_and_breaks_missing_months():
    observations = [
        {"month": "2026-02", "mean_lst_c": 36.45, "scene_id": "FEB"},
        {"month": "2026-03", "mean_lst_c": 41.19, "scene_id": "MAR"},
        {"month": "2026-04", "mean_lst_c": 46.32, "scene_id": "APR"},
        {"month": "2026-05", "mean_lst_c": 43.09, "scene_id": "MAY"},
        {"month": "2026-11", "mean_lst_c": 34.22, "scene_id": "NOV"},
    ]

    points, segments, _y_ticks, x_labels = routes._build_historical_chart(
        observations
    )

    assert len(points) == 5
    assert points[0]["x"] == pytest.approx(76.0)
    assert points[-1]["x"] == pytest.approx(960.0)

    # February-to-March is one month; May-to-November is six months.
    feb_to_mar = points[1]["x"] - points[0]["x"]
    may_to_nov = points[4]["x"] - points[3]["x"]
    assert may_to_nov == pytest.approx(feb_to_mar * 6, abs=0.02)

    # Feb-May is one continuous monthly run. November is isolated after
    # the June-October data gap and must not be joined with a line.
    assert len(segments) == 1
    assert len(segments[0].split()) == 4
    assert "960.0" not in segments[0]

    assert [item["label"] for item in x_labels] == [
        "2026-02", "2026-05", "2026-08", "2026-11"
    ]


def test_same_month_comparison_compares_only_observed_years():
    observations = [
        {
            "month": "2024-02",
            "mean_lst_c": 36.55,
            "valid_pixel_percentage": 100.0,
        },
        {
            "month": "2025-02",
            "mean_lst_c": 35.65,
            "valid_pixel_percentage": 100.0,
        },
        {
            "month": "2026-02",
            "mean_lst_c": 36.45,
            "valid_pixel_percentage": 100.0,
        },
        {
            "month": "2024-03",
            "mean_lst_c": 44.06,
            "valid_pixel_percentage": 100.0,
        },
        {
            "month": "2026-03",
            "mean_lst_c": 41.19,
            "valid_pixel_percentage": 100.0,
        },
        {
            "month": "2026-11",
            "mean_lst_c": 34.22,
            "valid_pixel_percentage": 100.0,
        },
    ]

    years, comparisons = routes._build_same_month_comparison(observations)
    by_month = {row["month_name"]: row for row in comparisons}

    assert years == [2024, 2025, 2026]
    assert by_month["February"]["temperatures"] == {
        "2024": 36.55,
        "2025": 35.65,
        "2026": 36.45,
    }
    assert by_month["February"]["change_c"] == -0.10
    assert by_month["February"]["comparison_start_year"] == 2024
    assert by_month["February"]["comparison_end_year"] == 2026

    # March compares its actual 2024 and 2026 observations; no 2025
    # value is invented or interpolated.
    assert by_month["March"]["temperatures"] == {
        "2024": 44.06,
        "2026": 41.19,
    }
    assert by_month["March"]["change_c"] == -2.87

    # A single November observation is displayed but has no year-to-year delta.
    assert by_month["November"]["temperatures"] == {"2026": 34.22}
    assert by_month["November"]["change_c"] is None


def test_same_month_comparison_handles_empty_history():
    years, comparisons = routes._build_same_month_comparison([])

    assert years == []
    assert comparisons == []



def test_seasonal_comparison_uses_imd_month_groups_and_requires_coverage():
    def record(month, mean, coverage=100.0):
        return {
            "month": month,
            "mean_lst_c": mean,
            "valid_pixel_percentage": coverage,
        }

    observations = [
        # Winter: Jan-Feb (both months required)
        record("2024-01", 30.0), record("2024-02", 32.0),
        record("2025-01", 31.0), record("2025-02", 33.0),
        record("2026-01", 32.0), record("2026-02", 34.0),

        # Pre-monsoon: March-May (2 of 3 required)
        record("2024-03", 40.0), record("2024-04", 42.0),
        record("2025-03", 41.0),  # Insufficient: only 1 of 3
        record("2026-03", 42.0), record("2026-04", 43.0),
        record("2026-05", 44.0),

        # Southwest monsoon: June-September (3 of 4 required)
        record("2024-06", 34.0), record("2024-07", 35.0),
        record("2024-08", 36.0),
        record("2025-06", 36.0), record("2025-07", 37.0),
        record("2025-09", 38.0),
        record("2026-06", 35.0),  # Insufficient: only 1 of 4

        # Post-monsoon: October-December (2 of 3 required)
        record("2024-10", 32.0), record("2024-11", 31.0),
        record("2025-10", 33.0), record("2025-12", 32.0),
        record("2026-10", 31.0), record("2026-11", 30.0),
        record("2026-12", 29.0),
    ]

    years, seasons = routes._build_seasonal_comparison(observations)
    by_name = {season["season_name"]: season for season in seasons}

    assert years == [2024, 2025, 2026]

    winter = by_name["Winter"]
    assert winter["yearly_values"] == {
        "2024": 31.0, "2025": 32.0, "2026": 33.0
    }
    assert winter["change_c"] == 2.0

    pre_monsoon = by_name["Pre-monsoon"]
    assert pre_monsoon["yearly_values"]["2024"] == 41.0
    assert pre_monsoon["yearly_values"]["2025"] is None
    assert pre_monsoon["yearly_values"]["2026"] == 43.0
    assert pre_monsoon["change_c"] == 2.0
    assert pre_monsoon["yearly_details"]["2025"]["sufficient"] is False

    monsoon = by_name["Southwest monsoon"]
    assert monsoon["yearly_values"]["2024"] == 35.0
    assert monsoon["yearly_values"]["2025"] == 37.0
    assert monsoon["yearly_values"]["2026"] is None
    assert monsoon["change_c"] == 2.0

    post_monsoon = by_name["Post-monsoon"]
    assert post_monsoon["yearly_values"]["2024"] == 31.5
    assert post_monsoon["yearly_values"]["2025"] == 32.5
    assert post_monsoon["yearly_values"]["2026"] == 30.0
    assert post_monsoon["change_c"] == -1.5


def test_seasonal_comparison_handles_empty_observations():
    years, seasons = routes._build_seasonal_comparison([])

    assert years == []
    assert len(seasons) == 4
    assert all(season["change_c"] is None for season in seasons)

def test_heat_map_exposes_switchable_basemaps_and_risk_overlay(client):
    response = client.get("/heat-map")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Street map" in html
    assert "Satellite imagery" in html
    assert "Terrain" in html
    assert "Demonstration risk markers" in html
    assert "risk-pin-marker" in html
    assert "markerClusterGroup" in html
    assert "spiderfyOnMaxZoom" in html
    assert "spiderfyDistanceMultiplier" in html
    assert "maxClusterRadius" in html
    assert "risk-marker-cluster" in html
    assert "L.control.layers" in html
    assert "leaflet.fullscreen" in html
    assert "fitBounds" in html
    assert 'style="width:100%;height:100%;"' in html
    assert 'style="position:relative;width:100%;height:100%;padding-bottom:0;"' in html
    assert "height:0;padding-bottom:60%;" not in html


def test_heat_map_data_coverage_counts_only_live_and_provenanced_inputs():
    locations = [
        {
            "weather": {"temperature": 29.1, "is_live": True},
            "ai_prediction_sources": {
                "vegetation": "Sentinel-2 L2A",
                "built_up": "ESA WorldCover 2021 v200",
            },
        },
        {
            "weather": {"temperature": 34.0, "is_live": False},
            "ai_prediction_sources": {
                "vegetation": "Sentinel-2 L2A",
                "built_up": "ESA WorldCover 2021 v200",
            },
            "ai_prediction": {"risk": "High"},
        },
        {
            "weather": {"temperature": float("nan"), "is_live": True},
            "ai_prediction_sources": {},
        },
        {
            "weather": {"temperature": 31.4, "is_live": True},
            "ai_prediction_sources": {
                "vegetation": "Sentinel-2 L2A",
                "built_up": "ESA WorldCover 2021 v200",
            },
            "ai_prediction": {"risk": "Medium"},
        },
    ]

    ai_coverage = routes.build_heat_map_data_coverage(locations, ai_mode=True)
    demo_coverage = routes.build_heat_map_data_coverage(locations, ai_mode=False)

    assert ai_coverage == {
        "total_count": 4,
        "live_weather_count": 2,
        "complete_input_count": 2,
        "prediction_count": 1,
        "ai_mode": True,
    }
    assert demo_coverage == {
        "total_count": 4,
        "live_weather_count": 2,
        "complete_input_count": None,
        "prediction_count": None,
        "ai_mode": False,
    }


def test_demo_heat_map_explains_coverage_and_available_controls(client):
    response = client.get("/heat-map?city=Nagpur")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Map Data Coverage" in html
    assert "4 / 4" in html
    assert "Not requested" in html
    assert "Not run" in html
    assert "Demonstration risk labels are configured sample data." in html
    assert "Basemaps" in html
    assert "Neighbourhood markers" in html
    assert "Run the AI map to request satellite measurements." in html




def test_ai_heat_map_uses_ai_predictions_and_not_demo_markers(client, monkeypatch):
    def fake_predictions(locations):
        for index, area in enumerate(locations):
            risk = ("High", "Medium", "Low", "Medium")[index]
            area["ai_prediction"] = {
                "risk": risk,
                "confidence": 81.5,
                "probabilities": {"High": 81.5, "Medium": 12.0, "Low": 6.5},
                "model_type": "Random Forest",
                "data_type": "Synthetic training data",
            }
            area["ai_prediction_sources"] = {
                "weather": "Open-Meteo",
                "weather_time": "2026-12-10T14:45",
                "vegetation": "Sentinel-2 L2A",
                "vegetation_date": "2026-12-09T05:00:00Z",
                "built_up": "ESA WorldCover 2021 v200",
                "built_up_reference_year": 2021,
            }
            area["ai_prediction_generated_at"] = "10 Dec 2026, 03:45:00 PM +0530"
        return len(locations)

    monkeypatch.setattr(
        routes, "add_ai_predictions_to_locations", fake_predictions
    )

    response = client.get("/heat-map?city=Nashik&mode=ai")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "AI-predicted risk markers" in html
    assert "risk-pin-marker" in html
    assert "markerClusterGroup" in html
    assert "spiderfyOnMaxZoom" in html
    assert "AI risk intensity" in html
    assert "L.heatLayer" in html
    assert "AI MODE" in html
    assert "4 / 4" in html
    assert "This is a model-derived visualization index, not measured temperature." in html
    assert "Demonstration risk markers" not in html
    assert "EXPERIMENTAL AI PREDICTIONS" in html
    assert "4 of 4" in html
    assert "Model confidence" in html
    assert "Input sources" in html
    assert "Open-Meteo" in html
    assert "Sentinel-2 L2A" in html
    assert "ESA WorldCover 2021 v200" in html
    assert "10 Dec 2026, 03:45:00 PM +0530" in html
    assert "AI risk intensity scale" in html
    assert "Average Risk Intensity" in html
    assert "High Risk" in html
    assert "81.5%" in html
    assert "synthetic data" in html.lower()


def test_ai_prediction_helper_uses_live_weather_and_satellite_inputs(monkeypatch):
    location = {
        "name": "College Road",
        "lat": 20.0059,
        "lon": 73.7621,
        "weather": {
            "temperature": 31.4,
            "humidity": 28,
            "wind_speed": 4.7,
            "time": "2026-12-10T14:45",
            "source": "Open-Meteo",
            "is_live": True,
        },
    }
    captured = {}

    monkeypatch.setattr(
        routes,
        "analyze_vegetation",
        lambda **kwargs: {
            "vegetation_percentage": 32.5,
            "satellite_date": "2026-12-09T05:00:00Z",
            "source": "Sentinel-2 L2A",
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_built_up_coverage",
        lambda **kwargs: {
            "built_up_percentage": 61.2,
            "dataset_year": 2021,
            "source": "ESA WorldCover 2021 v200",
        },
    )

    def fake_predict(**kwargs):
        captured.update(kwargs)
        return {
            "risk": "Medium",
            "confidence": 72.5,
            "probabilities": {"High": 10.0, "Medium": 72.5, "Low": 17.5},
            "model_type": "Random Forest",
            "data_type": "Synthetic training data",
        }

    monkeypatch.setattr(routes, "predict_heat_risk", fake_predict)

    count = routes.add_ai_predictions_to_locations([location])

    assert count == 1
    assert captured == {
        "temperature": 31.4,
        "humidity": 28,
        "vegetation": 32.5,
        "wind_speed": 4.7,
        "built_up_density": 61.2,
    }
    assert location["ai_prediction"]["risk"] == "Medium"
    assert location["ai_prediction_sources"] == {
        "weather": "Open-Meteo",
        "weather_time": "2026-12-10T14:45",
        "vegetation": "Sentinel-2 L2A",
        "vegetation_date": "2026-12-09T05:00:00Z",
        "built_up": "ESA WorldCover 2021 v200",
        "built_up_reference_year": 2021,
    }


def test_ai_prediction_helper_does_not_predict_without_live_weather(monkeypatch):
    location = {
        "name": "College Road",
        "lat": 20.0059,
        "lon": 73.7621,
        "weather": {
            "temperature": None,
            "humidity": None,
            "wind_speed": None,
            "is_live": False,
        },
    }

    def unexpected_prediction(**kwargs):
        raise AssertionError("Prediction must not run without live weather")

    monkeypatch.setattr(routes, "predict_heat_risk", unexpected_prediction)

    count = routes.add_ai_predictions_to_locations([location])

    assert count == 0
    assert location["ai_prediction"] is None
    assert location["ai_prediction_error"] == "Live weather unavailable"


def test_ai_risk_intensity_uses_expected_class_severity():
    locations = [
        {
            "lat": 20.0,
            "lon": 73.7,
            "ai_prediction": {
                "probabilities": {
                    "High": 75.0,
                    "Medium": 20.0,
                    "Low": 5.0,
                }
            },
        },
        {
            "lat": 20.1,
            "lon": 73.8,
            "ai_prediction": {
                "probabilities": {
                    "High": 0.0,
                    "Medium": 80.0,
                    "Low": 20.0,
                }
            },
        },
        {
            "lat": 20.2,
            "lon": 73.9,
            "ai_prediction": {
                "probabilities": {
                    "High": 0.0,
                    "Medium": 0.0,
                    "Low": 100.0,
                }
            },
        },
        {
            "lat": 20.3,
            "lon": 73.9,
            "ai_prediction": None,
        },
    ]

    points = routes.build_ai_risk_intensity_points(locations)

    assert points == [
        [20.0, 73.7, 0.85],
        [20.1, 73.8, 0.4],
    ]


def test_ai_prediction_summary_counts_only_successful_model_outputs():
    locations = [
        {
            "ai_prediction": {
                "risk": "High",
                "probabilities": {"High": 80.0, "Medium": 10.0, "Low": 10.0},
            }
        },
        {
            "ai_prediction": {
                "risk": "Medium",
                "probabilities": {"High": 0.0, "Medium": 70.0, "Low": 30.0},
            }
        },
        {
            "ai_prediction": {
                "risk": "Low",
                "probabilities": {"High": 0.0, "Medium": 0.0, "Low": 100.0},
            }
        },
        {"ai_prediction": None},
    ]

    summary = routes.build_ai_prediction_summary(locations)

    assert summary == {
        "high_count": 1,
        "medium_count": 1,
        "low_count": 1,
        "unavailable_count": 1,
        "predicted_count": 3,
        "average_intensity": 40.0,
    }


def test_ai_prediction_popup_shows_probabilities_intensity_and_sources():
    area = {
        "name": "College & Road",
        "weather": {
            "temperature": 31.4,
            "is_live": True,
            "time": "2026-12-10T14:45",
        },
        "ai_prediction": {
            "risk": "Medium",
            "confidence": 72.5,
            "probabilities": {
                "High": 10.0,
                "Medium": 72.5,
                "Low": 17.5,
            },
        },
        "ai_prediction_sources": {
            "weather": "Open-Meteo",
            "weather_time": "2026-12-10T14:45",
            "vegetation": "Sentinel-2 L2A",
            "vegetation_date": "2026-12-09T05:00:00Z",
            "built_up": "ESA WorldCover 2021 v200",
            "built_up_reference_year": 2021,
        },
    }

    popup = routes.build_ai_prediction_popup_html(area)

    assert "College &amp; Road" in popup
    assert "MEDIUM" in popup
    assert "10.00%" in popup
    assert "72.50%" in popup
    assert "17.50%" in popup
    assert "Expected risk intensity" in popup
    assert "46.2 / 100" in popup
    assert "Open-Meteo" in popup
    assert "2026-12-10T14:45" in popup
    assert "Sentinel-2 L2A" in popup
    assert "2026-12-09T05:00:00Z" in popup
    assert "ESA WorldCover 2021 v200" in popup
    assert "2021" in popup
    assert "Synthetic training data" in popup


def test_ai_prediction_popup_handles_missing_probability_and_source_fields():
    area = {
        "name": "Sample Area",
        "weather": {"is_live": False},
        "ai_prediction": {
            "risk": "Low",
            "confidence": 88.0,
            "probabilities": {"Low": 88.0},
        },
        "ai_prediction_sources": {},
    }

    popup = routes.build_ai_prediction_popup_html(area)

    assert "Sample Area" in popup
    assert "Unavailable" in popup
    assert "88.00%" in popup
    assert "Low" in popup


def test_environmental_intelligence_loads_real_metric_sections(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_location_weather",
        lambda lat, lon: {
            "temperature": 31.4,
            "humidity": 28,
            "feels_like": 31.0,
            "wind_speed": 4.7,
            "time": "2026-12-10T14:45",
            "source": "Open-Meteo",
            "is_live": True,
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_vegetation",
        lambda **kwargs: {
            "mean_ndvi": 0.238,
            "vegetation_percentage": 32.54,
            "satellite_date": "2026-12-09T05:00:00Z",
            "cloud_cover": 4.2,
            "source": "Sentinel-2 L2A",
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_built_up_coverage",
        lambda **kwargs: {
            "built_up_percentage": 61.2,
            "dataset_year": 2021,
            "product_version": "v200",
            "spatial_resolution_m": 10,
            "source": "ESA WorldCover 2021 v200",
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_land_surface_temperature",
        lambda **kwargs: {
            "mean_lst_c": 34.2,
            "median_lst_c": 33.9,
            "p90_lst_c": 37.8,
            "valid_pixel_percentage": 55.4,
            "observation_date": "2026-12-08T05:30:00Z",
            "source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
        },
    )
    monkeypatch.setattr(
        routes,
        "predict_heat_risk",
        lambda **kwargs: {
            "risk": "Medium",
            "confidence": 72.5,
            "probabilities": {"High": 10.0, "Medium": 72.5, "Low": 17.5},
            "model_type": "Random Forest",
            "data_type": "Synthetic training data",
        },
    )

    response = client.get(
        "/environmental-intelligence?city=Nashik&area=College%20Road"
    )
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "College Road — Environmental profile" in html
    assert "31.4°C" in html
    assert "32.54%" in html
    assert "0.238" in html
    assert "61.2%" in html
    assert "34.2°C" in html
    assert "37.8°C" in html
    assert "Sentinel-2 L2A" in html
    assert "ESA WorldCover 2021 v200" in html
    assert "Landsat 8/9 Collection 2 Level-2 ST_B10" in html
    assert "Screen highly built-up blocks for heat mitigation" in html
    assert "synthetic data" in html.lower()
    assert "Load Landsat history" in html
    assert "Source availability" in html
    assert html.count("is-available") == 4
    assert "VEGETATION PROVENANCE" in html
    assert "BUILT-UP PROVENANCE" in html
    assert "LANDSAT PROVENANCE" in html
    assert 'id="languageSelect"' in html
    assert 'id="themeToggle"' in html


def test_environmental_intelligence_loads_historical_lst_comparisons(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_location_weather",
        lambda lat, lon: {
            "temperature": 31.4,
            "humidity": 28,
            "feels_like": 31.0,
            "wind_speed": 4.7,
            "time": "2026-12-10T14:45",
            "source": "Open-Meteo",
            "is_live": True,
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_vegetation",
        lambda **kwargs: {
            "mean_ndvi": 0.3,
            "vegetation_percentage": 30.0,
            "satellite_date": "2026-12-09T05:00:00Z",
            "cloud_cover": 5,
            "source": "Sentinel-2 L2A",
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_built_up_coverage",
        lambda **kwargs: {
            "built_up_percentage": 40.0,
            "dataset_year": 2021,
            "product_version": "v200",
            "spatial_resolution_m": 10,
            "source": "ESA WorldCover 2021 v200",
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_land_surface_temperature",
        lambda **kwargs: {
            "mean_lst_c": 33.0,
            "median_lst_c": 32.7,
            "p90_lst_c": 35.4,
            "valid_pixel_percentage": 60.0,
            "observation_date": "2026-12-08T05:30:00Z",
            "source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
        },
    )
    monkeypatch.setattr(
        routes,
        "predict_heat_risk",
        lambda **kwargs: {
            "risk": "Low",
            "confidence": 90.0,
            "probabilities": {"High": 0.0, "Medium": 10.0, "Low": 90.0},
            "model_type": "Random Forest",
            "data_type": "Synthetic training data",
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_land_surface_temperature_history",
        lambda **kwargs: {
            "period_start": "2025-01-01",
            "period_end": "2026-12-10",
            "months_with_data": 2,
            "months_without_usable_data": [],
            "observations": [
                {
                    "month": "2025-03",
                    "observation_date": "2025-03-12T05:30:00Z",
                    "scene_id": "LC08_TEST_20250312",
                    "mean_lst_c": 35.1,
                    "median_lst_c": 34.8,
                    "p90_lst_c": 38.0,
                    "valid_pixel_percentage": 55.0,
                },
                {
                    "month": "2026-03",
                    "observation_date": "2026-03-10T05:30:00Z",
                    "scene_id": "LC09_TEST_20260310",
                    "mean_lst_c": 36.2,
                    "median_lst_c": 35.9,
                    "p90_lst_c": 39.0,
                    "valid_pixel_percentage": 60.0,
                },
            ],
        },
    )

    response = client.get(
        "/environmental-intelligence?city=Nashik&area=College%20Road"
        "&load_trends=1&years=2"
    )
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Historical surface-temperature trend" in html
    assert "2 monthly observations" in html
    assert "March" in html
    assert "2025–2026" in html
    assert "+1.1°C" in html
    assert "single daytime Landsat overpass" in html


def test_environmental_intelligence_handles_missing_satellite_sources(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_location_weather",
        lambda lat, lon: {
            "temperature": None,
            "humidity": None,
            "feels_like": None,
            "wind_speed": None,
            "time": None,
            "source": "Unavailable",
            "is_live": False,
        },
    )

    def unavailable(**kwargs):
        raise RuntimeError("Satellite source unavailable in test")

    monkeypatch.setattr(routes, "analyze_vegetation", unavailable)
    monkeypatch.setattr(routes, "analyze_built_up_coverage", unavailable)
    monkeypatch.setattr(routes, "analyze_land_surface_temperature", unavailable)

    response = client.get(
        "/environmental-intelligence?city=Nashik&area=College%20Road"
    )
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Vegetation coverage" in html
    assert "Sentinel-2 data unavailable" in html
    assert "WorldCover data unavailable" in html
    assert "Usable Landsat scene unavailable" in html
    assert "Missing sources remain unavailable" in html
    assert html.count("is-unavailable") == 4
    assert "Source availability" in html


def test_city_comparison_page_does_not_fetch_sources_until_run_requested(client, monkeypatch):
    def unexpected_fetch(city):
        raise AssertionError("City comparison sources must wait for explicit Run action")

    monkeypatch.setattr(routes, "get_city_locations_with_weather", unexpected_fetch)

    response = client.get("/city-comparison?city=Nashik")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "City-wide Environmental Comparison" in html
    assert "Ready to compare neighbourhoods" in html
    assert "Run city comparison" in html


def test_build_city_comparison_summary_uses_only_available_measurements():
    locations = [
        {
            "weather": {"is_live": True, "temperature": 30.0},
            "ai_prediction_inputs": {
                "vegetation": 20.0,
                "built_up_density": 60.0,
            },
            "ai_prediction": {
                "risk": "High",
                "probabilities": {"High": 60.0, "Medium": 20.0, "Low": 20.0},
                "confidence": 60.0,
            },
        },
        {
            "weather": {"is_live": True, "temperature": 32.0},
            "ai_prediction_inputs": {
                "vegetation": 40.0,
                "built_up_density": 40.0,
            },
            "ai_prediction": {
                "risk": "Low",
                "probabilities": {"High": 0.0, "Medium": 10.0, "Low": 90.0},
                "confidence": 90.0,
            },
        },
        {
            "weather": {"is_live": False, "temperature": None},
            "ai_prediction_inputs": None,
            "ai_prediction": None,
        },
    ]

    summary = routes.build_city_comparison_summary(locations)

    assert summary == {
        "total_neighbourhoods": 3,
        "weather_count": 2,
        "vegetation_count": 2,
        "built_up_count": 2,
        "complete_environment_count": 2,
        "predicted_count": 2,
        "unavailable_count": 1,
        "high_count": 1,
        "medium_count": 0,
        "low_count": 1,
        "average_temperature": 31.0,
        "average_vegetation": 30.0,
        "average_built_up": 50.0,
        "average_intensity": 37.5,
    }


def test_city_comparison_displays_neighbourhood_metrics_and_profiles(client, monkeypatch):
    def fake_locations(city):
        areas = []
        for index, source in enumerate(routes.CITY_DATA[city]["locations"]):
            area = source.copy()
            area["weather"] = {
                "is_live": True,
                "temperature": 30.0 + index,
                "humidity": 40 + index,
                "feels_like": 31.0 + index,
                "wind_speed": 3.0,
                "time": "2026-12-10T20:00",
                "source": "Test Open-Meteo",
            }
            area["live_temp"] = area["weather"]["temperature"]
            areas.append(area)
        return areas

    def fake_predictions(locations):
        for index, area in enumerate(locations):
            if index < 2:
                area["ai_prediction_inputs"] = {
                    "temperature": area["weather"]["temperature"],
                    "humidity": area["weather"]["humidity"],
                    "vegetation": 20.0 + index * 10,
                    "wind_speed": 3.0,
                    "built_up_density": 60.0 - index * 10,
                }
                area["ai_prediction"] = {
                    "risk": "High" if index == 0 else "Medium",
                    "confidence": 80.0,
                    "probabilities": {
                        "High": 80.0 if index == 0 else 10.0,
                        "Medium": 10.0 if index == 0 else 80.0,
                        "Low": 10.0,
                    },
                    "model_type": "Random Forest",
                    "data_type": "Synthetic training data",
                }
            else:
                area["ai_prediction_inputs"] = None
                area["ai_prediction"] = None
        return 2

    monkeypatch.setattr(routes, "get_city_locations_with_weather", fake_locations)
    monkeypatch.setattr(routes, "add_ai_predictions_to_locations", fake_predictions)

    response = client.get("/city-comparison?city=Nashik&run=1")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Nashik environmental overview" in html
    assert "Average vegetation coverage" in html
    assert "Average built-up coverage" in html
    assert "College Road" in html
    assert "Gangapur Road" in html
    assert "Panchavati" in html
    assert "View profile" in html
    assert "Experimental AI risk distribution" in html
    assert "Synthetic training data" in html or "experimental" in html.lower()


def test_build_city_metric_rankings_are_independent_and_exclude_missing_values():
    locations = [
        {
            "name": "Alpha",
            "weather": {"is_live": True, "temperature": 36.0},
            "ai_prediction_inputs": {"vegetation": 20.0, "built_up_density": 70.0},
            "ai_prediction": {"probabilities": {"High": 60.0, "Medium": 20.0, "Low": 20.0}},
        },
        {
            "name": "Beta",
            "weather": {"is_live": True, "temperature": 34.0},
            "ai_prediction_inputs": {"vegetation": 35.0, "built_up_density": 45.0},
            "ai_prediction": {"probabilities": {"High": 10.0, "Medium": 20.0, "Low": 70.0}},
        },
        {
            "name": "Gamma",
            "weather": {"is_live": False, "temperature": 99.0},
            "ai_prediction_inputs": None,
            "ai_prediction": None,
        },
    ]

    rankings = routes.build_city_metric_rankings(locations)
    by_key = {board["key"]: board for board in rankings}

    assert by_key["temperature"]["items"] == [
        {"name": "Alpha", "value": 36.0, "rank": 1},
        {"name": "Beta", "value": 34.0, "rank": 2},
    ]
    assert by_key["vegetation"]["items"] == [
        {"name": "Alpha", "value": 20.0, "rank": 1},
        {"name": "Beta", "value": 35.0, "rank": 2},
    ]
    assert by_key["built_up"]["items"] == [
        {"name": "Alpha", "value": 70.0, "rank": 1},
        {"name": "Beta", "value": 45.0, "rank": 2},
    ]
    assert by_key["intensity"]["items"] == [
        {"name": "Alpha", "value": 70.0, "rank": 1},
        {"name": "Beta", "value": 20.0, "rank": 2},
    ]
    assert all(board["available_count"] == 2 for board in rankings)
    assert by_key["temperature"]["max_value"] == 36.0
    assert by_key["vegetation"]["max_value"] == 35.0
    assert by_key["built_up"]["max_value"] == 70.0
    assert by_key["intensity"]["max_value"] == 70.0
    assert by_key["vegetation"]["direction"] == "asc"
    assert by_key["temperature"]["direction"] == "desc"


def test_build_city_metric_rankings_preserve_ties_and_no_data():
    locations = [
        {"name": "Alpha", "weather": {"is_live": True, "temperature": 30.0},
         "ai_prediction_inputs": {"vegetation": 25.0, "built_up_density": 50.0},
         "ai_prediction": {"probabilities": {"High": 0.0, "Medium": 20.0, "Low": 80.0}}},
        {"name": "Beta", "weather": {"is_live": True, "temperature": 30.0},
         "ai_prediction_inputs": {"vegetation": 25.0, "built_up_density": 50.0},
         "ai_prediction": {"probabilities": {"High": 0.0, "Medium": 20.0, "Low": 80.0}}},
        {"name": "Gamma", "weather": {"is_live": False, "temperature": None},
         "ai_prediction_inputs": None, "ai_prediction": None},
    ]

    rankings = routes.build_city_metric_rankings(locations)
    by_key = {board["key"]: board for board in rankings}

    assert [item["rank"] for item in by_key["temperature"]["items"]] == [1, 1]
    assert [item["rank"] for item in by_key["vegetation"]["items"]] == [1, 1]
    assert [item["rank"] for item in by_key["built_up"]["items"]] == [1, 1]
    assert [item["rank"] for item in by_key["intensity"]["items"]] == [1, 1]
    assert all(board["available_count"] == 2 for board in rankings)


def test_city_comparison_renders_independent_metric_leaderboards(client, monkeypatch):
    def fake_locations(city):
        areas = []
        for index, source in enumerate(routes.CITY_DATA[city]["locations"]):
            area = source.copy()
            area["weather"] = {
                "is_live": True, "temperature": 30.0 + index,
                "humidity": 40 + index, "feels_like": 31.0 + index,
                "wind_speed": 3.0, "time": "2026-12-10T20:00",
                "source": "Test Open-Meteo",
            }
            area["live_temp"] = area["weather"]["temperature"]
            areas.append(area)
        return areas

    def fake_predictions(locations):
        for index, area in enumerate(locations):
            area["ai_prediction_inputs"] = {
                "temperature": area["weather"]["temperature"],
                "humidity": area["weather"]["humidity"],
                "vegetation": 20.0 + index * 10,
                "wind_speed": 3.0,
                "built_up_density": 60.0 - index * 10,
            }
            area["ai_prediction"] = {
                "risk": ["High", "Medium", "Low", "Low"][index],
                "confidence": 80.0,
                "probabilities": {
                    "High": 80.0 if index == 0 else 10.0,
                    "Medium": 10.0 if index == 0 else 20.0,
                    "Low": 10.0 if index == 0 else 70.0,
                },
                "model_type": "Random Forest",
                "data_type": "Synthetic training data",
            }
        return len(locations)

    monkeypatch.setattr(routes, "get_city_locations_with_weather", fake_locations)
    monkeypatch.setattr(routes, "add_ai_predictions_to_locations", fake_predictions)

    response = client.get("/city-comparison?city=Pune&run=1")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Neighbourhood environmental rankings" in html
    assert "Highest live air temperature" in html
    assert "Lowest vegetation coverage" in html
    assert "Highest built-up coverage" in html
    assert "Highest experimental AI intensity" in html
    assert "NO COMPOSITE SCORE" in html
    assert "Hadapsar" in html
    assert "85.0 / 100" in html
    assert "Lowest vegetation coverage" in html
    assert "Shivajinagar" in html
    assert "Interactive environmental comparison" in html
    assert 'role="tablist" aria-label="Environmental comparison metrics"' in html
    assert 'data-metric-chart-tab="temperature"' in html
    assert 'data-metric-chart-tab="vegetation"' in html
    assert 'data-metric-chart-tab="built_up"' in html
    assert 'data-metric-chart-tab="intensity"' in html
    assert 'data-metric-chart-panel="temperature"' in html
    assert 'data-metric-chart-panel="vegetation"' in html
    assert 'data-metric-chart-panel="built_up"' in html
    assert 'data-metric-chart-panel="intensity"' in html
    assert "ArrowRight" in html
    assert "Missing readings are excluded" in html


def test_area_analysis_selected_neighbourhood_renders_detail_page(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "analyze_vegetation",
        lambda **kwargs: {
            "mean_ndvi": 0.42,
            "vegetation_percentage": 32.5,
            "satellite_date": "2026-12-08T05:00:00Z",
            "cloud_cover": 4.1,
            "image": "images/ndvi_college_road.png",
            "source": "Test Sentinel-2",
        },
    )

    response = client.get(
        "/area-analysis?city=Nashik&area=College%20Road"
    )

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "College Road — Area Details" in html
    assert "34.2°C" in html  # live temperature from the shared test fixture
    assert "39°C" in html  # sample reference temperature from CITY_DATA
    assert "Demonstration classification" in html
    assert "Mean NDVI" in html
    assert "0.42" in html
    assert "32.5%" in html
    assert "Test Sentinel-2" in html
    assert "2026-12-08" in html
    assert "images/ndvi_college_road.png" in html
    assert "Neighbourhood Location" in html
    assert "Cooling Recommendations" in html
    assert 'width:100%;height:100%;' in html
    assert 'height:100%;padding-bottom:0;' in html
    assert 'padding-bottom:60%;' not in html
    metrics_start = html.index("<!-- AREA STATISTICS -->")
    metrics_end = html.index("<!-- WEATHER SOURCE INFORMATION -->", metrics_start)
    detail_metrics = html[metrics_start:metrics_end]
    assert "<td>" not in detail_metrics
    assert "Live Temperature" in detail_metrics
    assert "Sample Reference Temperature" in detail_metrics
    assert "0.238" not in html
    assert "college_road_ndvi.png" not in html


def test_area_analysis_shows_unavailable_state_when_satellite_fails(client, monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError("No usable Sentinel-2 scene found")

    monkeypatch.setattr(routes, "analyze_vegetation", unavailable)

    response = client.get(
        "/area-analysis?city=Nashik&area=College%20Road"
    )

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Satellite analysis is currently unavailable." in html
    assert "Missing satellite measurements are not replaced with sample values." in html
    assert "0.238" not in html
    assert "college_road_ndvi.png" not in html


def test_area_analysis_exposes_shared_language_and_theme_controls(client):
    response = client.get("/area-analysis?city=Nashik")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'id="languageSelect"' in html
    assert 'id="themeToggle"' in html
    assert 'data-i18n-aria="selectLanguage"' in html
    assert 'data-i18n-aria="toggleTheme"' in html


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/heat-map",
        "/area-analysis",
        "/predictions",
        "/recommendations",
        "/reports",
        "/environmental-intelligence?city=Nashik",
        "/city-comparison?city=Nashik",
    ],
)
def test_workspace_navigation_includes_environmental_pages(client, path):
    response = client.get(path)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Environmental Profiles" in html
    assert "City Comparison" in html
    assert "/environmental-intelligence" in html
    assert "/city-comparison" in html
