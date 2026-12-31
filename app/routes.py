
from flask import Blueprint, render_template, request, send_file, current_app, has_app_context
from datetime import datetime
from io import BytesIO
from math import ceil, floor, isfinite
from html import escape as html_escape

import folium
from folium.plugins import Fullscreen, HeatMap, MarkerCluster
import requests

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from .services.prediction_service import predict_heat_risk
from .services.weather_service import get_location_weather
from .services.satellite_service import (
    analyze_vegetation,
    analyze_built_up_coverage,
    analyze_land_surface_temperature,
    analyze_land_surface_temperature_history,
)

main = Blueprint("main", __name__)


@main.get("/health")
def health_check():
    """Return process health without calling external data services."""
    return {"status": "ok", "service": "urban-heat-ai"}, 200


# --------------------------------------------------
# CITY DATA
# --------------------------------------------------

CITY_DATA = {
    "Nashik": {
        "center": [19.9975, 73.7898],
        "vegetation": 24,
        "locations": [
            {"name": "College Road", "lat": 20.0059, "lon": 73.7621, "temp": 39, "risk": "High"},
            {"name": "Gangapur Road", "lat": 20.0067, "lon": 73.7498, "temp": 35, "risk": "Medium"},
            {"name": "Panchavati", "lat": 20.0110, "lon": 73.7900, "temp": 32, "risk": "Low"},
            {"name": "Nashik Road", "lat": 19.9700, "lon": 73.8200, "temp": 40, "risk": "High"},
        ],
    },

    "Pune": {
        "center": [18.5204, 73.8567],
        "vegetation": 28,
        "locations": [
            {"name": "Shivajinagar", "lat": 18.5308, "lon": 73.8475, "temp": 38, "risk": "High"},
            {"name": "Kothrud", "lat": 18.5074, "lon": 73.8077, "temp": 34, "risk": "Medium"},
            {"name": "Aundh", "lat": 18.5590, "lon": 73.8070, "temp": 32, "risk": "Low"},
            {"name": "Hadapsar", "lat": 18.5089, "lon": 73.9260, "temp": 40, "risk": "High"},
        ],
    },

    "Mumbai": {
        "center": [19.0760, 72.8777],
        "vegetation": 20,
        "locations": [
            {"name": "Dadar", "lat": 19.0178, "lon": 72.8478, "temp": 37, "risk": "High"},
            {"name": "Andheri", "lat": 19.1136, "lon": 72.8697, "temp": 35, "risk": "Medium"},
            {"name": "Borivali", "lat": 19.2307, "lon": 72.8567, "temp": 32, "risk": "Low"},
            {"name": "Kurla", "lat": 19.0726, "lon": 72.8845, "temp": 39, "risk": "High"},
        ],
    },

    "Nagpur": {
        "center": [21.1458, 79.0882],
        "vegetation": 22,
        "locations": [
            {"name": "Sitabuldi", "lat": 21.1458, "lon": 79.0882, "temp": 42, "risk": "High"},
            {"name": "Dharampeth", "lat": 21.1390, "lon": 79.0640, "temp": 37, "risk": "Medium"},
            {"name": "Civil Lines", "lat": 21.1538, "lon": 79.0800, "temp": 34, "risk": "Low"},
            {"name": "Manish Nagar", "lat": 21.0920, "lon": 79.0610, "temp": 41, "risk": "High"},
        ],
    },
}


# --------------------------------------------------
# LIVE WEATHER API
# --------------------------------------------------

def get_live_weather(city):

    coordinates = CITY_DATA[city]["center"]

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": coordinates[0],
        "longitude": coordinates[1],
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "wind_speed_10m,"
            "weather_code"
        ),
        "timezone": "Asia/Kolkata",
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        current = response.json()["current"]

        return {
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "feels_like": current["apparent_temperature"],
            "wind_speed": current["wind_speed_10m"],
            "weather_code": current["weather_code"],
            "time": current["time"],
            "source": "Open-Meteo",
            "is_live": True,
        }

    except (requests.RequestException, KeyError, TypeError, ValueError):
        return {
            "temperature": 35,
            "humidity": 55,
            "feels_like": 37,
            "wind_speed": 5,
            "weather_code": None,
            "time": "Sample data",
            "source": "Demo data",
            "is_live": False,
        }

# --------------------------------------------------
# GET LIVE WEATHER FOR ALL NEIGHBOURHOODS
# --------------------------------------------------

def get_city_locations_with_weather(city):

    locations = []

    for area in CITY_DATA[city]["locations"]:

        location = area.copy()

        weather = get_location_weather(
            location["lat"],
            location["lon"]
        )

        current_app.logger.debug("WEATHER DEBUG: %s %s", location["name"], weather)

        location["weather"] = weather

        if weather["is_live"]:
            location["live_temp"] = weather["temperature"]
        else:
            location["live_temp"] = None

        locations.append(location)

    return locations


def add_ai_predictions_to_locations(locations):
    """Attach experimental model predictions to locations with complete inputs.

    Predictions require live weather, Sentinel-2 vegetation coverage and
    ESA WorldCover built-up coverage. Missing inputs never receive demo
    values or an inferred risk label.
    """
    successful_predictions = 0
    generated_at = datetime.now().astimezone().strftime(
        "%d %b %Y, %I:%M:%S %p %z"
    )

    for area in locations:
        area["ai_prediction"] = None
        area["ai_prediction_inputs"] = None
        area["ai_prediction_sources"] = None
        area["ai_prediction_generated_at"] = None
        area["ai_prediction_error"] = None

        weather = area.get("weather") or {}
        required_weather = ("temperature", "humidity", "wind_speed")

        if (
            not weather.get("is_live")
            or any(weather.get(key) is None for key in required_weather)
        ):
            area["ai_prediction_error"] = "Live weather unavailable"
            continue

        try:
            latitude = area["lat"]
            longitude = area["lon"]

            vegetation_data = analyze_vegetation(
                area_name=area["name"],
                latitude=latitude,
                longitude=longitude
            )

            built_up_data = analyze_built_up_coverage(
                area_name=area["name"],
                latitude=latitude,
                longitude=longitude
            )

            if (
                not vegetation_data
                or vegetation_data.get("vegetation_percentage") is None
                or not built_up_data
                or built_up_data.get("built_up_percentage") is None
            ):
                area["ai_prediction_error"] = (
                    "Satellite measurements unavailable"
                )
                continue

            prediction_inputs = {
                "temperature": weather["temperature"],
                "humidity": weather["humidity"],
                "vegetation": vegetation_data["vegetation_percentage"],
                "wind_speed": weather["wind_speed"],
                "built_up_density": built_up_data["built_up_percentage"]
            }

            prediction = predict_heat_risk(**prediction_inputs)
            if prediction.get("risk") not in ("High", "Medium", "Low"):
                raise ValueError("The model returned an unknown risk class.")

            area["ai_prediction"] = prediction
            area["ai_prediction_inputs"] = prediction_inputs
            area["ai_prediction_sources"] = {
                "weather": weather.get("source"),
                "weather_time": weather.get("time"),
                "vegetation": vegetation_data.get("source"),
                "vegetation_date": vegetation_data.get("satellite_date"),
                "built_up": built_up_data.get("source"),
                "built_up_reference_year": built_up_data.get("dataset_year")
            }
            area["ai_prediction_generated_at"] = generated_at
            successful_predictions += 1

            if has_app_context():
                    current_app.logger.debug(
                    "AI MAP PREDICTION: %s -> %s",
                    area["name"],
                    area["ai_risk_prediction"],
                )

        except Exception as exc:
            # Keep the map usable if one neighbourhood's data source fails.
            if has_app_context():
                    current_app.logger.warning(
                    "AI MAP PREDICTION FAILED: %s: %s",
                    area["name"],
                    exc,
                )
            area["ai_prediction_error"] = (
                "Satellite data or prediction model unavailable"
            )

    return successful_predictions


def build_ai_risk_intensity_points(locations):
    """Build heat points from expected model risk severity.

    Medium class probability contributes 0.5 and High contributes 1.0;
    Low contributes 0.0. The resulting score is normalized to 0-1.
    This keeps shading visible for medium-risk probabilities even when
    the model assigns zero probability to the High class.
    """
    points = []

    for area in locations:
        prediction = area.get("ai_prediction")
        if not prediction:
            continue

        probabilities = prediction.get("probabilities") or {}

        try:
            high_probability = float(probabilities.get("High", 0))
            medium_probability = float(probabilities.get("Medium", 0))
            latitude = float(area["lat"])
            longitude = float(area["lon"])
        except (TypeError, ValueError, KeyError):
            continue

        class_values = (high_probability, medium_probability)
        if (
            any(not isfinite(value) or value < 0 or value > 100
                for value in class_values)
            or not isfinite(latitude)
            or not isfinite(longitude)
        ):
            continue

        severity_weight = (
            high_probability + 0.5 * medium_probability
        ) / 100.0

        if severity_weight <= 0:
            continue

        points.append([
            latitude,
            longitude,
            min(severity_weight, 1.0)
        ])

    return points



def build_ai_prediction_summary(locations):
    """Summarize successful model outputs without using demo risk labels."""
    counts = {"High": 0, "Medium": 0, "Low": 0}
    unavailable_count = 0
    intensity_scores = []

    for area in locations:
        prediction = area.get("ai_prediction")
        if not prediction:
            unavailable_count += 1
            continue

        risk = prediction.get("risk")
        if risk in counts:
            counts[risk] += 1

        probabilities = prediction.get("probabilities") or {}
        try:
            high_probability = float(probabilities.get("High", 0))
            medium_probability = float(probabilities.get("Medium", 0))
        except (TypeError, ValueError):
            continue

        if (
            isfinite(high_probability)
            and isfinite(medium_probability)
            and 0 <= high_probability <= 100
            and 0 <= medium_probability <= 100
        ):
            intensity_scores.append(
                high_probability + 0.5 * medium_probability
            )

    average_intensity = (
        round(sum(intensity_scores) / len(intensity_scores), 1)
        if intensity_scores else None
    )

    return {
        "high_count": counts["High"],
        "medium_count": counts["Medium"],
        "low_count": counts["Low"],
        "unavailable_count": unavailable_count,
        "predicted_count": sum(counts.values()),
        "average_intensity": average_intensity
    }




def build_city_comparison_summary(locations):
    """Aggregate only available weather, satellite and experimental model data."""
    risk_counts = {"High": 0, "Medium": 0, "Low": 0}
    live_temperatures = []
    vegetation_values = []
    built_up_values = []
    intensity_values = []
    weather_count = 0
    vegetation_count = 0
    built_up_count = 0
    complete_environment_count = 0

    for area in locations:
        weather = area.get("weather") or {}
        inputs = area.get("ai_prediction_inputs") or {}
        prediction = area.get("ai_prediction") or {}

        temperature = weather.get("temperature")
        if weather.get("is_live") and temperature is not None:
            try:
                temperature = float(temperature)
                if isfinite(temperature):
                    live_temperatures.append(temperature)
                    weather_count += 1
            except (TypeError, ValueError):
                pass

        vegetation_valid = False
        vegetation = inputs.get("vegetation")
        if vegetation is not None:
            try:
                vegetation = float(vegetation)
                if isfinite(vegetation) and 0 <= vegetation <= 100:
                    vegetation_values.append(vegetation)
                    vegetation_count += 1
                    vegetation_valid = True
            except (TypeError, ValueError):
                pass

        built_up_valid = False
        built_up = inputs.get("built_up_density")
        if built_up is not None:
            try:
                built_up = float(built_up)
                if isfinite(built_up) and 0 <= built_up <= 100:
                    built_up_values.append(built_up)
                    built_up_count += 1
                    built_up_valid = True
            except (TypeError, ValueError):
                pass

        if vegetation_valid and built_up_valid:
            complete_environment_count += 1

        if prediction:
            risk = prediction.get("risk")
            if risk in risk_counts:
                risk_counts[risk] += 1

            probabilities = prediction.get("probabilities") or {}
            try:
                high_probability = float(probabilities.get("High", 0))
                medium_probability = float(probabilities.get("Medium", 0))
            except (TypeError, ValueError):
                continue

            if (
                isfinite(high_probability)
                and isfinite(medium_probability)
                and 0 <= high_probability <= 100
                and 0 <= medium_probability <= 100
            ):
                intensity_values.append(
                    high_probability + 0.5 * medium_probability
                )

    def average(values):
        return round(sum(values) / len(values), 2) if values else None

    return {
        "total_neighbourhoods": len(locations),
        "weather_count": weather_count,
        "vegetation_count": vegetation_count,
        "built_up_count": built_up_count,
        "complete_environment_count": complete_environment_count,
        "predicted_count": sum(risk_counts.values()),
        "unavailable_count": len(locations) - sum(risk_counts.values()),
        "high_count": risk_counts["High"],
        "medium_count": risk_counts["Medium"],
        "low_count": risk_counts["Low"],
        "average_temperature": average(live_temperatures),
        "average_vegetation": average(vegetation_values),
        "average_built_up": average(built_up_values),
        "average_intensity": average(intensity_values),
    }


def build_ai_prediction_popup_html(area):
    """Create an escaped, detailed popup for one successful AI prediction."""
    prediction = area.get("ai_prediction") or {}
    probabilities = prediction.get("probabilities") or {}
    sources = area.get("ai_prediction_sources") or {}
    weather = area.get("weather") or {}

    risk = prediction.get("risk", "Unavailable")
    risk_colors = {
        "High": "#dc3545",
        "Medium": "#f59e0b",
        "Low": "#198754",
    }
    risk_color = risk_colors.get(risk, "#64748b")

    def probability_value(class_name):
        try:
            value = float(probabilities.get(class_name))
        except (TypeError, ValueError):
            return None
        if not isfinite(value) or not 0 <= value <= 100:
            return None
        return value

    high_probability = probability_value("High")
    medium_probability = probability_value("Medium")
    low_probability = probability_value("Low")

    if high_probability is not None and medium_probability is not None:
        expected_severity = min(
            100.0,
            high_probability + 0.5 * medium_probability
        )
        severity_text = f"{expected_severity:.1f} / 100"
    else:
        severity_text = "Unavailable"

    def probability_row(label, value, color):
        if value is None:
            value_text = "—"
            width = 0
        else:
            value_text = f"{value:.2f}%"
            width = value
        return (
            '<div style="display:grid;grid-template-columns:54px 1fr 52px;'
            'align-items:center;gap:8px;margin:5px 0;font-size:12px;">'
            f'<span>{label}</span>'
            '<div style="height:7px;border-radius:99px;'
            'background:#e2e8f0;overflow:hidden;">'
            f'<div style="height:7px;width:{width:.2f}%;'
            f'background:{color};border-radius:99px;"></div></div>'
            f'<strong style="text-align:right;">{value_text}</strong>'
            '</div>'
        )

    def source_line(label, source, detail=None):
        if not source:
            source_text = "Unavailable"
        else:
            source_text = html_escape(str(source))
        detail_text = (
            f' <span style="color:#64748b;">· {html_escape(str(detail))}</span>'
            if detail else ""
        )
        return (
            '<div style="font-size:11px;line-height:1.5;color:#475569;">'
            f'<strong>{label}:</strong> {source_text}{detail_text}</div>'
        )

    area_name = html_escape(str(area.get("name", "Neighbourhood")))
    temperature = weather.get("temperature")
    if weather.get("is_live") and temperature is not None:
        temperature_text = f"{html_escape(str(temperature))}°C · Live"
    else:
        temperature_text = "Unavailable"

    confidence = prediction.get("confidence")
    try:
        confidence_text = f"{float(confidence):.2f}%"
    except (TypeError, ValueError):
        confidence_text = "Unavailable"

    weather_detail = sources.get("weather_time") or weather.get("time")
    vegetation_detail = sources.get("vegetation_date")
    built_up_detail = sources.get("built_up_reference_year")

    return f"""
    <div style="min-width:245px;max-width:290px;font-family:Arial,sans-serif;
                color:#0f172a;padding:2px 1px;">
      <div style="display:flex;justify-content:space-between;align-items:center;
                  gap:10px;margin-bottom:8px;">
        <strong style="font-size:14px;">{area_name}</strong>
        <span style="background:{risk_color};color:#ffffff;padding:3px 8px;
                     border-radius:99px;font-size:10px;font-weight:700;">
          {html_escape(str(risk)).upper()}
        </span>
      </div>
      <div style="font-size:12px;color:#475569;margin-bottom:9px;">
        Air temperature: <strong>{temperature_text}</strong>
      </div>
      <div style="padding:8px 9px;background:#f8fafc;border:1px solid #e2e8f0;
                  border-radius:9px;margin-bottom:9px;">
        <div style="font-size:11px;font-weight:700;margin-bottom:5px;">
          Model class probabilities
        </div>
        {probability_row("High", high_probability, "#dc3545")}
        {probability_row("Medium", medium_probability, "#f59e0b")}
        {probability_row("Low", low_probability, "#198754")}
      </div>
      <div style="display:flex;justify-content:space-between;gap:8px;
                  font-size:11px;margin-bottom:8px;">
        <span>Top-class probability</span><strong>{confidence_text}</strong>
      </div>
      <div style="display:flex;justify-content:space-between;gap:8px;
                  font-size:11px;margin-bottom:10px;">
        <span>Expected risk intensity</span><strong>{severity_text}</strong>
      </div>
      <div style="border-top:1px solid #e2e8f0;padding-top:7px;">
        <div style="font-size:11px;font-weight:700;margin-bottom:3px;">
          Input data provenance
        </div>
        {source_line("Weather", sources.get("weather"), weather_detail)}
        {source_line("Vegetation", sources.get("vegetation"), vegetation_detail)}
        {source_line("Built-up", sources.get("built_up"), built_up_detail)}
      </div>
      <div style="margin-top:8px;padding-top:7px;border-top:1px solid #e2e8f0;
                  font-size:10px;color:#64748b;">
        Random Forest · Synthetic training data · Experimental output
      </div>
    </div>
    """


# --------------------------------------------------
# HEAT MAP CREATION
# --------------------------------------------------

def create_heat_map(city, locations=None, use_ai_predictions=False):
    """Build an interactive map with either demo or AI-predicted markers.

    AI markers are rendered only for neighbourhoods with complete inputs
    and a successful Random Forest prediction.
    """

    city_info = CITY_DATA[city]

    # Reuse existing weather data when available
    if locations is None:
        locations = get_city_locations_with_weather(city)

    heat_map = folium.Map(
        location=city_info["center"],
        zoom_start=12,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )

    # Base layers. Each provider's attribution is shown by Leaflet/Folium.
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Street map",
        overlay=False,
        control=True,
        show=True,
    ).add_to(heat_map)

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        attr=(
            "Tiles © Esri — Source: Esri, Maxar, Earthstar Geographics, "
            "and the GIS User Community"
        ),
        name="Satellite imagery",
        overlay=False,
        control=True,
        show=False,
    ).add_to(heat_map)

    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr=(
            "Map data: © OpenStreetMap contributors, SRTM | "
            "Map style: © OpenTopoMap (CC-BY-SA)"
        ),
        name="Terrain",
        overlay=False,
        control=True,
        show=False,
    ).add_to(heat_map)

    colors = {
        "High": "red",
        "Medium": "orange",
        "Low": "green",
    }

    marker_layer_name = (
        "AI-predicted risk markers"
        if use_ai_predictions
        else "Demonstration risk markers"
    )

    risk_markers = folium.FeatureGroup(
        name=marker_layer_name,
        overlay=True,
        control=True,
        show=True,
    )

    # Cluster nearby neighbourhood pins at city scale. Clicking a cluster
    # zooms to its bounds; if pins still overlap at maximum zoom, Leaflet
    # MarkerCluster spiderfies them into individually clickable markers.
    marker_cluster = MarkerCluster(
        name="Neighbourhood marker clusters",
        spiderfyOnMaxZoom=True,
        spiderfyDistanceMultiplier=1.6,
        showCoverageOnHover=False,
        zoomToBoundsOnClick=True,
        maxClusterRadius=48,
        animate=True,
        icon_create_function="""
        function (cluster) {
            var count = cluster.getChildCount();
            return new L.DivIcon({
                html:
                    '<div style="width:42px;height:42px;border-radius:50%;' +
                    'display:flex;align-items:center;justify-content:center;' +
                    'background:#0f766e;color:#ffffff;border:3px solid #ffffff;' +
                    'box-shadow:0 2px 8px rgba(15,23,42,0.30);' +
                    'font:700 13px Arial,sans-serif;">' + count + '</div>',
                className: "risk-marker-cluster",
                iconSize: new L.Point(42, 42)
            });
        }
        """,
    ).add_to(risk_markers)

    marker_coordinates = []

    for area in locations:
        if use_ai_predictions:
            prediction = area.get("ai_prediction")
            if not prediction:
                # Do not create a marker from demonstration data when
                # the requested AI prediction could not be generated.
                continue

            risk = prediction.get("risk")
            if risk not in colors:
                continue

            weather = area.get("weather") or {}
            temperature_text = (
                f"{weather['temperature']}°C (Live)"
                if weather.get("is_live")
                and weather.get("temperature") is not None
                else "Unavailable"
            )
            popup_html = build_ai_prediction_popup_html(area)
            tooltip_text = f"{area['name']} · {risk} AI risk"

        else:
            risk = area["risk"]
            live_temp = area.get("live_temp")

            if live_temp is not None:
                temperature_text = f"{live_temp}°C (Live)"
            else:
                temperature_text = f"{area['temp']}°C (Sample)"

            popup_html = (
                f"<b>{area['name']}</b><br>"
                f"Temperature: {temperature_text}<br>"
                f"Demonstration risk: {risk}"
            )
            tooltip_text = area["name"]

        marker_coordinates.append([area["lat"], area["lon"]])

        marker_colors = {
            "High": "#dc3545",
            "Medium": "#f59e0b",
            "Low": "#198754",
        }
        marker_letters = {
            "High": "H",
            "Medium": "M",
            "Low": "L",
        }

        # Lightweight SVG teardrop pin: clean white keyline, subtle shadow,
        # and a category initial. This is clearer than oversized solid dots.
        marker_svg = f"""
        <svg width="36" height="44" viewBox="0 0 36 44"
             xmlns="http://www.w3.org/2000/svg"
             role="img" aria-label="{risk} risk">
            <path
                d="M18 2.5
                   C9.4 2.5 2.5 9.4 2.5 18
                   C2.5 29 18 41.5 18 41.5
                   C18 41.5 33.5 29 33.5 18
                   C33.5 9.4 26.6 2.5 18 2.5 Z"
                fill="{marker_colors[risk]}"
                stroke="#ffffff"
                stroke-width="2.5"
                stroke-linejoin="round"
                style="filter: drop-shadow(0 2px 3px rgba(15, 23, 42, 0.35));"
            />
            <circle cx="18" cy="18" r="8.2"
                    fill="#ffffff" fill-opacity="0.96"/>
            <text x="18" y="21.3"
                  text-anchor="middle"
                  font-family="Arial, sans-serif"
                  font-size="9.5"
                  font-weight="800"
                  fill="{marker_colors[risk]}">{marker_letters[risk]}</text>
        </svg>
        """

        folium.Marker(
            location=[area["lat"], area["lon"]],
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=tooltip_text,
            icon=folium.DivIcon(
                html=marker_svg,
                icon_size=(36, 44),
                icon_anchor=(18, 42),
                popup_anchor=(0, -40),
                class_name="risk-pin-marker",
            ),
            z_index_offset=1000,
        ).add_to(marker_cluster)

    # Frame the initial view around markers that are actually visible.
    # In AI mode, unavailable predictions are excluded from these bounds.
    if len(marker_coordinates) > 1:
        heat_map.fit_bounds(
            [
                [
                    min(point[0] for point in marker_coordinates),
                    min(point[1] for point in marker_coordinates),
                ],
                [
                    max(point[0] for point in marker_coordinates),
                    max(point[1] for point in marker_coordinates),
                ],
            ],
            padding=(28, 28),
            max_zoom=13,
        )
    elif marker_coordinates:
        heat_map.location = marker_coordinates[0]
        heat_map.zoom_start = 13

    # The heat layer uses the expected model severity score:
    # High probability + half of Medium probability. It is a smoothed
    # visualization of neighbourhood predictions, not a measured surface
    # temperature or ground-truth heat-risk field.
    if use_ai_predictions:
        heat_points = build_ai_risk_intensity_points(locations)
        if heat_points:
            HeatMap(
                heat_points,
                name="AI risk intensity",
                radius=38,
                blur=30,
                min_opacity=0.30,
                max_zoom=15,
                gradient={
                    0.15: "#198754",
                    0.50: "#fd9d24",
                    1.00: "#dc3545",
                },
                overlay=True,
                control=True,
                show=True,
            ).add_to(heat_map)

    # Keep the marker cluster contained inside the independently toggleable
    # marker FeatureGroup. The heat-intensity layer remains fully independent.
    risk_markers.add_to(heat_map)

    folium.LayerControl(
        position="topright",
        collapsed=False,
    ).add_to(heat_map)

    Fullscreen(
        position="topleft",
        title="Expand map",
        title_cancel="Exit full screen",
        force_separate_button=True,
    ).add_to(heat_map)

    # Folium's notebook iframe wrapper defaults to a 60% aspect-ratio
    # container. Our responsive page already defines the map frame height,
    # so let the iframe fill that frame instead of leaving blank space below.
    map_html = heat_map._repr_html_()
    folium_outer_wrapper = '<div style="width:100%;">'
    full_height_outer_wrapper = '<div style="width:100%;height:100%;">'
    folium_wrapper = (
        '<div style="position:relative;width:100%;height:0;padding-bottom:60%;">'
    )
    full_height_wrapper = (
        '<div style="position:relative;width:100%;height:100%;padding-bottom:0;">'
    )
    if folium_outer_wrapper not in map_html or folium_wrapper not in map_html:
        raise RuntimeError("Unexpected Folium iframe wrapper; map sizing was not adjusted.")

    # Both wrapper ancestors need explicit heights. Setting only the inner
    # wrapper to height:100% leaves it resolving against an auto-height parent,
    # which collapses the iframe to a thin strip on responsive browsers.
    map_html = map_html.replace(folium_outer_wrapper, full_height_outer_wrapper, 1)
    map_html = map_html.replace(folium_wrapper, full_height_wrapper, 1)
    return map_html


# --------------------------------------------------
# HEAT MAP PAGE ROUTE
# --------------------------------------------------

def build_heat_map_data_coverage(locations, ai_mode=False):
    """Summarize map input coverage without inferring values for missing data."""
    total_count = len(locations)
    live_weather_count = 0
    complete_input_count = 0
    prediction_count = 0

    for area in locations:
        weather = area.get("weather") or {}
        if (
            weather.get("is_live") is True
            and weather.get("temperature") is not None
        ):
            try:
                temperature = float(weather["temperature"])
                if isfinite(temperature):
                    live_weather_count += 1
            except (TypeError, ValueError):
                pass

        sources = area.get("ai_prediction_sources") or {}
        if (
            weather.get("is_live") is True
            and sources.get("vegetation")
            and sources.get("built_up")
        ):
            complete_input_count += 1

        if (
            area.get("ai_prediction")
            and weather.get("is_live") is True
            and sources.get("vegetation")
            and sources.get("built_up")
        ):
            prediction_count += 1

    return {
        "total_count": total_count,
        "live_weather_count": live_weather_count,
        "complete_input_count": complete_input_count if ai_mode else None,
        "prediction_count": prediction_count if ai_mode else None,
        "ai_mode": bool(ai_mode),
    }


@main.route("/heat-map")
def heat_map():

    selected_city = request.args.get("city", "Nashik")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = get_city_locations_with_weather(selected_city)

    # AI mode is deliberately on-demand because satellite lookups are
    # network-backed and more expensive than rendering the demo map.
    ai_mode = request.args.get("mode") == "ai"
    predicted_count = 0
    ai_summary = None
    prediction_generated_at = None

    if ai_mode:
        predicted_count = add_ai_predictions_to_locations(locations)
        ai_summary = build_ai_prediction_summary(locations)
        prediction_generated_at = next(
            (
                area.get("ai_prediction_generated_at")
                for area in locations
                if area.get("ai_prediction_generated_at")
            ),
            None
        )

    map_data_coverage = build_heat_map_data_coverage(
        locations,
        ai_mode=ai_mode
    )

    map_html = create_heat_map(
        selected_city,
        locations,
        use_ai_predictions=ai_mode
    )

    return render_template(
        "heat_map.html",
        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),
        locations=locations,
        map_html=map_html,
        ai_mode=ai_mode,
        predicted_count=predicted_count,
        ai_summary=ai_summary,
        prediction_generated_at=prediction_generated_at,
        map_data_coverage=map_data_coverage
    )



# --------------------------------------------------
# CITY-WIDE ENVIRONMENTAL COMPARISON
# --------------------------------------------------


def build_city_metric_rankings(locations):
    """Build independent metric leaderboards; never blend indicators into one score."""
    metric_specs = (
        {"key": "temperature", "title": "Highest live air temperature", "unit": "°C", "direction": "desc"},
        {"key": "vegetation", "title": "Lowest vegetation coverage", "unit": "%", "direction": "asc"},
        {"key": "built_up", "title": "Highest built-up coverage", "unit": "%", "direction": "desc"},
        {"key": "intensity", "title": "Highest experimental AI intensity", "unit": "/ 100", "direction": "desc"},
    )
    raw_values = {spec["key"]: [] for spec in metric_specs}

    for area in locations:
        name = str(area.get("name", "Neighbourhood"))
        weather = area.get("weather") or {}
        inputs = area.get("ai_prediction_inputs") or {}
        prediction = area.get("ai_prediction") or {}
        probabilities = prediction.get("probabilities") or {}

        candidates = {
            "temperature": weather.get("temperature") if weather.get("is_live") else None,
            "vegetation": inputs.get("vegetation"),
            "built_up": inputs.get("built_up_density"),
            "intensity": None,
        }

        if prediction:
            try:
                high_probability = float(probabilities.get("High", 0))
                medium_probability = float(probabilities.get("Medium", 0))
                if (
                    isfinite(high_probability)
                    and isfinite(medium_probability)
                    and 0 <= high_probability <= 100
                    and 0 <= medium_probability <= 100
                ):
                    candidates["intensity"] = high_probability + 0.5 * medium_probability
            except (TypeError, ValueError):
                pass

        for key, raw_value in candidates.items():
            if raw_value is None:
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not isfinite(value) or (key != "temperature" and not 0 <= value <= 100):
                continue
            raw_values[key].append({"name": name, "value": round(value, 2)})

    rankings = []
    for spec in metric_specs:
        entries = raw_values[spec["key"]]
        reverse = spec["direction"] == "desc"
        entries.sort(
            key=lambda item: (-item["value"] if reverse else item["value"], item["name"].casefold())
        )
        previous_value = None
        previous_rank = 0
        for index, item in enumerate(entries, start=1):
            if previous_value is None or item["value"] != previous_value:
                previous_rank = index
                previous_value = item["value"]
            item["rank"] = previous_rank

        rankings.append({
            "key": spec["key"],
            "title": spec["title"],
            "unit": spec["unit"],
            "direction": spec["direction"],
            "available_count": len(entries),
            "max_value": max((item["value"] for item in entries), default=0),
            "items": entries,
        })
    return rankings



@main.route("/city-comparison")
def city_comparison():
    selected_city = request.args.get("city", "Nashik")
    run_requested = request.args.get("run") == "1"

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = []
    summary = None
    rankings = []
    map_html = None
    comparison_generated_at = None
    error = None

    if run_requested:
        try:
            # Satellite lookups are intentionally behind the explicit Run action.
            locations = get_city_locations_with_weather(selected_city)
            add_ai_predictions_to_locations(locations)
            summary = build_city_comparison_summary(locations)
            rankings = build_city_metric_rankings(locations)
            comparison_generated_at = datetime.now().astimezone().strftime(
                "%d %b %Y, %I:%M:%S %p %z"
            )
            map_html = create_heat_map(
                selected_city,
                locations,
                use_ai_predictions=True
            )
        except Exception as exc:
            current_app.logger.exception(
                "City comparison failed for %s",
                selected_city,
            )
            error = (
                "The city comparison could not be completed. "
                "Please retry; unavailable measurements are not replaced "
                "with demonstration values."
            )

    return render_template(
        "city_comparison.html",
        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),
        run_requested=run_requested,
        locations=locations,
        summary=summary,
        rankings=rankings,
        map_html=map_html,
        comparison_generated_at=comparison_generated_at,
        error=error
    )



# --------------------------------------------------
# NEIGHBOURHOOD ENVIRONMENTAL INTELLIGENCE
# --------------------------------------------------

def build_environmental_recommendations(
    vegetation_data=None,
    built_up_data=None,
    lst_data=None,
    same_month_comparisons=None
):
    """Create transparent, measurement-led actions using project heuristics.

    The 25% vegetation and 50% built-up thresholds are internal project
    screening triggers, not official planning, health or engineering standards.
    """
    recommendations = []

    if vegetation_data:
        vegetation_share = float(vegetation_data["vegetation_percentage"])
        if vegetation_share < 25:
            recommendations.append({
                "title": "Review neighbourhood tree-canopy gaps",
                "priority": "Review",
                "basis": (
                    f"Sentinel-2 measured {vegetation_share:.2f}% vegetation "
                    "cover, below the project's 25% screening trigger."
                ),
                "action": (
                    "Map exposed streets and public spaces, then assess "
                    "native shade-tree planting and connected green corridors."
                )
            })
        else:
            recommendations.append({
                "title": "Protect and connect existing vegetation",
                "priority": "Maintain",
                "basis": (
                    f"Sentinel-2 measured {vegetation_share:.2f}% vegetation "
                    "cover, at or above the project's 25% screening trigger."
                ),
                "action": (
                    "Protect existing canopy, maintain tree health and connect "
                    "parks or roadside green spaces where feasible."
                )
            })

    if built_up_data:
        built_share = float(built_up_data["built_up_percentage"])
        if built_share >= 50:
            recommendations.append({
                "title": "Screen highly built-up blocks for heat mitigation",
                "priority": "Review",
                "basis": (
                    f"ESA WorldCover 2021 v200 mapped {built_share:.2f}% "
                    "built-up cover, meeting the project's 50% screening trigger."
                ),
                "action": (
                    "Assess cool-roof suitability, shaded walking routes, "
                    "street trees and opportunities to retain permeable surfaces."
                )
            })
        else:
            recommendations.append({
                "title": "Preserve open and permeable surfaces",
                "priority": "Maintain",
                "basis": (
                    f"ESA WorldCover 2021 v200 mapped {built_share:.2f}% "
                    "built-up cover, below the project's 50% screening trigger."
                ),
                "action": (
                    "Avoid unnecessary sealing of open land and prioritize "
                    "shade around exposed pedestrian and gathering areas."
                )
            })

    if lst_data:
        mean_lst = lst_data.get("mean_lst_c")
        p90_lst = lst_data.get("p90_lst_c")
        observation_date = lst_data.get("observation_date", "date unavailable")
        if mean_lst is not None and p90_lst is not None:
            recommendations.append({
                "title": "Use the Landsat observation to target field checks",
                "priority": "Monitor",
                "basis": (
                    f"The selected daytime Landsat overpass on {observation_date} "
                    f"reported mean LST {mean_lst:.2f}°C and 90th percentile "
                    f"{p90_lst:.2f}°C."
                ),
                "action": (
                    "Inspect locations with higher surface-temperature values "
                    "on the map and compare them with shade, land cover and "
                    "on-site measurements before planning interventions."
                )
            })

    matched_changes = [
        item for item in (same_month_comparisons or [])
        if item.get("change_c") is not None
    ]
    if matched_changes:
        largest_change = max(
            matched_changes,
            key=lambda item: abs(item["change_c"])
        )
        direction = "increased" if largest_change["change_c"] > 0 else "decreased"
        recommendations.append({
            "title": "Review the same-month surface-temperature comparison",
            "priority": "Monitor",
            "basis": (
                f"{largest_change['month_name']} mean LST {direction} by "
                f"{abs(largest_change['change_c']):.2f}°C between "
                f"{largest_change['comparison_start_year']} and "
                f"{largest_change['comparison_end_year']}."
            ),
            "action": (
                "Check the underlying acquisition dates, valid-pixel coverage "
                "and local conditions. Treat this as an observed difference "
                "between single-date overpasses, not proof of a long-term "
                "climate trend."
            )
        })

    if not recommendations:
        recommendations.append({
            "title": "Collect environmental observations",
            "priority": "Data needed",
            "basis": "The required satellite measurements are not currently available.",
            "action": (
                "Retry the satellite analyses when source data is available; "
                "do not infer neighbourhood conditions from missing values."
            )
        })

    return recommendations


@main.route("/environmental-intelligence")
def environmental_intelligence():
    selected_city = request.args.get("city", "Nashik")
    selected_area_name = request.args.get("area", "")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = CITY_DATA[selected_city]["locations"]
    selected_area = next(
        (
            area for area in locations
            if area["name"] == selected_area_name
        ),
        None
    )

    weather = None
    vegetation_data = None
    built_up_data = None
    lst_data = None
    prediction = None
    history_data = None
    same_month_years = []
    same_month_comparisons = []
    chart_points = []
    chart_segments = []
    y_ticks = []
    x_labels = []
    selected_years = 1
    history_error = None
    source_errors = []

    if selected_area:
        latitude = selected_area["lat"]
        longitude = selected_area["lon"]

        try:
            weather = get_location_weather(latitude, longitude)
        except Exception as exc:
            current_app.logger.warning("Environmental intelligence weather error for: %s", exc)
            source_errors.append("Live weather is unavailable.")

        try:
            vegetation_data = analyze_vegetation(
                area_name=selected_area_name,
                latitude=latitude,
                longitude=longitude
            )
        except Exception as exc:
            current_app.logger.warning("Environmental intelligence vegetation error for: %s", exc)
            source_errors.append("Sentinel-2 vegetation analysis is unavailable.")

        try:
            built_up_data = analyze_built_up_coverage(
                area_name=selected_area_name,
                latitude=latitude,
                longitude=longitude
            )
        except Exception as exc:
            current_app.logger.warning("Environmental intelligence built-up error for: %s", exc)
            source_errors.append("ESA WorldCover built-up analysis is unavailable.")

        try:
            lst_data = analyze_land_surface_temperature(
                area_name=selected_area_name,
                latitude=latitude,
                longitude=longitude
            )
        except Exception as exc:
            current_app.logger.warning("Environmental intelligence Landsat error for: %s", exc)
            source_errors.append("Current Landsat surface-temperature analysis is unavailable.")

        if (
            weather
            and weather.get("is_live")
            and vegetation_data
            and built_up_data
        ):
            try:
                prediction = predict_heat_risk(
                    temperature=weather["temperature"],
                    humidity=weather["humidity"],
                    vegetation=vegetation_data["vegetation_percentage"],
                    wind_speed=weather["wind_speed"],
                    built_up_density=built_up_data["built_up_percentage"]
                )
            except Exception as exc:
                current_app.logger.exception("Environmental intelligence prediction error for: %s", exc)
                source_errors.append("Experimental model prediction is unavailable.")

        if request.args.get("load_trends") == "1":
            try:
                selected_years = int(request.args.get("years", "1"))
                if selected_years not in (1, 2, 3):
                    raise ValueError(
                        "Choose a Landsat history period of 1, 2 or 3 years."
                    )

                history_data = analyze_land_surface_temperature_history(
                    area_name=selected_area_name,
                    latitude=latitude,
                    longitude=longitude,
                    years=selected_years,
                    min_valid_coverage=0.20,
                    max_candidates_per_month=2
                )
                observations = history_data["observations"]
                same_month_years, same_month_comparisons = (
                    _build_same_month_comparison(observations)
                )
                (
                    chart_points,
                    chart_segments,
                    y_ticks,
                    x_labels
                ) = _build_historical_chart(observations)

            except Exception as exc:
                current_app.logger.exception("Environmental intelligence historical LST error for: %s", exc)
                history_error = (
                    "Historical Landsat observations are currently unavailable "
                    "for this neighbourhood and period."
                )

    recommendations = build_environmental_recommendations(
        vegetation_data=vegetation_data,
        built_up_data=built_up_data,
        lst_data=lst_data,
        same_month_comparisons=same_month_comparisons
    ) if selected_area else []

    return render_template(
        "environmental_intelligence.html",
        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),
        locations=locations,
        selected_area=selected_area,
        selected_area_name=selected_area_name,
        weather=weather,
        vegetation_data=vegetation_data,
        built_up_data=built_up_data,
        lst_data=lst_data,
        prediction=prediction,
        recommendations=recommendations,
        source_errors=source_errors,
        history_data=history_data,
        history_error=history_error,
        same_month_years=same_month_years,
        same_month_comparisons=same_month_comparisons,
        chart_points=chart_points,
        chart_segments=chart_segments,
        y_ticks=y_ticks,
        x_labels=x_labels,
        selected_years=selected_years
    )



def build_dashboard_weather_snapshot(locations):
    """Summarize only finite, live neighbourhood air-temperature observations."""
    observations = []

    for area in locations:
        weather = area.get("weather") or {}
        if weather.get("is_live") is not True:
            continue

        try:
            temperature = float(weather.get("temperature"))
        except (TypeError, ValueError):
            continue

        if not isfinite(temperature):
            continue

        observations.append({
            "name": str(area.get("name") or "Neighbourhood"),
            "temperature": round(temperature, 1),
        })

    observations.sort(
        key=lambda item: (-item["temperature"], item["name"].casefold())
    )

    average_temperature = (
        round(
            sum(item["temperature"] for item in observations) / len(observations),
            1
        )
        if observations else None
    )
    warmest = observations[0] if observations else None

    return {
        "total_count": len(locations),
        "live_count": len(observations),
        "average_temperature": average_temperature,
        "warmest_area": warmest["name"] if warmest else None,
        "warmest_temperature": warmest["temperature"] if warmest else None,
    }


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------


@main.route("/")
def home():

    selected_city = request.args.get("city", "Nashik")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    city_info = CITY_DATA[selected_city]
    locations = get_city_locations_with_weather(selected_city)

    # Get live weather
    weather = get_live_weather(selected_city)

    # Count demonstration risk areas
    high_count = sum(
        1 for area in locations if area["risk"] == "High"
    )

    medium_count = sum(
        1 for area in locations if area["risk"] == "Medium"
    )

    low_count = sum(
        1 for area in locations if area["risk"] == "Low"
    )

    total = len(locations)

    # Lowercase keys because index.html uses .low, .medium and .high
    risk_distribution = {
        "low": round(low_count / total * 100),
        "medium": round(medium_count / total * 100),
        "high": round(high_count / total * 100),
    }

    risk_level = (
        "High" if high_count >= 2
        else "Medium" if medium_count >= 1
        else "Low"
    )

    map_html = create_heat_map(selected_city, locations)
    weather_snapshot = build_dashboard_weather_snapshot(locations)

    return render_template(
        "index.html",

        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),

        # Weather variables expected by index.html
        weather_is_live=weather["is_live"],
        weather_source=weather["source"],
        weather_time=weather["time"],

        temperature=weather["temperature"],
        feels_like=weather["feels_like"],
        humidity=weather["humidity"],
        wind_speed=weather["wind_speed"],

        # Dashboard statistics
        high_risk_count=high_count,
        high_count=high_count,
        medium_count=medium_count,
        low_count=low_count,

        risk_level=risk_level,
        risk_distribution=risk_distribution,
        vegetation=city_info["vegetation"],
        weather_snapshot=weather_snapshot,

        map_html=map_html,
        locations=locations,
    )



@main.route("/area-analysis")
def area_analysis():

    selected_city = request.args.get("city", "Nashik")
    selected_area_name = request.args.get("area")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = get_city_locations_with_weather(selected_city)

    high_count = sum(1 for x in locations if x["risk"] == "High")
    medium_count = sum(1 for x in locations if x["risk"] == "Medium")
    low_count = sum(1 for x in locations if x["risk"] == "Low")

    selected_area = next(
        (area.copy() for area in locations
         if area["name"] == selected_area_name),
        None
    )

    area_map = None
    recommendations = []
    weather = None
    satellite = None
    satellite_error = None

    if selected_area:

        # 1. Reuse already fetched weather
        weather = selected_area.get("weather", {})

        # 2. Fetch satellite vegetation analysis
        try:
            satellite = analyze_vegetation(
                area_name=selected_area["name"],
                latitude=selected_area["lat"],
                longitude=selected_area["lon"]
            )

        except Exception as exc:
            current_app.logger.exception("Satellite analysis error")
            satellite_error = (
                "Satellite analysis is currently unavailable."
            )

        # 3. Create neighbourhood location map
        detail_map = folium.Map(
            location=[
                selected_area["lat"],
                selected_area["lon"]
            ],
            zoom_start=15,
            tiles="OpenStreetMap"
        )

        colors = {
            "High": "red",
            "Medium": "orange",
            "Low": "green"
        }

        if weather["is_live"]:
            popup_text = (
                f"<b>{selected_area['name']}</b><br>"
                f"Temperature: {weather['temperature']}°C (Live)<br>"
                f"Humidity: {weather['humidity']}%<br>"
                f"Feels Like: {weather['feels_like']}°C"
            )
        else:
            popup_text = (
                f"<b>{selected_area['name']}</b><br>"
                "Live weather unavailable"
            )

        folium.CircleMarker(
            location=[
                selected_area["lat"],
                selected_area["lon"]
            ],
            radius=15,
            popup=popup_text,
            tooltip=selected_area["name"],
            color=colors[selected_area["risk"]],
            fill=True,
            fill_color=colors[selected_area["risk"]],
            fill_opacity=0.7
        ).add_to(detail_map)

        # Folium's notebook iframe wrapper defaults to a 60%-aspect-ratio
        # container. Match the main Heat Map page and fill the responsive
        # neighbourhood map frame instead of leaving blank space below.
        area_map = detail_map._repr_html_()
        folium_outer_wrapper = '<div style="width:100%;">'
        full_height_outer_wrapper = '<div style="width:100%;height:100%;">'
        folium_wrapper = (
            '<div style="position:relative;width:100%;height:0;padding-bottom:60%;">'
        )
        full_height_wrapper = (
            '<div style="position:relative;width:100%;height:100%;padding-bottom:0;">'
        )

        if folium_outer_wrapper not in area_map or folium_wrapper not in area_map:
            raise RuntimeError(
                "Unexpected Folium iframe wrapper; neighbourhood map sizing was not adjusted."
            )

        area_map = area_map.replace(
            folium_outer_wrapper, full_height_outer_wrapper, 1
        )
        area_map = area_map.replace(
            folium_wrapper, full_height_wrapper, 1
        )

        # 4. Cooling recommendations
        if selected_area["risk"] == "High":
            recommendations = [
                "Increase tree plantation in this area.",
                "Encourage cool roofs on buildings.",
                "Develop additional green spaces."
            ]

        elif selected_area["risk"] == "Medium":
            recommendations = [
                "Protect existing trees and vegetation.",
                "Promote rooftop gardens.",
                "Improve shaded walking areas."
            ]

        else:
            recommendations = [
                "Maintain existing green spaces.",
                "Protect trees from unnecessary removal.",
                "Continue monitoring local heat conditions."
            ]

    if has_app_context():
        current_app.logger.debug(
            "TEMPLATE DATA: %s",
            [
                (loc.get("name"), loc.get("temp"), loc.get("live_temp"))
                for loc in locations
            ],
        )

    return render_template(
        "area_analysis.html",
        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),
        locations=locations,
        high_count=high_count,
        medium_count=medium_count,
        low_count=low_count,
        selected_area=selected_area,
        area_map=area_map,
        recommendations=recommendations,
        weather=weather,
        satellite=satellite,
        satellite_error=satellite_error
    )





# --------------------------------------------------
# HISTORICAL LAND SURFACE TEMPERATURE ANALYSIS
# --------------------------------------------------

def _build_seasonal_comparison(observations):
    """
    Summarize selected monthly scene means into IMD meteorological seasons.

    Seasonal values are the unweighted mean of observed monthly scene means.
    To avoid presenting a very incomplete season as representative, require
    at least two-thirds of the season's calendar months:
      - Winter: 2 of 2 months
      - Pre-monsoon: 2 of 3 months
      - Southwest monsoon: 3 of 4 months
      - Post-monsoon: 2 of 3 months

    A year/season with insufficient observations remains None. No values
    are interpolated, and changes compare the earliest and latest qualifying
    years for that season.
    """
    seasons = [
        ("Winter", (1, 2), 2),
        ("Pre-monsoon", (3, 4, 5), 2),
        ("Southwest monsoon", (6, 7, 8, 9), 3),
        ("Post-monsoon", (10, 11, 12), 2),
    ]

    grouped = {}
    all_years = set()

    for record in observations:
        year_text, month_text = record["month"].split("-")
        year = int(year_text)
        month = int(month_text)
        all_years.add(year)
        grouped.setdefault((year, month), []).append(record)

    years = sorted(all_years)
    comparisons = []

    for season_name, season_months, required_months in seasons:
        yearly_values = {}
        yearly_details = {}

        for year in years:
            monthly_records = [
                grouped[(year, month)][-1]
                for month in season_months
                if (year, month) in grouped
            ]
            observed_count = len(monthly_records)
            monthly_names = [
                record["month"] for record in monthly_records
            ]

            sufficient = observed_count >= required_months
            seasonal_mean = (
                round(
                    sum(record["mean_lst_c"] for record in monthly_records)
                    / observed_count,
                    2
                )
                if sufficient else None
            )

            yearly_values[str(year)] = seasonal_mean
            yearly_details[str(year)] = {
                "observed_month_count": observed_count,
                "required_month_count": required_months,
                "expected_month_count": len(season_months),
                "observed_months": monthly_names,
                "mean_valid_pixel_percentage": (
                    round(
                        sum(
                            record["valid_pixel_percentage"]
                            for record in monthly_records
                        ) / observed_count,
                        1
                    )
                    if monthly_records else None
                ),
                "sufficient": sufficient
            }

        qualifying_years = [
            year for year in years
            if yearly_values[str(year)] is not None
        ]

        if len(qualifying_years) >= 2:
            first_year = qualifying_years[0]
            last_year = qualifying_years[-1]
            change_c = round(
                yearly_values[str(last_year)]
                - yearly_values[str(first_year)],
                2
            )
        else:
            first_year = None
            last_year = None
            change_c = None

        comparisons.append({
            "season_name": season_name,
            "months": season_months,
            "required_month_count": required_months,
            "expected_month_count": len(season_months),
            "yearly_values": yearly_values,
            "yearly_details": yearly_details,
            "qualifying_years": qualifying_years,
            "comparison_start_year": first_year,
            "comparison_end_year": last_year,
            "change_c": change_c
        })

    return years, comparisons


def _build_same_month_comparison(observations):
    """
    Compare observed mean LST for the same calendar month across years.

    Missing year/month combinations remain None; they are never interpolated.
    The change for each month compares its earliest and latest available
    observations, and labels those exact years.
    """
    month_names = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]
    grouped = {}
    all_years = set()

    for record in observations:
        year_text, month_text = record["month"].split("-")
        year = int(year_text)
        month_number = int(month_text)
        all_years.add(year)
        grouped.setdefault(month_number, {})[year] = record

    years = sorted(all_years)
    comparisons = []

    for month_number in sorted(grouped):
        records_by_year = grouped[month_number]
        observed_years = sorted(records_by_year)
        temperatures = {
            str(year): records_by_year[year]["mean_lst_c"]
            for year in observed_years
        }
        coverage = {
            str(year): records_by_year[year]["valid_pixel_percentage"]
            for year in observed_years
        }

        if len(observed_years) >= 2:
            first_year = observed_years[0]
            last_year = observed_years[-1]
            change_c = round(
                records_by_year[last_year]["mean_lst_c"]
                - records_by_year[first_year]["mean_lst_c"],
                2
            )
        else:
            first_year = None
            last_year = None
            change_c = None

        comparisons.append({
            "month_number": month_number,
            "month_name": month_names[month_number - 1],
            "temperatures": temperatures,
            "coverage": coverage,
            "observed_years": observed_years,
            "comparison_start_year": first_year,
            "comparison_end_year": last_year,
            "change_c": change_c
        })

    return years, comparisons


def _build_historical_chart(observations):
    """Build a calendar-spaced chart and break lines across missing months."""
    if not observations:
        return [], [], [], []

    temperatures = [record["mean_lst_c"] for record in observations]
    y_min = float(floor(min(temperatures) - 1))
    y_max = float(ceil(max(temperatures) + 1))
    if y_max <= y_min:
        y_max = y_min + 2

    left, right = 76, 960
    top, bottom = 34, 270
    plot_width = right - left
    plot_height = bottom - top

    month_numbers = [
        int(record["month"][:4]) * 12 + int(record["month"][5:7]) - 1
        for record in observations
    ]
    first_month = month_numbers[0]
    last_month = month_numbers[-1]
    month_span = last_month - first_month

    chart_points = []
    chart_segments = []
    current_segment = []
    previous_month = None

    for month_number, record in zip(month_numbers, observations):
        if month_span == 0:
            x = left + plot_width / 2
        else:
            x = left + (
                (month_number - first_month) / month_span
            ) * plot_width

        y = bottom - (
            (record["mean_lst_c"] - y_min) / (y_max - y_min)
        ) * plot_height

        chart_points.append({
            "x": round(x, 2),
            "y": round(y, 2),
            "month": record["month"],
            "mean_lst_c": record["mean_lst_c"],
            "scene_id": record["scene_id"]
        })

        # Do not draw a line over missing calendar months.
        if previous_month is not None and month_number - previous_month > 1:
            if len(current_segment) >= 2:
                chart_segments.append(" ".join(current_segment))
            current_segment = []

        current_segment.append(f"{round(x, 2)},{round(y, 2)}")
        previous_month = month_number

    if len(current_segment) >= 2:
        chart_segments.append(" ".join(current_segment))

    y_ticks = []
    for tick_index in range(5):
        value = y_min + ((y_max - y_min) * tick_index / 4)
        y = bottom - ((value - y_min) / (y_max - y_min)) * plot_height
        y_ticks.append({
            "y": round(y, 2),
            "value": round(value, 1)
        })

    tick_step = 3 if month_span <= 18 else 6
    tick_months = list(range(first_month, last_month + 1, tick_step))
    if not tick_months or tick_months[-1] != last_month:
        tick_months.append(last_month)

    x_labels = []
    for month_number in tick_months:
        year, month_zero_based = divmod(month_number, 12)
        x = (
            left + plot_width / 2
            if month_span == 0
            else left + (
                (month_number - first_month) / month_span
            ) * plot_width
        )
        x_labels.append({
            "x": round(x, 2),
            "label": f"{year}-{month_zero_based + 1:02d}"
        })

    return chart_points, chart_segments, y_ticks, x_labels


@main.route("/historical-analysis")
def historical_analysis():

    selected_city = request.args.get("city", "Nashik")
    selected_area_name = request.args.get("area", "")
    load_requested = request.args.get("load") == "1"
    requested_years = request.args.get("years", "1")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = CITY_DATA[selected_city]["locations"]
    selected_area = next(
        (
            area for area in locations
            if area["name"] == selected_area_name
        ),
        None
    )

    historical_data = None
    error = None
    chart_points = []
    chart_segments = []
    y_ticks = []
    x_labels = []
    seasonal_years = []
    seasonal_comparisons = []
    season_years = []
    season_comparisons = []

    selected_years = 1

    if load_requested and selected_area:
        try:
            selected_years = int(requested_years)
            if selected_years not in (1, 2, 3):
                raise ValueError("Choose a historical period of 1, 2 or 3 years.")

            historical_data = analyze_land_surface_temperature_history(
                area_name=selected_area["name"],
                latitude=selected_area["lat"],
                longitude=selected_area["lon"],
                years=selected_years,
                min_valid_coverage=0.20,
                max_candidates_per_month=2
            )

            observations = historical_data["observations"]
            seasonal_years, seasonal_comparisons = (
                _build_same_month_comparison(observations)
            )
            season_years, season_comparisons = (
                _build_seasonal_comparison(observations)
            )
            (
                chart_points,
                chart_segments,
                y_ticks,
                x_labels
            ) = _build_historical_chart(observations)

        except Exception as exc:
            current_app.logger.warning(
                "Historical Landsat analysis error for %s (%s): %s",
                selected_city,
                selected_area,
                exc,
            )
            error = (
                "Historical Landsat observations are currently "
                "unavailable for this neighbourhood."
            )

    return render_template(
        "historical_analysis.html",
        cities=list(CITY_DATA.keys()),
        locations=locations,
        selected_city=selected_city,
        selected_area=selected_area,
        selected_area_name=selected_area_name,
        historical_data=historical_data,
        chart_points=chart_points,
        chart_segments=chart_segments,
        y_ticks=y_ticks,
        x_labels=x_labels,
        seasonal_years=seasonal_years,
        seasonal_comparisons=seasonal_comparisons,
        season_years=season_years,
        season_comparisons=season_comparisons,
        selected_years=selected_years,
        load_requested=load_requested,
        error=error
    )


# --------------------------------------------------
# AI HEAT RISK PREDICTIONS
# --------------------------------------------------

@main.route("/predictions", methods=["GET", "POST"])
def predictions():

    selected_city = request.values.get("city", "Nashik")
    selected_area_name = request.values.get("area", "")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = CITY_DATA[selected_city]["locations"]

    selected_area = next(
        (
            area for area in locations
            if area["name"] == selected_area_name
        ),
        None
    )

    weather = None
    vegetation_data = None
    built_up_data = None
    lst_data = None
    lst_error = None
    satellite_error = None
    prediction = None
    prediction_inputs = None
    error = None

    # Fetch live weather and satellite-derived land-cover metrics
    # whenever a valid neighbourhood is selected.
    if selected_area:
        latitude = selected_area["lat"]
        longitude = selected_area["lon"]

        weather = get_location_weather(latitude, longitude)

        satellite_errors = []

        try:
            vegetation_data = analyze_vegetation(
                area_name=selected_area["name"],
                latitude=latitude,
                longitude=longitude
            )
        except Exception as exc:
            current_app.logger.warning("Sentinel-2 vegetation analysis error: %s", exc)
            satellite_errors.append(
                "Sentinel-2 vegetation analysis is unavailable."
            )

        try:
            built_up_data = analyze_built_up_coverage(
                area_name=selected_area["name"],
                latitude=latitude,
                longitude=longitude
            )
        except Exception as exc:
            current_app.logger.warning("ESA WorldCover analysis error: %s", exc)
            satellite_errors.append(
                "ESA WorldCover built-up analysis is unavailable."
            )

        try:
            lst_data = analyze_land_surface_temperature(
                area_name=selected_area["name"],
                latitude=latitude,
                longitude=longitude
            )
        except Exception as exc:
            current_app.logger.warning("Landsat surface-temperature analysis error: %s", exc)
            lst_error = (
                "Landsat surface-temperature data is currently unavailable "
                "for this neighbourhood."
            )

        if satellite_errors:
            satellite_error = " ".join(satellite_errors)

    if request.method == "POST":

        try:
            if not selected_area:
                raise ValueError("Please select a neighbourhood first.")

            if not weather or not weather["is_live"]:
                raise ValueError(
                    "Live weather is unavailable. Please try again."
                )

            if not vegetation_data or not built_up_data:
                raise ValueError(
                    "Prediction was not run because satellite land-cover "
                    "data is unavailable. Please retry when both satellite "
                    "sources are available."
                )

            # Use computed satellite percentages, never form defaults.
            prediction_inputs = {
                "temperature": weather["temperature"],
                "humidity": weather["humidity"],
                "vegetation": vegetation_data["vegetation_percentage"],
                "wind_speed": weather["wind_speed"],
                "built_up_density": built_up_data["built_up_percentage"]
            }

            prediction = predict_heat_risk(**prediction_inputs)

        except ValueError as exc:
            error = str(exc)

        except (FileNotFoundError, OSError) as exc:
            error = f"Prediction model unavailable: {exc}"

    return render_template(
        "predictions.html",
        cities=list(CITY_DATA.keys()),
        locations=locations,
        selected_city=selected_city,
        selected_area_name=selected_area_name,
        selected_area=selected_area,
        weather=weather,
        vegetation_data=vegetation_data,
        built_up_data=built_up_data,
        lst_data=lst_data,
        lst_error=lst_error,
        satellite_error=satellite_error,
        prediction=prediction,
        prediction_inputs=prediction_inputs,
        error=error
    )


# --------------------------------------------------
# AI RECOMMENDATIONS
# --------------------------------------------------

@main.route("/recommendations")
def recommendations():

    selected_city = request.args.get("city", "Nashik")

    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    locations = CITY_DATA[selected_city]["locations"]

    recommendations_list = []

    # Recommendation database based on risk level
    recommendation_database = {

        "High": [
            {
                "title": "Increase Urban Tree Plantation",
                "description": "Prioritize tree plantation along roads, residential areas and exposed public spaces.",
                "benefit": "Provides shade and can reduce direct solar heat exposure.",
                "priority": "High",
                "icon": "bi bi-tree-fill"
            },
            {
                "title": "Implement Cool Roof Systems",
                "description": "Encourage reflective and heat-resistant roofing materials in buildings.",
                "benefit": "Can reduce roof surface heating and indoor heat gain.",
                "priority": "High",
                "icon": "bi bi-house-fill"
            },
            {
                "title": "Develop Shaded Public Spaces",
                "description": "Install shade structures near bus stops, footpaths and public gathering areas.",
                "benefit": "Improves outdoor thermal comfort for pedestrians.",
                "priority": "High",
                "icon": "bi bi-building"
            }
        ],

        "Medium": [
            {
                "title": "Promote Rooftop Gardens",
                "description": "Encourage vegetation on suitable rooftops and terraces.",
                "benefit": "Adds green cover and may reduce roof heat absorption.",
                "priority": "Medium",
                "icon": "bi bi-flower1"
            },
            {
                "title": "Protect Existing Vegetation",
                "description": "Preserve existing trees and prevent unnecessary removal of green cover.",
                "benefit": "Maintains shade and local vegetation.",
                "priority": "Medium",
                "icon": "bi bi-tree"
            },
            {
                "title": "Improve Walking Infrastructure",
                "description": "Create shaded pedestrian routes using trees and suitable shade structures.",
                "benefit": "Reduces direct sun exposure while walking.",
                "priority": "Medium",
                "icon": "bi bi-signpost-split"
            }
        ],

        "Low": [
            {
                "title": "Maintain Existing Green Spaces",
                "description": "Continue maintaining parks, gardens and roadside vegetation.",
                "benefit": "Helps preserve existing cooling benefits.",
                "priority": "Low",
                "icon": "bi bi-flower2"
            },
            {
                "title": "Monitor Local Temperature",
                "description": "Continue monitoring environmental conditions to identify future changes.",
                "benefit": "Supports early identification of increasing heat risk.",
                "priority": "Low",
                "icon": "bi bi-thermometer-half"
            }
        ]
    }

    # Generate recommendations for each sample location
    for area in locations:

        area_recommendations = recommendation_database.get(
            area["risk"], []
        )

        for item in area_recommendations:

            recommendations_list.append({
                **item,
                "area": area["name"]
            })

    # Count recommendation priorities
    high_priority_count = sum(
        1 for item in recommendations_list
        if item["priority"] == "High"
    )

    medium_priority_count = sum(
        1 for item in recommendations_list
        if item["priority"] == "Medium"
    )

    low_priority_count = sum(
        1 for item in recommendations_list
        if item["priority"] == "Low"
    )

    return render_template(
        "recommendations.html",
        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),
        recommendations=recommendations_list,
        high_priority_count=high_priority_count,
        medium_priority_count=medium_priority_count,
        low_priority_count=low_priority_count
    )



# --------------------------------------------------
# CLIMATE REPORTS
# --------------------------------------------------

def build_city_report_rows(locations):
    """Prepare report-ready values without substituting demonstration readings."""
    rows = []

    def finite_number(value, minimum=None, maximum=None):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not isfinite(number):
            return None
        if minimum is not None and number < minimum:
            return None
        if maximum is not None and number > maximum:
            return None
        return round(number, 2)

    for area in locations:
        weather = area.get("weather") or {}
        inputs = area.get("ai_prediction_inputs") or {}
        prediction = area.get("ai_prediction") or {}
        sources = area.get("ai_prediction_sources") or {}
        probabilities = prediction.get("probabilities") or {}

        temperature = (
            finite_number(weather.get("temperature"))
            if weather.get("is_live") is True else None
        )
        vegetation = finite_number(inputs.get("vegetation"), 0, 100)
        built_up = finite_number(inputs.get("built_up_density"), 0, 100)

        high_probability = finite_number(probabilities.get("High"), 0, 100)
        medium_probability = finite_number(probabilities.get("Medium"), 0, 100)
        intensity = None
        if high_probability is not None and medium_probability is not None:
            intensity = round(high_probability + 0.5 * medium_probability, 1)

        confidence = finite_number(prediction.get("confidence"), 0, 100)
        risk = prediction.get("risk")
        if risk not in ("High", "Medium", "Low"):
            risk = None

        rows.append({
            "name": str(area.get("name") or "Neighbourhood"),
            "temperature": temperature,
            "vegetation": vegetation,
            "built_up": built_up,
            "risk": risk,
            "confidence": confidence,
            "intensity": intensity,
            "weather_source": weather.get("source") if temperature is not None else None,
            "weather_time": weather.get("time") if temperature is not None else None,
            "vegetation_source": sources.get("vegetation") if vegetation is not None else None,
            "vegetation_date": sources.get("vegetation_date") if vegetation is not None else None,
            "built_up_source": sources.get("built_up") if built_up is not None else None,
            "built_up_year": sources.get("built_up_reference_year") if built_up is not None else None,
        })

    return rows


def build_city_report_findings(summary, rankings):
    """Create concise report findings from available metrics and independent rankings."""
    boards = {board["key"]: board for board in rankings}

    def leader(key):
        board = boards.get(key) or {}
        items = board.get("items") or []
        return items[0] if items else None

    findings = []
    weather_leader = leader("temperature")
    vegetation_leader = leader("vegetation")
    built_up_leader = leader("built_up")
    intensity_leader = leader("intensity")

    if summary["average_temperature"] is not None:
        detail = (
            f"Mean live air temperature was {summary['average_temperature']:.2f}°C "
            f"across {summary['weather_count']} of {summary['total_neighbourhoods']} "
            "neighbourhoods with usable weather readings."
        )
        if weather_leader:
            detail += (
                f" Highest available reading: {weather_leader['name']} "
                f"({weather_leader['value']:.2f}°C)."
            )
    else:
        detail = "No usable live air-temperature observations were available in this run."
    findings.append({"key": "temperature", "title": "Live air temperature", "detail": detail})

    if summary["average_vegetation"] is not None:
        detail = (
            f"Mean measured vegetation coverage was {summary['average_vegetation']:.2f}% "
            f"across {summary['vegetation_count']} neighbourhoods with usable Sentinel-2 data."
        )
        if vegetation_leader:
            detail += (
                f" Lowest measured coverage: {vegetation_leader['name']} "
                f"({vegetation_leader['value']:.2f}%)."
            )
    else:
        detail = "No usable Sentinel-2 vegetation measurements were available in this run."
    findings.append({"key": "vegetation", "title": "Vegetation coverage", "detail": detail})

    if summary["average_built_up"] is not None:
        detail = (
            f"Mean mapped built-up coverage was {summary['average_built_up']:.2f}% "
            f"across {summary['built_up_count']} neighbourhoods with usable ESA WorldCover data."
        )
        if built_up_leader:
            detail += (
                f" Highest mapped coverage: {built_up_leader['name']} "
                f"({built_up_leader['value']:.2f}%)."
            )
    else:
        detail = "No usable ESA WorldCover built-up measurements were available in this run."
    findings.append({"key": "built_up", "title": "Built-up coverage", "detail": detail})

    if summary["predicted_count"]:
        detail = (
            f"{summary['predicted_count']} of {summary['total_neighbourhoods']} "
            "neighbourhoods received an experimental model output. "
        )
        if summary["average_intensity"] is not None:
            detail += f"Mean expected-intensity index: {summary['average_intensity']:.1f}/100. "
        if intensity_leader:
            detail += (
                f"Highest index: {intensity_leader['name']} "
                f"({intensity_leader['value']:.1f}/100)."
            )
        detail += (
            " The Random Forest uses synthetic training data and is not a validated "
            "real-world heat-risk assessment."
        )
    else:
        detail = (
            "No neighbourhood received a successful experimental model output. "
            "Incomplete source inputs remain unavailable."
        )
    findings.append({"key": "intensity", "title": "Experimental AI outputs", "detail": detail})

    return findings


@main.route("/reports")
def reports():
    selected_city = request.args.get("city", "Nashik")
    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    run_requested = request.args.get("run") == "1"
    locations = []
    summary = None
    rankings = []
    report_rows = []
    findings = []
    report_generated_at = None
    error = None

    if run_requested:
        try:
            # City reports use the same explicit, on-demand source workflow
            # as City Comparison. They do not trigger historical Landsat scans.
            locations = get_city_locations_with_weather(selected_city)
            add_ai_predictions_to_locations(locations)
            summary = build_city_comparison_summary(locations)
            rankings = build_city_metric_rankings(locations)
            report_rows = build_city_report_rows(locations)
            findings = build_city_report_findings(summary, rankings)
            report_generated_at = datetime.now().astimezone().strftime(
                "%d %b %Y, %I:%M:%S %p %z"
            )
        except Exception as exc:
            current_app.logger.exception("City environmental report failed for %s", selected_city)
            error = (
                "The city report could not be generated. Please retry; "
                "unavailable measurements are not replaced with sample values."
            )

    return render_template(
        "reports.html",
        selected_city=selected_city,
        cities=list(CITY_DATA.keys()),
        run_requested=run_requested,
        locations=locations,
        summary=summary,
        rankings=rankings,
        report_rows=report_rows,
        findings=findings,
        report_generated_at=report_generated_at,
        error=error,
    )


# --------------------------------------------------
# DOWNLOAD CLIMATE REPORT AS PDF
# --------------------------------------------------

@main.route("/reports/download")
def download_report():
    selected_city = request.args.get("city", "Nashik")
    if selected_city not in CITY_DATA:
        selected_city = "Nashik"

    try:
        # Generate the PDF from a fresh explicit export request. The same
        # source workflow is used by the HTML report and City Comparison.
        locations = get_city_locations_with_weather(selected_city)
        add_ai_predictions_to_locations(locations)
        summary = build_city_comparison_summary(locations)
        rankings = build_city_metric_rankings(locations)
        rows = build_city_report_rows(locations)
        findings = build_city_report_findings(summary, rankings)
    except Exception as exc:
        current_app.logger.exception("City environmental PDF failed for %s", selected_city)
        return (
            "The city report could not be generated because the source data "
            "could not be loaded. Please retry.",
            503,
        )

    generated_at = datetime.now().astimezone().strftime("%d %B %Y, %I:%M %p %Z")
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "EnvironmentalReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#087b43"),
        fontSize=21,
        leading=25,
        spaceAfter=8,
    )
    subtitle_style = ParagraphStyle(
        "EnvironmentalReportSubtitle",
        parent=styles["Normal"],
        textColor=colors.HexColor("#52635b"),
        fontSize=9,
        leading=13,
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "EnvironmentalReportHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#087b43"),
        fontSize=13,
        spaceBefore=13,
        spaceAfter=7,
    )
    small_style = ParagraphStyle(
        "EnvironmentalReportSmall",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
    )
    table_header_style = ParagraphStyle(
        "EnvironmentalReportTableHeader",
        parent=small_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
        fontSize=7,
        leading=8,
    )

    def display_value(value, suffix=""):
        return f"{value}{suffix}" if value is not None else "Not available"

    def styled_table(data, widths):
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087b43")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5cf")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white, colors.HexColor("#f4faf6")
            ]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return table

    story = [
        Paragraph("URBAN HEAT AI", title_style),
        Paragraph("City-wide Environmental Insights Report", styles["Heading2"]),
        Paragraph(
            f"City: {html_escape(selected_city)}, Maharashtra<br/>"
            f"Generated: {html_escape(generated_at)}",
            subtitle_style,
        ),
        Paragraph(
            "This report summarizes available live weather, satellite land-cover "
            "measurements and experimental model outputs for configured neighbourhoods.",
            subtitle_style,
        ),
        Spacer(1, 6),
        Paragraph("1. Data coverage", heading_style),
    ]

    coverage_data = [
        ["Source / output", "Available", "Configured neighbourhoods"],
        ["Live Open-Meteo weather", str(summary["weather_count"]), str(summary["total_neighbourhoods"])],
        ["Sentinel-2 vegetation", str(summary["vegetation_count"]), str(summary["total_neighbourhoods"])],
        ["ESA WorldCover built-up", str(summary["built_up_count"]), str(summary["total_neighbourhoods"])],
        ["Complete vegetation + built-up inputs", str(summary["complete_environment_count"]), str(summary["total_neighbourhoods"])],
        ["Experimental AI predictions", str(summary["predicted_count"]), str(summary["total_neighbourhoods"])],
    ]
    story.append(styled_table(coverage_data, [76 * mm, 35 * mm, 55 * mm]))

    story.append(Paragraph("2. City-wide metric summary", heading_style))
    metric_data = [
        ["Metric", "Available neighbourhoods", "Mean value"],
        ["Live air temperature", str(summary["weather_count"]), display_value(summary["average_temperature"], " °C")],
        ["Vegetation coverage", str(summary["vegetation_count"]), display_value(summary["average_vegetation"], " %")],
        ["Built-up coverage", str(summary["built_up_count"]), display_value(summary["average_built_up"], " %")],
        ["Expected AI intensity (experimental)", str(summary["predicted_count"]), display_value(summary["average_intensity"], " / 100")],
    ]
    story.append(styled_table(metric_data, [68 * mm, 47 * mm, 51 * mm]))

    story.append(Paragraph("3. Measurement-led findings", heading_style))
    for item in findings:
        story.append(Paragraph(
            f"<b>{html_escape(item['title'])}:</b> {html_escape(item['detail'])}",
            small_style,
        ))
        story.append(Spacer(1, 5))

    story.append(Paragraph("4. Neighbourhood measurements", heading_style))
    area_data = [[
        "Neighbourhood", "Air temp. °C", "Vegetation %", "Built-up %", "AI risk", "Intensity"
    ]]
    for item in rows:
        area_data.append([
            Paragraph(html_escape(item["name"]), small_style),
            display_value(item["temperature"]),
            display_value(item["vegetation"]),
            display_value(item["built_up"]),
            item["risk"] or "Unavailable",
            display_value(item["intensity"]),
        ])
    story.append(styled_table(
        area_data,
        [45 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm, 21 * mm],
    ))

    story.append(Paragraph("5. Independent metric highlights", heading_style))
    highlights = [[
        Paragraph("Metric", table_header_style),
        Paragraph("Highest / lowest<br/>available neighbourhood", table_header_style),
        Paragraph("Value", table_header_style),
    ]]
    for key in ("temperature", "vegetation", "built_up", "intensity"):
        board = next((item for item in rankings if item["key"] == key), None)
        entries = board.get("items", []) if board else []
        if not entries:
            highlights.append([board["title"] if board else key, "No usable measurements", "Not available"])
            continue
        first = entries[0]
        highlights.append([
            board["title"],
            first["name"],
            f"{first['value']} {board['unit']}",
        ])
    story.append(styled_table(highlights, [72 * mm, 54 * mm, 40 * mm]))

    story.append(Paragraph("6. Interpretation and limitations", heading_style))
    limitations = (
        "Live air temperature, Sentinel-2 vegetation coverage and ESA WorldCover "
        "built-up coverage are separate indicators. Their acquisition dates and "
        "reference periods may differ. This report does not calculate a combined "
        "neighbourhood score. The AI model is a Random Forest trained on synthetic "
        "data; its classifications and expected-intensity index are experimental "
        "and are not validated real-world heat-health assessments. Missing readings "
        "are shown as unavailable rather than replaced with demonstration values. "
        "Historical Landsat archive scans are not run for every neighbourhood in "
        "this city report; they remain available in individual environmental profiles."
    )
    story.append(Paragraph(html_escape(limitations), small_style))
    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "Generated by Urban Heat AI | Climate Intelligence Platform",
        styles["Italic"],
    ))

    document.build(story)
    buffer.seek(0)
    filename = f"Urban_Heat_Environmental_Report_{selected_city.replace(' ', '_')}.pdf"
    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/pdf",
    )
