# 🌍 Urban Heat AI
### Turning Urban Heat Data into Intelligent Climate Action

**Urban Heat AI** is an AI-powered urban climate intelligence platform designed to analyze, visualize and predict urban heat risks across city neighbourhoods. The project aims to support climate-aware urban planning by combining Machine Learning, satellite imagery, vegetation analysis and weather information.

> 🚧 **Project Status: Work in Progress**
>
> Urban Heat AI is currently under development. The present version includes an interactive dashboard and several working analysis modules. Some features, data integrations and model improvements are still being developed and tested. This is not yet a completed or production-ready system.

---

## 🎯 Project Objective

Urban areas are increasingly affected by rising temperatures due to rapid urbanization, dense infrastructure, reduced vegetation and changing climatic conditions.

The objective of Urban Heat AI is to develop an intelligent platform that can:

- Identify potential urban heat-risk areas.
- Analyze neighbourhood-level environmental conditions.
- Study vegetation patterns using satellite imagery.
- Integrate weather information for environmental analysis.
- Generate AI-based heat-risk predictions.
- Provide recommendations to support urban cooling and climate resilience.

## ✨ Key Features

### 1. Interactive Dashboard
- City-level climate information.
- Overview of environmental indicators.
- Visual representation of urban heat-related information.

### 2. Interactive Heat Map
- Geographical visualization of neighbourhoods.
- Interactive map-based exploration.
- Heat-risk visualization for supported locations.

### 3. Neighbourhood Area Analysis
- Neighbourhood-level environmental analysis.
- Temperature and weather information.
- Vegetation analysis using Sentinel-2 NDVI.
- Built-up land-cover coverage from ESA WorldCover 2021.
- Land surface temperature analysis from Landsat 8/9 Collection 2 Level-2.

### 4. AI-Based Heat Predictions
- Machine Learning-based heat-risk classification.
- Random Forest model integration.
- Prediction results with class-probability estimates.
- Satellite-derived vegetation and built-up coverage used as environmental model inputs.

### 5. Intelligent Recommendations
- Suggestions for urban cooling.
- Vegetation and green-space improvement ideas.
- Climate-conscious mitigation strategies.

### 6. Historical Land Surface Temperature
- Three-year Landsat 8/9 Collection 2 Level-2 observation archive.
- Best-quality scene selected for each calendar month using valid-pixel coverage.
- Historical mean, median and 90th-percentile surface-temperature comparison.
- Missing months are omitted when scenes fail the configured quality screen; no temperatures are fabricated.

### 7. Reports and Visualization
- Environmental data summaries.
- Visual insights for analysis.
- Report-related functionality under development.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS, Bootstrap, JavaScript |
| Machine Learning | Scikit-learn, Random Forest |
| Data Processing | Pandas, NumPy |
| Geospatial Visualization | Folium |
| Weather Data | Open-Meteo |
| Satellite Imagery | Sentinel-2, Landsat Collection 2 Level-2, ESA WorldCover |
| Development Environment | VS Code |

---

## 🧠 Machine Learning

The current prototype integrates a Random Forest classification model for urban heat-risk analysis.

**Initial model experiment:**
- Training samples: 4,000
- Testing samples: 1,000
- Initial test accuracy: 95%

**Important:** These results were obtained using synthetic data. They should not be interpreted as validated real-world prediction accuracy. Further training, real-world dataset integration and independent validation are required.

---

## 🛰️ Satellite and Vegetation Analysis

Urban Heat AI uses multiple satellite products for neighbourhood-level environmental analysis:

- **Sentinel-2 Level-2A:** vegetation coverage is estimated from clear land pixels with NDVI greater than 0.3.
- **ESA WorldCover 2021 v200:** built-up coverage is calculated from valid 10 m land-cover pixels classified as class 50. This is a static 2021 reference map, not live built-up change data.
- **Landsat 8/9 Collection 2 Level-2:** land surface temperature is calculated from the ST_B10 band after applying the USGS scale factor and offset. Cloud, cirrus, shadow, snow, water, fill, terrain-occluded and high-uncertainty pixels are excluded. The current maximum ST_QA uncertainty is set to 3.5 K based on observed Nashik scenes; this is a project-selected screening threshold, not a USGS-mandated cutoff. The Level-2 product is distributed on a 30 m grid, while the TIRS thermal measurement is natively 100 m and resampled to that grid.

Landsat surface temperature is a daytime satellite observation of the land surface, not current atmospheric air temperature. It is shown separately and is not yet an input to the current Random Forest model. The latest-scene view compares recent candidate scenes by valid-pixel coverage, then prefers the newest acquisition when coverage ties. Opening the historical page only loads its selector; the archive scan starts after the user explicitly presses Load. The historical view searches one, two or three years and retains one best-quality single-scene observation per calendar month. Alongside the observation timeline, it compares the same calendar month across years, reports changes only when at least two actual observations exist, and leaves missing year/month combinations blank. It also groups observations into the IMD meteorological seasons used for India: winter (January-February), pre-monsoon (March-May), southwest monsoon (June-September), and post-monsoon (October-December). A seasonal value is an unweighted mean of available monthly scene means and is shown only when at least two-thirds of that season's months are observed; the contributing months and mean pixel coverage are displayed. The grouping follows the [India Meteorological Department's seasonal classification](https://www.imdpune.gov.in/Reports/forecaster_guide.pdf). Its chart uses actual calendar-month spacing and breaks line segments across missing months, so gaps are not drawn as continuous temperature changes. All time ranges evaluate up to two recent candidates per month. The one-year option remains the quickest because it searches fewer months; checking a second scene prevents a low-coverage newest acquisition from hiding a better scene later in the same month. It is not a monthly mean or composite, and seasonal differences must be considered; it should not be interpreted alone as proof of a long-term warming or cooling trend. Months below the configured 20% valid-pixel coverage threshold are omitted. Acquisition can be days or weeks old and availability depends on scene quality and surface-temperature product coverage.



### Historical weather alignment for future ML training

A timestamp-aligned historical weather service has been added as an ML data-pipeline building block. For a Landsat acquisition timestamp, it requests hourly temperature at 2 m, relative humidity at 2 m and wind speed at 10 m from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), using the ERA5-Seamless model. ERA5-Seamless combines ERA5-Land temperature and humidity with ERA5 wind data, so the requested 10 m wind-speed variable is available. It matches the closest hourly UTC record and rejects the match when it is more than 90 minutes from the satellite acquisition time. The returned record retains the weather-model name, source, matched timestamp, time difference and weather-grid coordinates. ERA5-Seamless values are reanalysis estimates, not measurements from a weather station in the selected neighbourhood; temperature/humidity and wind are drawn from the ERA5-Land and ERA5 components respectively.

The timestamp-aligned weather service is now used by a dataset collector. For every retained Landsat monthly observation, the collector requests historical ERA5-Seamless weather at the Landsat acquisition time and requests a Sentinel-2 vegetation scene from the **15 days before** that Landsat pass (nearest date first, cloud cover as a tie-breaker). It also includes ESA WorldCover 2021 built-up coverage, which is a static reference layer. Scene identifiers, acquisition/matched timestamps, grid coordinates, source names, model metadata and weather units are retained in each row.

The resulting CSV is an **experimental land-surface-temperature regression dataset**: the target is Landsat mean LST in °C. It is not a human heat-stress label or a validated heat-risk training set. The current app Random Forest remains trained on synthetic classification data, and no real-world model accuracy is claimed. Dataset collection is a first step; sample volume, temporal coverage, spatial independence, data quality and a defensible model evaluation design must be reviewed before model training.
---

## 🏙️ Supported Cities

The current prototype includes sample city configurations for:

- Nashik
- Pune
- Mumbai
- Nagpur

Additional cities and improved location-level data coverage are planned.

---

## 🚧 Current Development Status

Urban Heat AI is an ongoing development project.

**Currently implemented / available in the prototype:**
- Flask-based web application.
- Interactive dashboard.
- Interactive heat map.
- Neighbourhood analysis interface.
- Weather data integration using Open-Meteo.
- Sentinel-2 satellite analysis pipeline.
- Initial Random Forest model.
- Recommendation and report interfaces.

**Still in progress:**
- Expanding and validating real-world datasets.
- Improving prediction reliability.
- Enhancing satellite data coverage.
- Optimizing application performance.
- Completing multilingual support.
- Improving report generation.
- Testing and refining all application modules.

Features may change as development continues.

---

## 🔮 Future Improvements

- Integration of more reliable historical and real-time environmental datasets.
- Improved AI/ML model training and validation.
- Expanded satellite-based environmental analysis.
- Support for additional cities and neighbourhoods.
- Enhanced prediction and visualization capabilities.
- Improved multilingual experience in English, Marathi and Hindi.
- More advanced climate mitigation recommendations.
- Further performance and usability improvements.

---

## 💡 Project Vision

Urban Heat AI aims to transform environmental data into meaningful insights that can help people understand urban heat patterns and explore practical climate adaptation strategies.

The long-term vision is to build a scalable climate intelligence platform that supports greener, cooler and more sustainable cities.

---

## 📌 Development Note

This repository represents an actively evolving prototype. It is being developed for learning, experimentation and climate-focused innovation. The application is not yet a fully validated environmental monitoring or decision-making system.

**Contributions, feedback and suggestions are welcome.**

---

**Developed by:** Aniket Gujare

**Project:** Urban Heat AI

**Tagline:** Turning Urban Heat Data into Intelligent Climate Action.

---

## 📥 Collect a real-world LST dataset

The initial collector operates on one configured neighbourhood at a time and defaults to a one-year Landsat archive. Run it from the repository root after installing the project dependencies:

```powershell
python -m models.collect_real_world_dataset --city Nashik --area "College Road" --years 1
```

Use `--years 2` or `--years 3` to request a longer Landsat archive. The supported city and neighbourhood names are defined in `app/routes.py`; the area name must match exactly. The collector skips observations when a valid aligned weather or Sentinel-2 record cannot be obtained and does not fill missing values.

The output is `data/real_world_training_data.csv`. It is intentionally excluded from Git because it is generated from external data services and may contain a changing set of observations. Run the command again to update existing observations by Landsat scene ID.

**Important limitations:** Landsat mean LST is the target, while historical weather values are ERA5-Seamless reanalysis estimates (ERA5-Land temperature/humidity plus ERA5 wind) and Sentinel-2 NDVI is from a nearby earlier acquisition. Built-up coverage uses the static 2021 ESA WorldCover reference. These data sources have different spatial resolutions and measurement characteristics. The CSV is a research/engineering dataset for an experimental LST regression task, not direct training data for human heat-health risk classification. The synthetic Random Forest classifier remains unchanged until there is enough data for an appropriate independent validation design.

---

## 🗂️ Experimental dataset documentation

The current local dataset snapshot and its source provenance, schema, quality
rules, feature policy, validation results and limitations are documented in
[the dataset card](docs/DATA_CARD.md). The full generated CSV remains excluded
from Git.

---

## 🔬 Audit the experimental LST regression dataset

After collecting `data/real_world_training_data.csv`, run the reproducible robustness audit from the repository root:

```powershell
python -m models.audit_lst_regression
```

The audit:
- validates required columns, finite numeric values and unique sample IDs;
- reserves the latest seven acquisition dates outside development cross-validation;
- evaluates the mean baseline, Ridge Seasonal and Random Forest Seasonal using expanding-window folds grouped by acquisition date;
- evaluates spatial transfer with GroupKFold folds that hold out entire neighbourhoods and entire cities;
- evaluates joint spatiotemporal transfer by training on earlier dates from other groups and testing later dates from wholly held-out neighbourhoods and cities;
- estimates exploratory Ridge feature importance using permutation on each temporal validation fold;
- reports standardized Ridge coefficient stability across folds; and
- compares results after applying 20%, 50%, 80%, 90% and 95% Landsat valid-pixel coverage thresholds, using the same date folds.

Optional arguments include `--input`, `--holdout-dates`, `--splits`, `--permutation-repeats` and `--coverage-thresholds`.

**Interpretation limits:** the latest-date reserve was inspected in earlier model-development experiments and is not an untouched final test set. Spatial grouped validation measures transfer to held-out neighbourhoods or cities, but acquisition dates can overlap across spatial groups; it is not a future-time test. The combined spatiotemporal diagnostic excludes the held-out group from training and uses only earlier dates for training, but its latest-date reserve was previously inspected and is not an untouched final test set. The dataset has only four cities and sixteen neighbourhoods, so these grouped results are exploratory and sensitive to the small group count. Permutation importance is exploratory, especially when inputs are correlated; it does not establish causal influence. Coverage filtering is a sensitivity analysis, not an automatic instruction to discard observations. The audit does not save or promote a model, change the synthetic heat-risk classifier, or modify the source CSV.

The committed synthetic Random Forest classifier was serialized with scikit-learn 1.9.1. The dependency is pinned to that version so the existing pickle is loaded with its training version; retraining or replacing that classifier is a separate task.

---

## 🚀 Deployment

A production WSGI entry point, `Procfile`, lightweight `/health` endpoint and
deployment checklist are included. See [the deployment guide](docs/DEPLOYMENT.md)
for environment configuration, startup command, health-check behavior and
prototype data limitations. Deployment itself must be configured with a
hosting provider; no hosted instance is created by these repository files.

---

## 💻 Local Development Setup

### Requirements

- Python 3.14 (used in the current local development environment)
- Git

The GitHub Actions workflow also checks the project with Python 3.12 and 3.14.

### Windows PowerShell

```powershell
git clone https://github.com/Aniketgujare177/Urban-Heat-AI.git
cd Urban-Heat-AI

py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

# Optional but recommended: set a persistent local secret for Flask
$env:SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"

python -m app.run
```

Open `http://127.0.0.1:5000` in your browser.

### Run the automated checks

```powershell
python -m pytest -q
```

The route smoke tests mock weather responses so they do not depend on an external weather API.

### Configuration and data notes

- Set the `SECRET_KEY` environment variable before deploying. When it is not set, the app creates a temporary random key for local development; sessions will reset when the process restarts.
- Satellite analysis requires internet access to Microsoft Planetary Computer and the relevant Sentinel-2, Landsat and ESA WorldCover assets.
- Sentinel-2 vegetation and ESA WorldCover built-up coverage are calculated for a neighbourhood analysis window around the selected point. ESA WorldCover is a static 2021 reference.
- Landsat LST is a single-scene daytime surface-temperature observation. It is not live air temperature; the chosen scene date and valid-pixel statistics are shown in the app. The 3.5 K ST_QA limit is an application-level filter based on observed scene uncertainty values and should be reviewed as more locations and dates are tested.
- The current dashboard/heat-map risk labels and sample area temperatures remain demonstration data.
- The Random Forest model is trained on synthetic data. Replacing manual land-cover inputs with satellite-derived measurements does not validate the model; reported probabilities and accuracy are not real-world validation.
