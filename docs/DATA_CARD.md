# Urban Heat AI — Experimental LST Dataset Card

**Dataset name:** Urban Heat AI real-world LST regression dataset  
**Baseline local snapshot:** 106 observations  
**Expanded pilot snapshot (16 December 2026 audit):** 225 observations  
**Status:** Experimental research/engineering dataset; not a validated heat-health dataset  
**Location scope:** Mumbai, Nagpur, Nashik and Pune, India  
**Maintainer:** Urban Heat AI project

## 1. Summary

This dataset aligns one Landsat 8/9 daytime land-surface-temperature (LST)
observation with historical weather, a preceding Sentinel-2 vegetation
observation and a static ESA WorldCover built-up reference.

The prediction target is `target_lst_c`, the mean Landsat LST in degrees
Celsius. The dataset is designed for exploratory regression of satellite-
derived surface temperature. It does not contain hospital heatstroke records,
heat complaints, personal heat exposure, survey responses or validated
human heat-risk labels.

## 2. Snapshot profile

### 2.1 Baseline dataset

The 106-row local snapshot used in the original December 2026 model experiments contains:

| Profile item | Value |
|---|---:|
| Observations | 106 |
| Cities | 4 |
| Neighbourhoods | 16 |
| Unique Landsat acquisition dates | 32 |
| Unique Landsat scene IDs | 39 |
| Dataset columns | 34 |
| Duplicate sample IDs | 0 |
| Duplicate city–area–scene keys | 0 |
| Missing cells in the collected snapshot | 0 |
| Mean Landsat valid-pixel coverage | 95.27% |
| Median Landsat valid-pixel coverage | 100.00% |
| Minimum Landsat valid-pixel coverage | 33.75% |

### Observations by city

| City | Rows | Configured neighbourhoods represented |
|---|---:|---:|
| Mumbai | 28 | 4 |
| Nagpur | 35 | 4 |
| Nashik | 21 | 4 |
| Pune | 22 | 4 |
| **Total** | **106** | **16** |

The date distribution is uneven. Not every city/neighbourhood has observations
in every month or season, and monsoon-period coverage is particularly
incomplete. A row count should not be interpreted as an equal or independent
sample from each city, neighbourhood, season or weather condition.

The baseline profile above describes the original 106-row CSV used for the recorded
experiments. The expanded pilot below is a separate local CSV. Neither CSV is
committed to Git; a fresh collection can produce a different row count as new
scenes become available and quality filters accept or reject different observations.

### 2.2 Expanded pilot dataset — audited 16 December 2026

The separate `data/real_world_training_data_expanded_pilot.csv` snapshot was
profiled with `python -m models.audit_expanded_dataset`. Its reported integrity,
range and alignment checks completed without flags:

| Profile item | Value |
|---|---:|
| Observations | 225 |
| Cities | 4 |
| Neighbourhoods represented | 16 of 16 configured |
| Unique Landsat scene IDs | 94 |
| Duplicate sample IDs | 0 |
| Duplicate city–area–scene keys | 0 |
| Missing cells across required dataset fields | 0 |
| Invalid observation/Sentinel/weather timestamps | 0 |
| Reported measurement-range and time-alignment flags | 0 |
| Observation date range | 21 Dec 2023 – 5 Dec 2026 |

**Observations by city:** Mumbai 79, Nagpur 85, Nashik 39 and Pune 22.
The neighbourhood-level counts are:

| City | Neighbourhood | Rows |
|---|---|---:|
| Mumbai | Andheri | 20 |
| Mumbai | Borivali | 20 |
| Mumbai | Dadar | 19 |
| Mumbai | Kurla | 20 |
| Nagpur | Civil Lines | 22 |
| Nagpur | Dharampeth | 26 |
| Nagpur | Manish Nagar | 17 |
| Nagpur | Sitabuldi | 20 |
| Nashik | College Road | 14 |
| Nashik | Gangapur Road | 14 |
| Nashik | Nashik Road | 6 |
| Nashik | Panchavati | 5 |
| Pune | Aundh | 6 |
| Pune | Hadapsar | 4 |
| Pune | Kothrud | 6 |
| Pune | Shivajinagar | 6 |

**Observations by year:** 2023: 5; 2024: 57; 2025: 59; 2026: 104.
Calendar-month counts pooled across all years are: January 19, February 34,
March 37, April 36, May 21, June 6, July 0, August 0, September 0, October 19,
November 31 and December 22.

The expanded pilot is substantially imbalanced across neighbourhoods and
seasons. July–September have no retained observations in this snapshot; June
has only six. Several Nashik and Pune neighbourhoods have four to six rows.
Pooled month counts do not describe coverage in each individual year. The
reason for the missing monsoon-period observations has not been established
by this profile alone. Do not relax Landsat quality screens merely to increase
row counts. These clean integrity checks do not establish representative
sampling, independent observations, measurement accuracy or model validity.

The metrics in Section 6 below describe the earlier 106-row baseline
experiments only. They must not be attributed to the 225-row expanded pilot.
A new, explicitly versioned validation run is required before reporting
performance on the expanded pilot.

## 3. Data sources and provenance

| Dataset fields | Source | Meaning and limitations |
|---|---|---|
| `target_lst_c`, `lst_median_c`, `lst_p90_c`, `lst_valid_pixel_percentage`, `landsat_scene_id`, `observation_datetime` | Landsat 8/9 Collection 2 Level-2 ST_B10, accessed through Microsoft Planetary Computer | Daytime satellite land-surface temperature and scene-quality metadata. It is not near-surface air temperature. |
| `temperature`, `humidity`, `wind_speed`, weather timestamp/model/source/grid fields | Open-Meteo Historical Weather API, ERA5-Seamless | Reanalysis estimates aligned to the Landsat pass. Temperature and humidity use ERA5-Land; wind uses ERA5. These are not neighbourhood weather-station measurements. |
| `vegetation`, `mean_ndvi`, Sentinel scene/date/cloud/valid-pixel fields | Sentinel-2 Level-2A | Vegetation percentage and NDVI from a scene selected within the 15 days before the Landsat acquisition. NDVI is a spectral vegetation indicator, not a direct measure of tree canopy or shade. |
| `built_up_density`, `worldcover_dataset_year` | ESA WorldCover 2021 v200 | Built-up percentage based on class 50 at 10 m resolution. This is a static 2021 reference, not a current built-up change measurement. |
| `city`, `area_name`, `latitude`, `longitude` | Project neighbourhood configuration | Identifies the configured neighbourhood analysis point and city. It does not represent a dense network of in-situ monitoring stations. |

The source IDs, acquisition timestamps, weather-match timestamp and offset,
units, grid coordinates, source names and WorldCover reference year are retained
to make each observation traceable.

## 4. Alignment and quality rules

- Landsat scenes are evaluated with the project's quality masks and
  uncertainty screen. The current collector requires at least 20% valid
  Landsat pixels for a monthly observation.
- The Landsat ST_B10 digital number is converted using the Collection 2
  Level-2 scale and offset, then expressed in degrees Celsius.
- The current project-selected maximum ST_QA uncertainty is 3.5 K. This is
  an application screening choice, not a USGS-mandated threshold.
- Historical weather is matched to the Landsat acquisition time using the
  nearest hourly record. A match farther than 90 minutes is rejected.
- The Sentinel-2 vegetation scene must be from the 15 days before the Landsat
  pass. Future Sentinel imagery is not accepted.
- ESA WorldCover 2021 is static and may be temporally mismatched with later
  Landsat and weather observations.
- Incomplete rows are skipped rather than filled with synthetic or interpolated
  values.

These rules improve provenance and reduce obvious temporal leakage, but they
do not remove spatial-resolution differences, reanalysis uncertainty, sensor
measurement error or all possible confounding.

## 5. Model feature policy

The experimental feature set used in the seasonal regression audit is:

- `temperature`
- `humidity`
- `wind_speed`
- `vegetation`
- `built_up_density`
- `doy_sin`
- `doy_cos`

The final two features encode annual seasonality from the Landsat acquisition
date. `target_lst_c` is the regression target. The target-derived
`lst_median_c` and `lst_p90_c` are not model inputs, to avoid target
leakage. `lst_valid_pixel_percentage` is quality metadata, not a predictor
in this feature set.

## 6. Exploratory validation snapshot — 106-row baseline only

The December 2026 robustness audit used 83 development observations across
25 acquisition dates and three expanding-window, date-grouped validation
folds. It reserved 23 recent observations across seven dates
(2026-10-23 to 2026-11-19) outside those folds.

Mean fold metrics:

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Mean baseline | 7.276 | 7.815 | -6.767 |
| Random Forest Seasonal | 3.880 | 4.777 | -1.809 |
| Ridge Seasonal | 2.010 | 2.405 | 0.161 |

These are exploratory metrics from a small, uneven dataset. The reserved recent
dates were inspected in earlier model-development experiments and are **not an
untouched final test set**. The cross-validation folds are temporal, but they
do not establish robust transfer to unseen cities or future seasons. The model
is not production-validated.

The audit command includes grouped spatial diagnostics that hold out all
rows from complete neighbourhood groups and complete city groups. It also
reports a combined spatiotemporal diagnostic: training rows must come from
other groups and earlier dates, while validation rows must come from the
held-out group during the latest reserved date window. This tests a stricter
transfer scenario, but the reserved dates in this snapshot were inspected in
earlier experiments and are not an untouched final test set. The combined report retains per-group error metrics and pools all
out-of-sample predictions by model to calculate overall MAE, RMSE and R².
Per-group R² can be undefined when a held-out group has only one observation;
pooled metrics address that small-group limitation but do not remove the
dataset's limited sample-size and date-range constraints. The grouped and
combined metrics are printed by the current audit rather than recorded in this
historical snapshot table.

The current application Random Forest heat-risk classifier remains trained on
synthetic labels. This LST regression task does not replace that classifier
and must not be described as validated human heat-risk prediction.

## 7. Intended uses

Appropriate uses include:

- Reproducing the project's data-ingestion and timestamp-alignment workflow.
- Inspecting the provenance and quality metadata of collected observations.
- Exploratory modelling of Landsat daytime surface temperature.
- Developing and testing geospatial data-processing code.

## 8. Uses not supported by this dataset

Do not use this dataset alone to:

- Issue public-health or heatstroke warnings.
- Estimate personal heat exposure or human thermal comfort.
- Claim neighbourhood air temperature or ground-station accuracy.
- Rank all cities or neighbourhoods by true human heat risk.
- Claim causal effects of vegetation, built-up density or weather on LST.
- Advertise the current classifier as validated real-world AI.

## 9. Reproduction

From the repository root, collect one configured neighbourhood at a time:

```powershell
python -m models.collect_real_world_dataset --city Nashik --area "College Road" --years 1
```

Choose another supported city/neighbourhood from `app/routes.py`, and use
`--years 2` or `--years 3` for a longer archive. The default output is
`data/real_world_training_data.csv`, which is intentionally git-ignored.

### Incremental resume and checkpoints

The collector reads the selected output CSV before aligning observations.
By default, a Landsat scene already recorded for the same city and
neighbourhood is skipped before weather and Sentinel-2 alignment. The static
WorldCover layer is fetched only when that neighbourhood has at least one new
scene to align. Every newly completed, validated observation is upserted to
the CSV immediately, rather than waiting for the entire neighbourhood to
finish. This preserves completed rows if a later observation encounters a
network failure or the run is stopped.

The Landsat history scan also maintains local month-level checkpoints
under `data/.cache/landsat_history/` (git-ignored). A completed month stores
the scene IDs considered and the selected LST summary. On a later run, that
month is reused only when the current catalogue returns the same candidate
scene IDs; a changed candidate list invalidates the month and triggers a fresh
quality evaluation. A month interrupted by a transient raster/network failure
is not marked complete. Previously completed months remain on disk and are
reused on the next run, while the interrupted month is retried. Checkpoint
writes use an atomic temporary-file replacement.

The catalogue query is still performed on each run so candidate changes can
be detected. The cache avoids repeating raster evaluation for unchanged,
completed months; it does not eliminate the STAC catalogue request. These
checkpoints are local, re-creatable engineering artifacts and are not part of
the training CSV or committed to Git.

To continue the expanded pilot, pass its exact CSV path so the collector reads
and updates that same file:

```powershell
python -m models.collect_real_world_dataset --city Nashik --area "Panchavati" --years 3 --output data/real_world_training_data_expanded_pilot.csv
```

Use `--refresh-existing-scenes` only when you intentionally want to re-run
weather and Sentinel alignment for selected scene keys that are already in
the output CSV. Without that flag, existing keys are skipped automatically.
The same resume behaviour applies to `--all-areas`, provided the same
`--output` path is used on every run.

Run the relevant local audit after collection:

```powershell
# Expanded pilot integrity and coverage audit
python -m models.audit_expanded_dataset

# Earlier baseline LST regression audit (metrics in Section 6)
python -m models.audit_lst_regression
```

Because upstream satellite catalogues and reanalysis data may be updated and
the scene-quality filters may change the retained observations, re-running
collection is not guaranteed to recreate the exact historical CSV snapshot.
