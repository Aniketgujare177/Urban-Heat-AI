# Deployment Guide

Urban Heat AI is a Flask application. This guide prepares the existing prototype
for deployment behind a production WSGI server. It does not make the
demonstration risk data or synthetic classifier production-validated.

## 1. Use the development branch

The deployment-ready changes are on:

`development/stability-audit`

Do not deploy the older `main` branch if you intend to demonstrate the latest
satellite-analysis and LST-regression-audit work.

## 2. Install dependencies

Use Python 3.12 or 3.14, matching the versions exercised by GitHub Actions.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Configure the secret key

Set a persistent, randomly generated `SECRET_KEY` in the hosting provider's
environment-variable settings. Generate one locally with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Do not commit the generated value or put it in source control. If the key is
missing, the application logs a warning and uses a temporary random key;
sessions will reset when the process restarts. A deployed environment should
always set the variable.

## 4. Start the web process

The repository includes a `Procfile` for platforms that recognize it:

```text
web: gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

The root `wsgi.py` module exposes the Flask application as `wsgi:app`.
For a provider with a separate start-command field, use:

```bash
gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

A single worker is a conservative starting point for a small instance because
satellite raster analysis can be memory-intensive. Reassess worker and thread
settings after observing actual memory, latency and concurrency under load.

## 5. Configure a health check

Use `/health` as the platform's HTTP health-check path. It returns a small JSON
response and deliberately does not call Open-Meteo, Microsoft Planetary
Computer, Sentinel-2, Landsat or ESA WorldCover.

A successful health check confirms that the Flask process can serve requests.
It does **not** prove that third-party data services are reachable or that
satellite analysis will succeed.

## 6. External services and operational limits

The application makes outbound requests to Open-Meteo and Microsoft Planetary
Computer, and accesses satellite products hosted through the relevant data
catalogues. The hosting provider must permit outbound HTTPS requests.

Free hosting plans may sleep, restart, limit memory/CPU, or have request
timeouts. A satellite request can be much heavier than a normal dashboard
request. Test the selected provider with the actual area-analysis and historical
analysis workflows before sharing the URL as a reliable live demo. Do not
promise continuous availability on a free plan.

## 7. Data and model disclosure for demos

Keep these distinctions visible when presenting the application:

- Current dashboard, heat-map, recommendation and report risk classifications
  include demonstration neighbourhood data.
- The existing Random Forest classifier was trained on synthetic data; its
  reported initial experiment is not real-world validation.
- Open-Meteo current weather is atmospheric weather data and must be labelled
  with its source and timestamp.
- Landsat output is a historical daytime land-surface-temperature observation,
  not live air temperature or a human heat-stress measurement.
- The experimental LST regression dataset is for land-surface-temperature
  regression, not a validated human heat-risk classifier.

Do not market the current prototype as a validated public-health warning system.

## 8. Verify after deployment

1. Open `/health` and confirm HTTP 200 with JSON status `ok`.
2. Open the dashboard and confirm the weather source/time label is sensible.
3. Open a supported area analysis and check that satellite unavailability is
   displayed clearly rather than replaced with invented values.
4. Try one historical Landsat analysis and note its scene availability and
   response time.
5. Download a sample PDF and verify that it clearly describes demonstration
   data.
6. Review server logs for missing `SECRET_KEY`, dependency errors, memory
   restarts and request timeouts.

Deployment is a separate operational step; this repository configuration
provides the WSGI entry point and run command but does not itself create a
hosting account or deploy the application.
