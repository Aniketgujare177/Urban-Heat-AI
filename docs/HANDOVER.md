# Urban Heat AI — Project Handover

- **Branch:** `development/stability-audit`
- **Latest verified commit:** `0891184a878a687499c484b23ec880a2b32807f2` (built on `6d71dfd`)
- **Startup:** `python -m app.run` (dev) | `gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120` (prod)
- **Test baseline:** `148 passed, 0 failed` (1 third-party `planetary_computer` Pydantic deprecation warning)

## Model & Data Boundaries
- **Heat-risk classifier (`models/heat_risk_model.pkl`):** Random Forest trained on synthetic data (`scikit-learn==1.9.1`). Not real-world validated.
- **Experimental LST regression:** Audited separately (`audit_lst_regression.py`); held-out cities pooled results: Ridge Seasonal (`MAE 1.385, RMSE 1.632, R2 0.624`), RF Seasonal (`MAE 1.510, RMSE 1.931, R2 0.473`), Mean Baseline (`MAE 5.323, RMSE 6.078, R2 -4.219`).
- **Expanded pilot dataset:** `data/real_world_training_data_expanded_pilot.csv` (279 observations, 4 cities, 16 neighbourhoods, 113 scenes, Dec 2023–Dec 2026; no July–September observations).

## Completed in This Session
- Audited routes, app factory, ML pipelines, dataset audit, and `docs/DEPLOYMENT.md`.
- Replaced `app/routes.py` `print(...)` calls with `current_app.logger` and `has_app_context()` guards.

## Pending / Optional Follow-Ups
- Push `0891184` to `origin/development/stability-audit`.
- Decide whether to keep or archive root smoke scripts (`test_*.py`, `visualize_ndvi.py`, `college_road_ndvi.*`).
- Complete post-deployment checks from `docs/DEPLOYMENT.md` before any public demo claims.
