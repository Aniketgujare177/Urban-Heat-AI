from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.services.satellite_service import (
    _landsat_lst_valid_mask,
    _landsat_st_to_celsius,
    _select_best_landsat_scene,
)


def test_landsat_collection_2_surface_temperature_scaling():
    # USGS example DN 44,947 gives 302.6298 K, or 29.4798 C.
    result = _landsat_st_to_celsius(np.array([44947], dtype=np.uint16))
    assert result[0] == pytest.approx(29.4798, abs=0.001)


def test_landsat_mask_rejects_cloud_water_fill_and_high_uncertainty():
    st_dn = np.array([[44947, 44947, 0, 44947, 44947, 44947]], dtype=np.uint16)
    qa_pixel = np.array(
        [[
            0,          # clear land
            1 << 3,     # cloud
            0,          # fill ST DN
            1 << 7,     # water
            0,          # high ST uncertainty
            0,          # terrain occlusion is carried by QA_RADSAT
        ]],
        dtype=np.uint16,
    )
    st_qa = np.array([[100, 100, 100, 100, 351, 100]], dtype=np.int16)
    qa_radsat = np.array(
        [[0, 0, 0, 0, 0, 1 << 11]],
        dtype=np.uint16,
    )

    valid = _landsat_lst_valid_mask(
        st_dn, qa_pixel, st_qa, qa_radsat=qa_radsat
    )

    assert valid.tolist() == [[True, False, False, False, False, False]]


def test_landsat_uncertainty_threshold_includes_up_to_three_point_five_kelvin():
    st_dn = np.array([[44947, 44947]], dtype=np.uint16)
    qa_pixel = np.zeros((1, 2), dtype=np.uint16)
    st_qa = np.array([[350, 351]], dtype=np.int16)

    valid = _landsat_lst_valid_mask(st_dn, qa_pixel, st_qa)

    assert valid.tolist() == [[True, False]]


def test_landsat_quality_arrays_must_have_matching_shapes():
    with pytest.raises(ValueError, match="matching shapes"):
        _landsat_lst_valid_mask(
            np.ones((2, 2), dtype=np.uint16),
            np.zeros((2, 2), dtype=np.uint16),
            np.zeros((1, 2), dtype=np.int16),
            np.zeros((2, 2), dtype=np.uint16),
        )



def _candidate(scene_id, acquired_at, valid_pixels, total_pixels):
    item = SimpleNamespace(
        id=scene_id,
        datetime=datetime.fromisoformat(acquired_at).replace(
            tzinfo=timezone.utc
        ),
    )
    result = {
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels,
    }
    return item, result


def test_landsat_scene_selection_prefers_highest_valid_pixel_coverage():
    newest_but_sparse = _candidate(
        "LC08_NEWEST", "2026-11-16T05:00:00", 52, 1295
    )
    older_full_coverage = _candidate(
        "LC09_BEST", "2026-11-08T05:00:00", 1295, 1295
    )
    older_partial = _candidate(
        "LC08_PARTIAL", "2026-10-31T05:00:00", 1011, 1295
    )

    selected = _select_best_landsat_scene(
        [newest_but_sparse, older_full_coverage, older_partial]
    )

    assert selected[0].id == "LC09_BEST"
    assert selected[1]["valid_pixels"] == 1295


def test_landsat_scene_selection_prefers_newest_when_coverage_ties():
    older_full_coverage = _candidate(
        "LC08_OLDER", "2026-11-08T05:00:00", 1295, 1295
    )
    newer_full_coverage = _candidate(
        "LC09_NEWER", "2026-11-16T05:00:00", 1295, 1295
    )

    selected = _select_best_landsat_scene(
        [older_full_coverage, newer_full_coverage]
    )

    assert selected[0].id == "LC09_NEWER"


def test_landsat_scene_selection_requires_at_least_one_candidate():
    with pytest.raises(ValueError, match="At least one usable"):
        _select_best_landsat_scene([])



def test_landsat_history_checkpoints_completed_months_and_resumes_after_503(
    monkeypatch,
    tmp_path,
):
    import json

    from app.services import network_retry, satellite_service as service

    def item(scene_id, acquired_at):
        return SimpleNamespace(
            id=scene_id,
            datetime=datetime.fromisoformat(acquired_at).replace(
                tzinfo=timezone.utc
            ),
            assets={
                "lwir11": object(),
                "qa_pixel": object(),
                "qa": object(),
                "qa_radsat": object(),
            },
            properties={"eo:cloud_cover": 5.0},
        )

    scenes = [
        item("LC08_L2SP_147047_20240125_02_T1", "2024-01-25T05:00:00"),
        item("LC09_L2SP_147047_20240110_02_T1", "2024-01-10T05:00:00"),
        item("LC09_L2SP_147047_20240220_02_T1", "2024-02-20T05:00:00"),
    ]
    monkeypatch.setattr(service, "LST_HISTORY_CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        service,
        "_open_stac_catalog",
        lambda: SimpleNamespace(search=lambda **kwargs: object()),
    )
    monkeypatch.setattr(service, "_list_stac_items", lambda search: scenes)
    monkeypatch.setattr(service, "_sign_stac_item", lambda candidate: candidate)

    read_calls = []

    def scene_result(candidate, bbox, area_name):
        read_calls.append(candidate.id)
        if candidate.id == "LC09_L2SP_147047_20240220_02_T1" and len(read_calls) <= 3:
            raise network_retry.TransientNetworkError(
                "HTTP response code: 503"
            )
        count = 8 if candidate.id == "LC09_L2SP_147047_20240110_02_T1" else 5
        return {
            "valid_pixels": count,
            "total_pixels": 10,
            "valid_temperatures": np.full(count, 39.5, dtype="float32"),
        }

    monkeypatch.setattr(service, "_read_landsat_lst_scene", scene_result)

    first = service.analyze_land_surface_temperature_history(
        "Checkpoint Test Area",
        18.5,
        73.8,
        years=3,
        min_valid_coverage=0.20,
        max_candidates_per_month=2,
    )

    assert first["network_interrupted"] is True
    assert first["interrupted_month"] == "2024-02"
    assert first["pending_months"] == ["2024-02"]
    assert [row["month"] for row in first["observations"]] == ["2024-01"]
    assert first["observations"][0]["scene_id"] == "LC09_L2SP_147047_20240110_02_T1"
    assert first["cached_months_reused"] == 0
    assert read_calls == [
        "LC08_L2SP_147047_20240125_02_T1",
        "LC09_L2SP_147047_20240110_02_T1",
        "LC09_L2SP_147047_20240220_02_T1",
    ]

    checkpoint_path = service._landsat_history_checkpoint_path(
        "Checkpoint Test Area",
        18.5,
        73.8,
        3,
        0.20,
        2,
    )
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        saved = json.load(handle)
    assert set(saved["months"]) == {"2024-01"}
    assert saved["months"]["2024-01"]["candidate_scene_ids"] == [
        "LC08_L2SP_147047_20240125_02_T1",
        "LC09_L2SP_147047_20240110_02_T1",
    ]

    read_calls.clear()

    def recovered_scene_result(candidate, bbox, area_name):
        read_calls.append(candidate.id)
        count = 7
        return {
            "valid_pixels": count,
            "total_pixels": 10,
            "valid_temperatures": np.full(count, 41.0, dtype="float32"),
        }

    monkeypatch.setattr(
        service, "_read_landsat_lst_scene", recovered_scene_result
    )

    resumed = service.analyze_land_surface_temperature_history(
        "Checkpoint Test Area",
        18.5,
        73.8,
        years=3,
        min_valid_coverage=0.20,
        max_candidates_per_month=2,
    )

    assert resumed["network_interrupted"] is False
    assert resumed["pending_months"] == []
    assert resumed["cached_months_reused"] == 1
    assert read_calls == ["LC09_L2SP_147047_20240220_02_T1"]
    assert [row["month"] for row in resumed["observations"]] == [
        "2024-01",
        "2024-02",
    ]
    assert resumed["observations"][0]["scene_id"] == "LC09_L2SP_147047_20240110_02_T1"
    assert resumed["observations"][1]["scene_id"] == "LC09_L2SP_147047_20240220_02_T1"


def test_landsat_history_rechecks_month_when_candidate_scene_ids_change(
    monkeypatch,
    tmp_path,
):
    from app.services import satellite_service as service

    def item(scene_id, acquired_at):
        return SimpleNamespace(
            id=scene_id,
            datetime=datetime.fromisoformat(acquired_at).replace(
                tzinfo=timezone.utc
            ),
            assets={
                "lwir11": object(),
                "qa_pixel": object(),
                "qa": object(),
                "qa_radsat": object(),
            },
            properties={"eo:cloud_cover": 5.0},
        )

    catalog_items = [
        item("LC09_L2SP_147047_20240110_02_T1", "2024-01-10T05:00:00"),
    ]
    read_calls = []
    monkeypatch.setattr(service, "LST_HISTORY_CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        service,
        "_open_stac_catalog",
        lambda: SimpleNamespace(search=lambda **kwargs: object()),
    )
    monkeypatch.setattr(
        service, "_list_stac_items", lambda search: list(catalog_items)
    )
    monkeypatch.setattr(service, "_sign_stac_item", lambda candidate: candidate)

    def read_scene(candidate, bbox, area_name):
        read_calls.append(candidate.id)
        return {
            "valid_pixels": 9,
            "total_pixels": 10,
            "valid_temperatures": np.full(9, 40.0, dtype="float32"),
        }

    monkeypatch.setattr(service, "_read_landsat_lst_scene", read_scene)

    first = service.analyze_land_surface_temperature_history(
        "Candidate Change Area",
        18.5,
        73.8,
        years=3,
    )
    assert first["observations"][0]["scene_id"] == "LC09_L2SP_147047_20240110_02_T1"
    assert read_calls == ["LC09_L2SP_147047_20240110_02_T1"]

    catalog_items.append(
        item("LC08_L2SP_147047_20240125_02_T1", "2024-01-25T05:00:00")
    )
    read_calls.clear()

    second = service.analyze_land_surface_temperature_history(
        "Candidate Change Area",
        18.5,
        73.8,
        years=3,
    )

    assert second["cached_months_reused"] == 0
    assert read_calls == ["LC08_L2SP_147047_20240125_02_T1", "LC09_L2SP_147047_20240110_02_T1"]
    assert second["observations"][0]["scene_id"] == "LC08_L2SP_147047_20240125_02_T1"
