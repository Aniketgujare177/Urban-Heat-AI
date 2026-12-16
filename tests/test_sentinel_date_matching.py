from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.services.satellite_service import (
    _parse_vegetation_target_datetime,
    _rank_sentinel_items_by_time,
)


def _item(scene_id, acquired_at, cloud_cover):
    return SimpleNamespace(
        id=scene_id,
        datetime=acquired_at,
        properties={"eo:cloud_cover": cloud_cover},
    )


def test_vegetation_target_datetime_parses_utc_timestamp():
    result = _parse_vegetation_target_datetime("2026-11-08T05:40:00Z")

    assert result == datetime(2026, 11, 8, 5, 40, tzinfo=timezone.utc)


def test_vegetation_target_datetime_requires_timezone_offset():
    with pytest.raises(ValueError, match="timezone offset"):
        _parse_vegetation_target_datetime("2026-11-08T05:40:00")


def test_sentinel_scene_ranking_prefers_nearest_date_before_cloud_cover():
    target = datetime(2026, 11, 8, 5, 0, tzinfo=timezone.utc)
    clearest_but_far = _item(
        "S2_CLEAR_FAR",
        datetime(2026, 11, 2, 5, 0, tzinfo=timezone.utc),
        1.0,
    )
    nearest_but_cloudier = _item(
        "S2_NEAREST",
        datetime(2026, 11, 6, 5, 0, tzinfo=timezone.utc),
        12.0,
    )
    equally_near_clearer = _item(
        "S2_NEAREST_CLEARER",
        datetime(2026, 11, 7, 5, 0, tzinfo=timezone.utc),
        4.0,
    )

    ranked = _rank_sentinel_items_by_time(
        [clearest_but_far, equally_near_clearer, nearest_but_cloudier],
        target,
    )

    assert [item.id for item in ranked] == [
        "S2_NEAREST_CLEARER",
        "S2_NEAREST",
        "S2_CLEAR_FAR",
    ]


def test_sentinel_scene_ranking_uses_only_scenes_before_target_within_15_days():
    target = datetime(2026, 11, 8, 5, 0, tzinfo=timezone.utc)
    inside_window = _item(
        "S2_IN",
        datetime(2026, 11, 3, 5, 0, tzinfo=timezone.utc),
        8.0,
    )
    outside_window = _item(
        "S2_OUT",
        datetime(2026, 10, 23, 4, 59, tzinfo=timezone.utc),
        0.1,
    )

    ranked = _rank_sentinel_items_by_time(
        [outside_window, inside_window],
        target,
    )

    assert [item.id for item in ranked] == ["S2_IN"]


def test_sentinel_scene_ranking_uses_cloud_cover_as_a_tie_breaker():
    target = datetime(2026, 11, 8, 10, 0, tzinfo=timezone.utc)
    clear = _item(
        "S2_CLEAR",
        datetime(2026, 11, 8, 10, 0, tzinfo=timezone.utc),
        2.0,
    )
    cloudy = _item(
        "S2_CLOUDY",
        datetime(2026, 11, 8, 10, 0, tzinfo=timezone.utc),
        15.0,
    )

    ranked = _rank_sentinel_items_by_time([cloudy, clear], target)

    assert [item.id for item in ranked] == ["S2_CLEAR", "S2_CLOUDY"]


def test_historical_vegetation_analysis_uses_past_scene_and_returns_scene_id(
    monkeypatch,
    tmp_path,
):
    import numpy as np

    from app.services import satellite_service as service

    target = datetime(2026, 11, 8, 5, 0, tzinfo=timezone.utc)
    far_clear = _item(
        "S2_FAR_CLEAR",
        datetime(2026, 11, 2, 5, 0, tzinfo=timezone.utc),
        1.0,
    )
    nearest = _item(
        "S2_NEAREST",
        datetime(2026, 11, 7, 5, 0, tzinfo=timezone.utc),
        8.0,
    )
    future_clear = _item(
        "S2_FUTURE_CLEAR",
        datetime(2026, 11, 9, 5, 0, tzinfo=timezone.utc),
        0.1,
    )
    for item in (far_clear, nearest, future_clear):
        item.assets = {
            "B04": SimpleNamespace(href="red"),
            "B08": SimpleNamespace(href="nir"),
            "SCL": SimpleNamespace(href="scl"),
        }

    class FakeSearch:
        def items(self):
            return [far_clear, future_clear, nearest]

    class FakeCatalog:
        def search(self, **kwargs):
            captured["search"] = kwargs
            return FakeSearch()

    class FakeWindow:
        width = 2
        height = 2

        def round_offsets(self):
            return self

        def round_lengths(self):
            return self

        def intersection(self, other):
            return self

    class FakeDataset:
        width = 2
        height = 2
        crs = "EPSG:32643"
        transform = "source-transform"

        def __init__(self, values):
            self.values = values

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, band, window=None):
            return self.values

        def window_transform(self, window):
            return "local-transform"

    class FakeVRT:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, band):
            return np.full((2, 2), 4, dtype="uint8")

    captured = {}

    def fake_raster_open(path, *args, **kwargs):
        values = {
            "red": np.full((2, 2), 1, dtype="uint16"),
            "nir": np.full((2, 2), 2, dtype="uint16"),
            "scl": np.full((2, 2), 4, dtype="uint8"),
        }[path]
        return FakeDataset(values)

    monkeypatch.setattr(service.Client, "open", lambda *args, **kwargs: FakeCatalog())
    monkeypatch.setattr(
        service.planetary_computer,
        "sign_inplace",
        lambda item: captured.setdefault("selected", item),
    )
    monkeypatch.setattr(service.rasterio, "open", fake_raster_open)
    monkeypatch.setattr(
        service,
        "from_bounds",
        lambda *args, **kwargs: FakeWindow(),
    )
    monkeypatch.setattr(
        service,
        "Window",
        lambda *args, **kwargs: FakeWindow(),
    )
    monkeypatch.setattr(
        service,
        "transform_bounds",
        lambda *args, **kwargs: (0, 0, 1, 1),
    )
    monkeypatch.setattr(service, "WarpedVRT", FakeVRT)
    monkeypatch.setattr(service, "IMAGE_DIR", tmp_path)

    result = service.analyze_vegetation(
        "Test Area",
        20.0,
        73.0,
        observation_datetime=target.isoformat(),
    )

    assert captured["selected"].id == "S2_NEAREST"
    assert captured["search"]["datetime"] == (
        "2026-10-24/2026-11-08"
    )
    assert result["scene_id"] == "S2_NEAREST"
    assert result["satellite_date"] == "2026-11-07T05:00:00+00:00"
