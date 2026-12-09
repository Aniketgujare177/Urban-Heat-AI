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
