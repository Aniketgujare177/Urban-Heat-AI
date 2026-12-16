from pathlib import Path

import pytest

from models import collect_real_world_dataset as collector


def test_collect_all_areas_saves_each_success_and_continues_after_failures(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [
                    {"name": "College Road"},
                    {"name": "Gangapur Road"},
                ]
            },
            "Pune": {
                "locations": [
                    {"name": "Aundh"},
                    {"name": "No Data"},
                ]
            },
        },
    )

    calls = []
    writes = []

    def fake_collect_area_records(
        city, area_name, years, output_path, skip_existing, on_record
    ):
        calls.append((city, area_name, years))
        assert skip_existing is True
        if area_name == "Gangapur Road":
            raise RuntimeError("temporary source failure")
        if area_name == "No Data":
            return [], {"months_with_data": 0, "observations": []}, []
        record = {"area": area_name}
        on_record(record)
        return (
            [record],
            {"months_with_data": 2, "observations": [{"scene_id": "scene-1"}]},
            [("2025-07", "weather unavailable")],
        )

    def fake_append(records, output_path):
        writes.append((records, Path(output_path)))
        return {"records_written": len(writes) * 10}

    monkeypatch.setattr(
        collector, "collect_area_records", fake_collect_area_records
    )
    monkeypatch.setattr(
        collector, "append_real_world_training_records", fake_append
    )

    output_path = tmp_path / "pilot.csv"
    summary = collector.collect_all_areas(
        years=3,
        output_path=output_path,
    )

    assert calls == [
        ("Nashik", "College Road", 3),
        ("Nashik", "Gangapur Road", 3),
        ("Pune", "Aundh", 3),
        ("Pune", "No Data", 3),
    ]
    assert len(writes) == 2
    assert all(path == output_path for _, path in writes)
    assert summary["total_areas"] == 4
    assert len(summary["areas_with_records"]) == 2
    assert summary["areas_up_to_date"] == []
    assert summary["areas_without_records"] == ["Pune / No Data"]
    assert summary["failed_areas"] == [
        ("Nashik / Gangapur Road", "temporary source failure")
    ]
    assert summary["records_collected"] == 2
    assert summary["landsat_months_found"] == 4
    assert summary["alignment_skips"] == 2
    assert summary["dataset_rows"] == 20
    assert summary["output_path"] == str(output_path)


def test_collect_all_areas_can_be_limited_to_one_city(monkeypatch, tmp_path):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {"locations": [{"name": "College Road"}]},
            "Pune": {"locations": [{"name": "Aundh"}]},
        },
    )

    calls = []

    def fake_collect_area_records(
        city, area_name, years, output_path, skip_existing, on_record
    ):
        calls.append((city, area_name, years))
        record = {"area": area_name}
        on_record(record)
        return [record], {"months_with_data": 1, "observations": []}, []

    monkeypatch.setattr(
        collector, "collect_area_records", fake_collect_area_records
    )
    monkeypatch.setattr(
        collector,
        "append_real_world_training_records",
        lambda records, output_path: {"records_written": 1},
    )

    summary = collector.collect_all_areas(
        years=2,
        output_path=tmp_path / "pune.csv",
        city_filter="Pune",
    )

    assert calls == [("Pune", "Aundh", 2)]
    assert summary["total_areas"] == 1
    assert summary["areas_with_records"] == ["Pune / Aundh"]


def test_collect_all_areas_rejects_unknown_city(monkeypatch, tmp_path):
    monkeypatch.setattr(collector, "CITY_DATA", {"Nashik": {"locations": []}})

    with pytest.raises(ValueError, match="Unsupported city"):
        collector.collect_all_areas(
            years=1,
            output_path=tmp_path / "pilot.csv",
            city_filter="Unknown",
        )


def test_collect_all_areas_can_skip_a_neighbourhood_by_request(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [
                    {"name": "College Road"},
                    {"name": "Gangapur Road"},
                ]
            }
        },
    )
    calls = []

    def fake_collect_area_records(
        city, area_name, years, output_path, skip_existing, on_record
    ):
        calls.append(area_name)
        record = {"area": area_name}
        on_record(record)
        return [record], {"months_with_data": 1, "observations": []}, []

    monkeypatch.setattr(
        collector, "collect_area_records", fake_collect_area_records
    )
    monkeypatch.setattr(
        collector,
        "append_real_world_training_records",
        lambda records, output_path: {"records_written": len(records)},
    )

    summary = collector.collect_all_areas(
        years=3,
        output_path=tmp_path / "pilot.csv",
        skip_areas=["Nashik:College Road"],
    )

    assert calls == ["Gangapur Road"]
    assert summary["total_areas"] == 1
    assert summary["skipped_by_request"] == ["Nashik / College Road"]
    assert summary["areas_with_records"] == ["Nashik / Gangapur Road"]


def test_collect_all_areas_rejects_malformed_skip_area(monkeypatch, tmp_path):
    monkeypatch.setattr(collector, "CITY_DATA", {"Nashik": {"locations": []}})

    with pytest.raises(ValueError, match="use CITY:AREA"):
        collector.collect_all_areas(
            years=1,
            output_path=tmp_path / "pilot.csv",
            skip_areas=["College Road"],
        )


def test_collect_all_areas_pauses_after_partial_records_on_network_interruption(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [
                    {"name": "College Road"},
                    {"name": "Gangapur Road"},
                ]
            }
        },
    )

    calls = []
    writes = []

    def fake_collect_area_records(
        city, area_name, years, output_path, skip_existing, on_record
    ):
        calls.append(area_name)
        record = {"area": area_name}
        on_record(record)
        return (
            [record],
            {
                "months_with_data": 5,
                "observations": [{"scene_id": f"scene-{i}"} for i in range(5)],
                "network_interrupted": True,
            },
            [("2026-05", "temporary DNS failure")],
        )

    def fake_append(records, output_path):
        writes.append(records)
        return {"records_written": 115}

    monkeypatch.setattr(
        collector, "collect_area_records", fake_collect_area_records
    )
    monkeypatch.setattr(
        collector, "append_real_world_training_records", fake_append
    )

    summary = collector.collect_all_areas(
        years=3,
        output_path=tmp_path / "pilot.csv",
    )

    assert calls == ["College Road"]
    assert writes == [[{"area": "College Road"}]]
    assert summary["areas_with_records"] == ["Nashik / College Road"]
    assert summary["network_interrupted"] is True
    assert summary["interrupted_area"] == "Nashik / College Road"
    assert summary["dataset_rows"] == 115


def test_collect_all_areas_stops_after_terminal_network_failure(
    monkeypatch,
    tmp_path,
):
    from app.services.network_retry import TransientNetworkError

    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [
                    {"name": "College Road"},
                    {"name": "Gangapur Road"},
                ]
            }
        },
    )
    calls = []

    def offline_collect(city, area_name, years, **kwargs):
        calls.append(area_name)
        raise TransientNetworkError("temporary DNS outage")

    monkeypatch.setattr(
        collector, "collect_area_records", offline_collect
    )

    summary = collector.collect_all_areas(
        years=3,
        output_path=tmp_path / "pilot.csv",
    )

    assert calls == ["College Road"]
    assert summary["network_interrupted"] is True
    assert summary["interrupted_area"] == "Nashik / College Road"
    assert len(summary["failed_areas"]) == 1


def test_collect_area_records_skips_existing_scenes_before_weather_and_sentinel(
    monkeypatch,
    tmp_path,
    capsys,
):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [
                    {"name": "College Road", "lat": 20.0, "lon": 73.0}
                ]
            }
        },
    )
    monkeypatch.setattr(
        collector,
        "load_existing_landsat_scene_keys",
        lambda path: {
            ("Nashik", "College Road", "ALREADY_SAVED"),
            ("Pune", "Aundh", "UNRELATED_SCENE_1"),
            ("Mumbai", "Dadar", "UNRELATED_SCENE_2"),
        },
    )

    observations = [
        {
            "scene_id": "ALREADY_SAVED",
            "month": "2026-01",
            "observation_date": "2026-01-10T05:00:00+00:00",
        },
        {
            "scene_id": "NEW_SCENE",
            "month": "2026-02",
            "observation_date": "2026-02-10T05:00:00+00:00",
        },
    ]
    monkeypatch.setattr(
        collector,
        "analyze_land_surface_temperature_history",
        lambda **kwargs: {
            "observations": observations,
            "months_with_data": 2,
        },
    )

    calls = {"built_up": 0, "weather": 0, "vegetation": 0}
    monkeypatch.setattr(
        collector,
        "analyze_built_up_coverage",
        lambda **kwargs: calls.__setitem__("built_up", calls["built_up"] + 1)
        or {"built_up_percentage": 50},
    )

    def fake_weather(*args):
        calls["weather"] += 1
        return {"observation_datetime": args[2]}

    def fake_vegetation(**kwargs):
        calls["vegetation"] += 1
        return {"satellite_date": "2026-02-08T05:00:00+00:00"}

    record = {
        "sample_id": "Nashik|College Road|NEW_SCENE",
        "city": "Nashik",
        "area_name": "College Road",
        "landsat_scene_id": "NEW_SCENE",
        "observation_datetime": "2026-02-10T05:00:00+00:00",
        "sentinel_satellite_date": "2026-02-08T05:00:00+00:00",
        "target_lst_c": 38.5,
        "weather_time_difference_minutes": 30.0,
    }
    monkeypatch.setattr(
        collector, "get_historical_weather_at_time", fake_weather
    )
    monkeypatch.setattr(
        collector, "analyze_vegetation", fake_vegetation
    )
    monkeypatch.setattr(
        collector, "build_real_world_training_record", lambda **kwargs: record
    )

    checkpointed = []
    records, history, skipped = collector.collect_area_records(
        "Nashik",
        "College Road",
        years=3,
        output_path=tmp_path / "pilot.csv",
        on_record=checkpointed.append,
    )

    assert [item["scene_id"] for item in observations] == [
        "ALREADY_SAVED",
        "NEW_SCENE",
    ]
    assert [item["landsat_scene_id"] for item in records] == ["NEW_SCENE"]
    assert checkpointed == records
    assert history["existing_records_skipped"] == 1
    assert history["new_observations_pending"] == 1
    assert calls == {"built_up": 1, "weather": 1, "vegetation": 1}
    assert skipped == []
    assert (
        "Existing completed Landsat scene keys for Nashik / College Road: 1"
        in capsys.readouterr().out
    )


def test_collect_area_records_makes_no_alignment_requests_when_all_scenes_exist(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [
                    {"name": "College Road", "lat": 20.0, "lon": 73.0}
                ]
            }
        },
    )
    scenes = [
        {
            "scene_id": "SAVED_1",
            "month": "2026-01",
            "observation_date": "2026-01-10T05:00:00+00:00",
        },
        {
            "scene_id": "SAVED_2",
            "month": "2026-02",
            "observation_date": "2026-02-10T05:00:00+00:00",
        },
    ]
    monkeypatch.setattr(
        collector,
        "load_existing_landsat_scene_keys",
        lambda path: {
            ("Nashik", "College Road", "SAVED_1"),
            ("Nashik", "College Road", "SAVED_2"),
        },
    )
    monkeypatch.setattr(
        collector,
        "analyze_land_surface_temperature_history",
        lambda **kwargs: {"observations": scenes, "months_with_data": 2},
    )

    def unexpected_call(**kwargs):
        raise AssertionError("No alignment source should be called for saved scenes")

    monkeypatch.setattr(collector, "analyze_built_up_coverage", unexpected_call)
    monkeypatch.setattr(collector, "get_historical_weather_at_time", unexpected_call)
    monkeypatch.setattr(collector, "analyze_vegetation", unexpected_call)

    records, history, skipped = collector.collect_area_records(
        "Nashik",
        "College Road",
        years=3,
        output_path=tmp_path / "pilot.csv",
    )

    assert records == []
    assert skipped == []
    assert history["existing_records_skipped"] == 2
    assert history["new_observations_pending"] == 0


def test_collect_all_areas_reports_neighbourhoods_already_up_to_date(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        collector,
        "CITY_DATA",
        {
            "Nashik": {
                "locations": [{"name": "College Road"}]
            }
        },
    )

    def already_current(
        city, area_name, years, output_path, skip_existing, on_record
    ):
        return [], {
            "months_with_data": 3,
            "observations": [{"scene_id": "s1"}, {"scene_id": "s2"}],
            "existing_records_skipped": 2,
        }, []

    monkeypatch.setattr(
        collector, "collect_area_records", already_current
    )

    summary = collector.collect_all_areas(
        years=3,
        output_path=tmp_path / "pilot.csv",
    )

    assert summary["areas_up_to_date"] == ["Nashik / College Road"]
    assert summary["areas_without_records"] == []
    assert summary["existing_records_skipped"] == 2
    assert summary["records_collected"] == 0
