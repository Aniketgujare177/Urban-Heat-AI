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

    def fake_collect_area_records(city, area_name, years):
        calls.append((city, area_name, years))
        if area_name == "Gangapur Road":
            raise RuntimeError("temporary source failure")
        if area_name == "No Data":
            return [], {"months_with_data": 0}, []
        return (
            [{"area": area_name}],
            {"months_with_data": 2},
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

    def fake_collect_area_records(city, area_name, years):
        calls.append((city, area_name, years))
        return [{"area": area_name}], {"months_with_data": 1}, []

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



def test_collect_all_areas_can_skip_a_previously_collected_neighbourhood(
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

    def fake_collect_area_records(city, area_name, years):
        calls.append(area_name)
        return [{"area": area_name}], {"months_with_data": 1}, []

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

    def fake_collect_area_records(city, area_name, years):
        calls.append(area_name)
        return (
            [{"area": area_name}],
            {"months_with_data": 5, "network_interrupted": True},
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

    def offline_collect(city, area_name, years):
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
