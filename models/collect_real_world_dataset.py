"""Collect date-aligned environmental observations for ML experiments.

Run from the repository root:
    python -m models.collect_real_world_dataset --city Nashik \
        --area "College Road" --years 1
"""

import argparse
from datetime import datetime
from pathlib import Path

from app.services.network_retry import is_transient_network_error

from app.routes import CITY_DATA
from app.services.historical_weather_service import (
    get_historical_weather_at_time,
)
from app.services.satellite_service import (
    analyze_built_up_coverage,
    analyze_land_surface_temperature_history,
    analyze_vegetation,
)
from app.services.training_dataset_service import (
    append_real_world_training_records,
    build_real_world_training_record,
    load_existing_landsat_scene_keys,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "real_world_training_data.csv"
)


def collect_area_records(
    city,
    area_name,
    years=1,
    output_path=DEFAULT_OUTPUT_PATH,
    skip_existing=True,
    on_record=None,
):
    """Collect new aligned records for one configured neighbourhood.

    Existing city/area/Landsat-scene keys are skipped before weather and
    Sentinel requests. When supplied, on_record is called after each complete
    record is built, allowing callers to checkpoint it immediately.
    """
    if city not in CITY_DATA:
        raise ValueError(f"Unsupported city: {city}")

    area = next(
        (
            item for item in CITY_DATA[city]["locations"]
            if item["name"] == area_name
        ),
        None,
    )
    if area is None:
        available = ", ".join(
            item["name"] for item in CITY_DATA[city]["locations"]
        )
        raise ValueError(
            f"Unknown area {area_name!r} in {city}. Available areas: {available}"
        )

    latitude = area["lat"]
    longitude = area["lon"]
    existing_scene_keys = (
        load_existing_landsat_scene_keys(output_path)
        if skip_existing else set()
    )

    print(f"\nCollecting historical observations: {city} / {area_name}")
    print(f"Coordinates: {latitude}, {longitude}")
    print(f"Historical period: {years} year(s)")
    if skip_existing:
        area_existing_count = sum(
            1 for key in existing_scene_keys
            if key[:2] == (city, area_name)
        )
        print(
            f"Existing completed Landsat scene keys for "
            f"{city} / {area_name}: {area_existing_count}"
        )

    history = dict(analyze_land_surface_temperature_history(
        area_name=area_name,
        latitude=latitude,
        longitude=longitude,
        years=years,
        min_valid_coverage=0.20,
        max_candidates_per_month=2,
    ))

    observations_to_align = []
    existing_records_skipped = 0
    for lst_observation in history["observations"]:
        scene_key = (
            city,
            area_name,
            str(lst_observation["scene_id"]),
        )
        if scene_key in existing_scene_keys:
            existing_records_skipped += 1
            print(
                f"Already in dataset; skipping weather/Sentinel alignment: "
                f"{lst_observation['scene_id']}"
            )
            continue
        observations_to_align.append(lst_observation)

    history["existing_records_skipped"] = existing_records_skipped
    history["new_observations_pending"] = len(observations_to_align)

    if not observations_to_align:
        print(
            f"No new Landsat scenes to align for {city} / {area_name}. "
            f"Already present: {existing_records_skipped}."
        )
        return [], history, []

    # Fetch the static built-up layer only when at least one new scene needs
    # alignment. Fully collected neighbourhoods make no WorldCover request.
    built_up = analyze_built_up_coverage(
        area_name=area_name,
        latitude=latitude,
        longitude=longitude,
    )

    records = []
    skipped = []

    for index, lst_observation in enumerate(
        observations_to_align, start=1
    ):
        observation_time = lst_observation["observation_date"]
        month = lst_observation["month"]

        print(
            f"[{index}/{len(observations_to_align)}] "
            f"Aligning {month} ({observation_time})..."
        )

        try:
            weather = get_historical_weather_at_time(
                latitude,
                longitude,
                observation_time,
            )
            vegetation = analyze_vegetation(
                area_name=area_name,
                latitude=latitude,
                longitude=longitude,
                observation_datetime=observation_time,
            )
            record = build_real_world_training_record(
                city=city,
                area_name=area_name,
                latitude=latitude,
                longitude=longitude,
                lst_observation=lst_observation,
                weather_observation=weather,
                vegetation_observation=vegetation,
                built_up_observation=built_up,
            )
        except Exception as exc:
            skipped.append((month, str(exc)))
            print(f"  Skipped {month}: {exc}")
            if is_transient_network_error(exc):
                history["network_interrupted"] = True
                print(
                    "  Network interruption detected. Preserving records "
                    "already checkpointed for this neighbourhood and pausing."
                )
                break
            continue

        # Keep persistence outside the alignment handler. A local write
        # failure must not be mistaken for an upstream data-quality skip.
        records.append(record)
        if on_record is not None:
            on_record(record)
        existing_scene_keys.add(
            (city, area_name, str(record["landsat_scene_id"]))
        )

        sentinel_offset_days = abs(
            (
                datetime.fromisoformat(record["sentinel_satellite_date"])
                - datetime.fromisoformat(record["observation_datetime"])
            ).total_seconds()
        ) / 86400
        print(
            f"  Added: LST={record['target_lst_c']:.2f} °C, "
            f"weather offset={record['weather_time_difference_minutes']:.1f} min, "
            f"Sentinel offset={sentinel_offset_days:.1f} days"
        )

    return records, history, skipped


def collect_all_areas(
    years=1,
    output_path=DEFAULT_OUTPUT_PATH,
    city_filter=None,
    skip_areas=None,
    refresh_existing_scenes=False,
):
    """Collect configured neighbourhoods with CSV-based resume and checkpoints.

    Existing scene keys are skipped by default. Each newly completed aligned
    observation is upserted immediately, so a later interruption does not
    discard earlier observations from the same neighbourhood.
    """
    if city_filter is not None and city_filter not in CITY_DATA:
        raise ValueError(f"Unsupported city: {city_filter}")

    cities = [city_filter] if city_filter else sorted(CITY_DATA)
    skip_set = set()
    for item in skip_areas or []:
        if ":" not in item:
            raise ValueError(
                f"Invalid --skip-area value {item!r}; use CITY:AREA."
            )
        skip_city, skip_area = item.split(":", 1)
        if (
            skip_city not in CITY_DATA
            or skip_area not in {
                location["name"] for location in CITY_DATA[skip_city]["locations"]
            }
        ):
            raise ValueError(
                f"Unknown area in --skip-area value {item!r}."
            )
        if city_filter and skip_city != city_filter:
            raise ValueError(
                f"Skipped area {item!r} is outside selected city {city_filter}."
            )
        skip_set.add((skip_city, skip_area))

    summary = {
        "total_areas": 0,
        "skipped_by_request": [],
        "areas_with_records": [],
        "areas_up_to_date": [],
        "areas_without_records": [],
        "failed_areas": [],
        "records_collected": 0,
        "existing_records_skipped": 0,
        "cached_history_months_reused": 0,
        "pending_history_months": 0,
        "interrupted_month": None,
        "landsat_months_found": 0,
        "alignment_skips": 0,
        "dataset_rows": None,
        "network_interrupted": False,
        "interrupted_area": None,
        "refresh_existing_scenes": refresh_existing_scenes,
        "output_path": str(output_path),
    }

    for city in cities:
        for area in CITY_DATA[city]["locations"]:
            area_name = area["name"]
            label = f"{city} / {area_name}"
            if (city, area_name) in skip_set:
                summary["skipped_by_request"].append(label)
                print(f"Skipping neighbourhood by request: {label}")
                continue
            summary["total_areas"] += 1
            print("\n" + "=" * 68)
            print(f"BATCH COLLECTION: {label}")
            print("=" * 68)

            def checkpoint_record(record):
                # Persist one observation immediately after all validation
                # and temporal-alignment checks have succeeded.
                result = append_real_world_training_records(
                    [record],
                    output_path,
                )
                summary["records_collected"] += 1
                summary["dataset_rows"] = result["records_written"]

            try:
                records, history, skipped = collect_area_records(
                    city,
                    area_name,
                    years=years,
                    output_path=output_path,
                    skip_existing=not refresh_existing_scenes,
                    on_record=checkpoint_record,
                )
                summary["landsat_months_found"] += history.get(
                    "months_with_data", 0
                )
                summary["alignment_skips"] += len(skipped)
                summary["existing_records_skipped"] += history.get(
                    "existing_records_skipped", 0
                )
                summary["cached_history_months_reused"] += history.get(
                    "cached_months_reused", 0
                )
                summary["pending_history_months"] += len(
                    history.get("pending_months", [])
                )
                if history.get("interrupted_month"):
                    summary["interrupted_month"] = history["interrupted_month"]

                if not records:
                    if history.get("network_interrupted"):
                        summary["network_interrupted"] = True
                        summary["interrupted_area"] = label
                        print(
                            "Network interruption detected before any new "
                            "complete records were available. Pausing the batch."
                        )
                        break

                    selected_observations = history.get("observations", [])
                    existing_skipped = history.get(
                        "existing_records_skipped", 0
                    )
                    if (
                        selected_observations
                        and existing_skipped == len(selected_observations)
                    ):
                        summary["areas_up_to_date"].append(label)
                        print(
                            "Neighbourhood is already up to date: every "
                            "selected Landsat scene is present in the CSV."
                        )
                        continue

                    summary["areas_without_records"].append(label)
                    print("No new complete aligned records for this neighbourhood.")
                    continue

                summary["areas_with_records"].append(label)
                print(
                    f"Checkpointed {len(records)} records for {label}. "
                    f"Dataset now contains {summary['dataset_rows']} rows."
                )
                if history.get("network_interrupted"):
                    summary["network_interrupted"] = True
                    summary["interrupted_area"] = label
                    print(
                        "Partial records were checkpointed. Pausing the batch "
                        "because the network became unavailable."
                    )
                    break
            except Exception as exc:
                summary["failed_areas"].append((label, str(exc)))
                print(f"FAILED {label}: {exc}")
                if is_transient_network_error(exc):
                    summary["network_interrupted"] = True
                    summary["interrupted_area"] = label
                    print(
                        "Network failure persisted after retries. "
                        "Pausing instead of retrying every remaining area."
                    )
                    break
                print("Continuing with the next neighbourhood...")

        if summary["network_interrupted"]:
            break

    return summary


def print_batch_summary(summary, years):
    print("\n" + "=" * 68)
    print("BATCH COLLECTION SUMMARY")
    print("=" * 68)
    print(f"Historical period per area: {years} year(s)")
    print(f"Neighbourhoods attempted: {summary['total_areas']}")
    print(f"Skipped by request: {len(summary['skipped_by_request'])}")
    print(f"Neighbourhoods with new records: {len(summary['areas_with_records'])}")
    print(f"Neighbourhoods already up to date: {len(summary['areas_up_to_date'])}")
    print(f"Neighbourhoods without new records: {len(summary['areas_without_records'])}")
    print(f"Failed neighbourhoods: {len(summary['failed_areas'])}")
    print(f"Network interrupted: {summary['network_interrupted']}")
    if summary["interrupted_area"]:
        print(f"Paused at: {summary['interrupted_area']}")
    print(f"Complete aligned records checkpointed: {summary['records_collected']}")
    print(f"Existing scene alignments skipped: {summary['existing_records_skipped']}")
    print(f"Cached Landsat history months reused: {summary['cached_history_months_reused']}")
    print(f"Pending Landsat history months: {summary['pending_history_months']}")
    if summary["interrupted_month"]:
        print(f"Interrupted Landsat month: {summary['interrupted_month']}")
    print(f"Landsat months with data: {summary['landsat_months_found']}")
    print(f"Skipped weather/vegetation alignments: {summary['alignment_skips']}")
    if summary["refresh_existing_scenes"]:
        print("Existing scenes were reprocessed by explicit request.")
    if summary["dataset_rows"] is not None:
        print(f"Dataset rows after upsert: {summary['dataset_rows']}")
    print(f"CSV: {summary['output_path']}")

    if summary["areas_up_to_date"]:
        print("\nAlready up-to-date neighbourhoods:")
        for label in summary["areas_up_to_date"]:
            print(f"  - {label}")
    if summary["skipped_by_request"]:
        print("\nSkipped by request:")
        for label in summary["skipped_by_request"]:
            print(f"  - {label}")
    if summary["areas_without_records"]:
        print("\nNo-new-record neighbourhoods:")
        for label in summary["areas_without_records"]:
            print(f"  - {label}")
    if summary["failed_areas"]:
        print("\nFailed neighbourhoods:")
        for label, reason in summary["failed_areas"]:
            print(f"  - {label}: {reason}")

    print(
        "\nThis CSV is an experimental LST regression dataset, "
        "not a validated heat-risk training set."
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect real satellite and historical weather observations "
            "for an experimental LST regression dataset."
        )
    )
    collection_mode = parser.add_mutually_exclusive_group(required=True)
    collection_mode.add_argument(
        "--area",
        help="Collect one exact neighbourhood from the selected city.",
    )
    collection_mode.add_argument(
        "--all-areas",
        action="store_true",
        help="Collect every configured neighbourhood sequentially.",
    )
    parser.add_argument(
        "--city",
        choices=sorted(CITY_DATA),
        default=None,
        help=(
            "City for --area, or optional city filter for --all-areas. "
            "Without --city, --area defaults to Nashik and --all-areas "
            "collects every configured city."
        ),
    )
    parser.add_argument(
        "--skip-area",
        action="append",
        default=[],
        metavar="CITY:AREA",
        help=(
            "Skip a neighbourhood by request. May be supplied more than "
            "once with --all-areas."
        ),
    )
    parser.add_argument(
        "--refresh-existing-scenes",
        action="store_true",
        help=(
            "Re-run weather and Sentinel alignment for scene keys already "
            "in the output CSV instead of skipping them."
        ),
    )
    parser.add_argument(
        "--years",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Historical Landsat period in years (default: 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV output path (default: data/real_world_training_data.csv).",
    )
    args = parser.parse_args()

    if args.all_areas:
        try:
            summary = collect_all_areas(
                years=args.years,
                output_path=args.output,
                city_filter=args.city,
                skip_areas=args.skip_area,
                refresh_existing_scenes=args.refresh_existing_scenes,
            )
        except Exception as exc:
            parser.exit(1, f"Batch collection failed: {exc}\n")

        print_batch_summary(summary, args.years)
        if summary["network_interrupted"]:
            parser.exit(
                2,
                "Batch paused after a transient network failure. "
                "Every completed Landsat month and aligned observation was "
                "checkpointed; restore connectivity and rerun the same "
                "command. Unchanged history months and existing scene keys "
                "will be reused automatically.\n",
            )
        if (
            not summary["areas_with_records"]
            and not summary["areas_up_to_date"]
        ):
            parser.exit(1, "No neighbourhood produced complete aligned records.\n")
        if summary["failed_areas"]:
            parser.exit(
                2,
                "Batch completed with failures. Completed observations were "
                "checkpointed; rerun the same command to retry remaining work.\n",
            )
        return

    city = args.city or "Nashik"
    checkpoint_result = {}

    def checkpoint_record(record):
        result = append_real_world_training_records(
            [record],
            args.output,
        )
        checkpoint_result.update(result)

    try:
        records, history, skipped = collect_area_records(
            city,
            args.area,
            years=args.years,
            output_path=args.output,
            skip_existing=not args.refresh_existing_scenes,
            on_record=checkpoint_record,
        )
        existing_rows = len(load_existing_landsat_scene_keys(args.output))
        if (
            not records
            and not history.get("existing_records_skipped")
            and not history.get("network_interrupted")
        ):
            raise RuntimeError(
                "No complete aligned records were collected. "
                "No dataset file was changed."
            )
    except Exception as exc:
        parser.exit(1, f"Collection failed: {exc}\n")

    print("\nCollection summary")
    print("------------------")
    print(f"Landsat monthly observations: {history['months_with_data']}")
    print(f"Complete aligned records checkpointed: {len(records)}")
    print(f"Existing scene alignments skipped: {history.get('existing_records_skipped', 0)}")
    print(f"Cached Landsat history months reused: {history.get('cached_months_reused', 0)}")
    print(f"Pending Landsat history months: {len(history.get('pending_months', []))}")
    print(f"Skipped observations: {len(skipped)}")
    print(
        "Dataset rows after upsert: "
        f"{checkpoint_result.get('records_written', existing_rows)}"
    )
    print(f"CSV: {args.output}")
    print(
        "\nThis CSV is an experimental LST regression dataset. "
        "It is not yet a validated heat-risk training set."
    )
    if history.get("network_interrupted"):
        parser.exit(
            2,
            "Landsat history scan paused after a temporary network/service "
            f"failure in {history.get('interrupted_month')}. Completed months "
            "were checkpointed and any aligned observations were saved. "
            "Rerun the same command; unchanged completed months will be reused.\n",
        )


if __name__ == "__main__":
    main()
