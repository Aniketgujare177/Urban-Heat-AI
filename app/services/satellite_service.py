
import re
import json
import hashlib
import numpy as np
import rasterio
import planetary_computer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from functools import lru_cache
from datetime import datetime, timedelta, timezone

from pystac_client import Client
from rasterio.windows import from_bounds, Window
from rasterio.warp import transform_bounds
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling

from app.services.network_retry import (
    is_transient_network_error,
    retry_transient_network,
)


CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = PROJECT_ROOT / "app" / "static" / "images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


LST_HISTORY_CACHE_DIR = PROJECT_ROOT / "data" / ".cache" / "landsat_history"
LST_HISTORY_CACHE_SCHEMA_VERSION = 1


def _landsat_history_checkpoint_path(
    area_name,
    latitude,
    longitude,
    years,
    min_valid_coverage,
    max_candidates_per_month,
):
    """Return a stable local checkpoint path for one history query."""
    query = {
        "schema_version": LST_HISTORY_CACHE_SCHEMA_VERSION,
        "area_name": str(area_name),
        "latitude": round(float(latitude), 6),
        "longitude": round(float(longitude), 6),
        "years": int(years),
        "min_valid_coverage": float(min_valid_coverage),
        "max_candidates_per_month": int(max_candidates_per_month),
        "max_st_uncertainty_k": LANDSAT_MAX_ST_UNCERTAINTY_K,
    }
    fingerprint = hashlib.sha256(
        json.dumps(query, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    slug = re.sub(r"[^a-z0-9]+", "_", str(area_name).lower()).strip("_")
    return LST_HISTORY_CACHE_DIR / f"{slug}_{fingerprint}.json"


def _load_landsat_history_checkpoint(cache_path):
    """Load a monthly checkpoint, treating missing/corrupt cache as empty."""
    if not cache_path.exists():
        return {"schema_version": LST_HISTORY_CACHE_SCHEMA_VERSION, "months": {}}
    try:
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != LST_HISTORY_CACHE_SCHEMA_VERSION
            or not isinstance(payload.get("months"), dict)
        ):
            raise ValueError("Unsupported Landsat history checkpoint schema.")
        return payload
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(
            f"Could not use Landsat history checkpoint {cache_path}: {exc}. "
            "Rebuilding monthly selections."
        )
        return {"schema_version": LST_HISTORY_CACHE_SCHEMA_VERSION, "months": {}}


def _save_landsat_history_checkpoint(cache_path, payload):
    """Atomically persist completed monthly selections as JSON."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        temporary_path.replace(cache_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def _open_stac_catalog():
    """Open the STAC catalog with bounded retries for temporary network loss."""
    return Client.open(CATALOG_URL)


@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def _list_stac_items(search):
    """Load STAC search results with bounded retries."""
    return list(search.items())


@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def _sign_stac_item(item):
    """Sign asset URLs, retrying transient Planetary Computer failures."""
    return planetary_computer.sign_inplace(item)


def _parse_vegetation_target_datetime(value):
    """Parse an ISO timestamp and require an explicit timezone offset."""
    if isinstance(value, datetime):
        target = value
    elif isinstance(value, str):
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            target = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                "Vegetation target time must be a valid ISO-8601 timestamp."
            ) from exc
    else:
        raise TypeError(
            "Vegetation target time must be a datetime or ISO-8601 string."
        )

    if target.tzinfo is None or target.utcoffset() is None:
        raise ValueError(
            "Vegetation target time must include a timezone offset."
        )

    return target.astimezone(timezone.utc)


def _rank_sentinel_items_by_time(items, target_datetime):
    """Rank scenes from the 15 days before the target, closest first."""
    ranked = []
    for item in items:
        if item.datetime is None:
            continue

        time_difference = target_datetime - item.datetime
        if time_difference < timedelta(0) or time_difference > timedelta(days=15):
            continue

        cloud_cover = item.properties.get("eo:cloud_cover")
        try:
            cloud_cover = float(cloud_cover)
        except (TypeError, ValueError):
            cloud_cover = 100.0

        ranked.append((
            time_difference.total_seconds(),
            cloud_cover,
            item.id,
            item,
        ))

    ranked.sort(key=lambda entry: entry[:3])
    return [entry[3] for entry in ranked]


@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def _read_sentinel_bands(item, bbox):
    """Read the Sentinel-2 red, NIR and classification bands with retries."""
    with rasterio.open(item.assets["B04"].href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = (
            from_bounds(*bounds, transform=src.transform)
            .round_offsets()
            .round_lengths()
        )
        window = window.intersection(Window(0, 0, src.width, src.height))
        if window.width <= 0 or window.height <= 0:
            raise RuntimeError("Sentinel-2 scene does not overlap the analysis area.")
        red = src.read(1, window=window).astype("float32")
        local_transform = src.window_transform(window)
        local_crs = src.crs

    with rasterio.open(item.assets["B08"].href) as src:
        nir = src.read(1, window=window).astype("float32")

    if red.shape != nir.shape:
        raise RuntimeError("Satellite band dimensions do not match.")

    with rasterio.open(item.assets["SCL"].href) as src:
        with WarpedVRT(
            src,
            crs=local_crs,
            transform=local_transform,
            width=red.shape[1],
            height=red.shape[0],
            resampling=Resampling.nearest,
        ) as vrt:
            scl = vrt.read(1)

    return red, nir, scl


@lru_cache(maxsize=128)
def analyze_vegetation(
    area_name,
    latitude,
    longitude,
    observation_datetime=None
):
    """Estimate vegetation with optional past-only alignment to Landsat.

    With no observation time, search the preceding 90 days and choose the
    clearest scene, preserving the current area-analysis behaviour. When a
    Landsat time is supplied, search only the 15 days before that pass and
    prioritize the closest date, then cloud cover.
    """
    bbox = [
        longitude - 0.005,
        latitude - 0.005,
        longitude + 0.005,
        latitude + 0.005
    ]

    catalog = _open_stac_catalog()

    target_datetime = None
    if observation_datetime is None:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=90)
    else:
        target_datetime = _parse_vegetation_target_datetime(
            observation_datetime
        )
        start = target_datetime - timedelta(days=15)
        end = target_datetime

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start.date()}/{end.date()}",
        query={"eo:cloud_cover": {"lt": 20}},
        max_items=20
    )

    items = _list_stac_items(search)

    if not items:
        raise RuntimeError(
            f"No suitable satellite image found for {area_name} "
            "within the requested date window."
        )

    if target_datetime is None:
        items.sort(
            key=lambda item: item.properties.get("eo:cloud_cover", 100)
        )
    else:
        items = _rank_sentinel_items_by_time(items, target_datetime)
        if not items:
            raise RuntimeError(
                f"No Sentinel-2 scene acquired in the 15 days before "
                f"the Landsat pass was found for {area_name}."
            )

    item = _sign_stac_item(items[0])

    # Read satellite assets as one retryable unit.
    red, nir, scl = _read_sentinel_bands(item, bbox)

    denominator = nir + red

    valid_reflectance = (
        (denominator != 0) &
        (red > 0) &
        (nir > 0) &
        np.isfinite(denominator)
    )

    ndvi = np.full(
        red.shape, np.nan, dtype="float32"
    )

    ndvi[valid_reflectance] = (
        (nir[valid_reflectance] - red[valid_reflectance]) /
        denominator[valid_reflectance]
    )

    # Keep clear land pixels:
    # SCL 4 = Vegetation
    # SCL 5 = Not vegetated
    clear_land = np.isin(scl, [4, 5])

    valid = (
        valid_reflectance &
        clear_land &
        np.isfinite(ndvi)
    )

    if not np.any(valid):
        raise RuntimeError("No valid clear land pixels found.")

    vegetation_pixels = np.sum(
        valid & (ndvi > 0.3)
    )

    total_pixels = np.sum(valid)

    vegetation_percentage = (
        vegetation_pixels / total_pixels
    ) * 100

    mean_ndvi = float(np.mean(ndvi[valid]))

    # Create a safe filename for this neighbourhood
    slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        area_name.lower()
    ).strip("_")

    image_filename = f"ndvi_{slug}.png"
    image_path = IMAGE_DIR / image_filename

    # Generate map image
    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        np.ma.masked_invalid(ndvi),
        cmap="RdYlGn",
        vmin=-1,
        vmax=1
    )

    fig.colorbar(image, ax=ax, label="NDVI")

    ax.set_title(f"{area_name} - Vegetation Map")
    ax.axis("off")

    fig.savefig(
        image_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    return {
        "area_name": area_name,
        "mean_ndvi": round(mean_ndvi, 3),
        "vegetation_percentage": round(
            float(vegetation_percentage), 2
        ),
        "valid_pixels": int(total_pixels),
        "scene_id": item.id,
        "satellite_date": item.datetime.isoformat(),
        "cloud_cover": item.properties.get(
            "eo:cloud_cover"
        ),
        "image": f"images/{image_filename}",
        "source": "Sentinel-2 L2A"
    }



# --------------------------------------------------
# BUILT-UP COVERAGE FROM ESA WORLDCOVER
# --------------------------------------------------

@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def _read_worldcover_map(map_asset_href, bbox, area_name):
    """Read the WorldCover map window with bounded retries."""
    with rasterio.open(map_asset_href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = (
            from_bounds(*bounds, transform=src.transform)
            .round_offsets()
            .round_lengths()
        )
        window = window.intersection(Window(0, 0, src.width, src.height))
        if window.width <= 0 or window.height <= 0:
            raise RuntimeError(
                f"No ESA WorldCover pixels overlap {area_name}."
            )
        return src.read(1, window=window)


@lru_cache(maxsize=64)
def analyze_built_up_coverage(area_name, latitude, longitude):
    """
    Estimate built-up land-cover share in the same neighbourhood window
    used by the Sentinel-2 vegetation analysis.

    ESA WorldCover 2021 v200 is a static reference map, not live imagery.
    Class 50 represents built-up land. The percentage is calculated over
    valid mapped land-cover pixels in the analysis window.
    """

    bbox = [
        longitude - 0.005,
        latitude - 0.005,
        longitude + 0.005,
        latitude + 0.005
    ]

    catalog = _open_stac_catalog()

    search = catalog.search(
        collections=["esa-worldcover"],
        bbox=bbox,
        max_items=100
    )

    items = _list_stac_items(search)

    # The collection contains both 2020 v100 and 2021 v200 products.
    # Use the 2021 v200 product consistently and disclose its map year.
    item = next(
        (
            candidate for candidate in items
            if "2021_v200" in candidate.id
            or candidate.properties.get(
                "esa_worldcover:product_version"
            ) == "2.0.0"
        ),
        None
    )

    if item is None:
        raise RuntimeError(
            f"ESA WorldCover 2021 data was not found for {area_name}."
        )

    item = _sign_stac_item(item)

    map_asset = item.assets.get("map")
    if map_asset is None:
        raise RuntimeError(
            "The ESA WorldCover item does not contain its map asset."
        )

    land_cover = _read_worldcover_map(map_asset.href, bbox, area_name)

    # ESA WorldCover 10 m class values. 0 is nodata.
    valid_classes = [
        10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100
    ]

    valid_pixels_mask = np.isin(land_cover, valid_classes)
    valid_pixels = int(np.count_nonzero(valid_pixels_mask))

    if valid_pixels == 0:
        raise RuntimeError(
            f"No valid ESA WorldCover pixels were found for {area_name}."
        )

    built_up_pixels = int(
        np.count_nonzero(land_cover[valid_pixels_mask] == 50)
    )

    built_up_percentage = (
        built_up_pixels / valid_pixels
    ) * 100

    return {
        "area_name": area_name,
        "built_up_percentage": round(float(built_up_percentage), 2),
        "built_up_pixels": built_up_pixels,
        "valid_pixels": valid_pixels,
        "dataset_year": 2021,
        "product_version": "v200",
        "spatial_resolution_m": 10,
        "source": "ESA WorldCover 2021 v200",
        "class_code": 50,
        "attribution": (
            "© ESA WorldCover project 2021 / Contains modified "
            "Copernicus Sentinel data (2021) processed by ESA "
            "WorldCover consortium"
        )
    }


# --------------------------------------------------
# LAND SURFACE TEMPERATURE FROM LANDSAT COLLECTION 2
# --------------------------------------------------

LANDSAT_ST_SCALE = 0.00341802
LANDSAT_ST_OFFSET_K = 149.0
LANDSAT_ST_QA_SCALE = 0.01

# Project-selected screening threshold, informed by the observed Nashik
# scenes (e.g. 2026-11-08 ST_QA range 2.69-3.31 K). USGS defines ST_QA
# as uncertainty in Kelvin but does not prescribe a universal 3.5 K cutoff.
LANDSAT_MAX_ST_UNCERTAINTY_K = 3.5

# Landsat 8/9 QA_PIXEL bits to reject:
# 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud,
# 4 cloud shadow, 5 snow/ice, 7 water.
LANDSAT_REJECT_QA_PIXEL_MASK = sum(
    1 << bit for bit in (0, 1, 2, 3, 4, 5, 7)
)
LANDSAT_REJECT_QA_RADSAT_MASK = 1 << 11  # Landsat 8/9 terrain occlusion


def _landsat_st_to_celsius(digital_numbers):
    """Convert Landsat Collection 2 ST_B10 DN values to degrees Celsius."""
    digital_numbers = np.asarray(digital_numbers, dtype="float32")
    kelvin = (
        digital_numbers * LANDSAT_ST_SCALE
        + LANDSAT_ST_OFFSET_K
    )
    return kelvin - 273.15


def _landsat_lst_valid_mask(
    st_dn,
    qa_pixel,
    st_qa,
    qa_radsat=None,
    max_uncertainty_k=LANDSAT_MAX_ST_UNCERTAINTY_K
):
    """Return pixels passing fill, cloud, water and ST uncertainty checks."""
    st_dn = np.asarray(st_dn)
    qa_pixel = np.asarray(qa_pixel, dtype="uint16")
    st_qa = np.asarray(st_qa)

    shapes_match = (
        st_dn.shape == qa_pixel.shape == st_qa.shape
        and (qa_radsat is None or st_dn.shape == np.asarray(qa_radsat).shape)
    )
    if not shapes_match:
        raise ValueError("Landsat temperature and QA arrays must have matching shapes.")

    qa_is_clear_land = (
        (qa_pixel & LANDSAT_REJECT_QA_PIXEL_MASK) == 0
    )

    # ST_QA is uncertainty in Kelvin stored at 0.01 K per DN.
    uncertainty_k = st_qa.astype("float32") * LANDSAT_ST_QA_SCALE
    qa_has_valid_uncertainty = (
        (st_qa >= 0) &
        np.isfinite(uncertainty_k) &
        (uncertainty_k <= max_uncertainty_k)
    )

    if qa_radsat is None:
        qa_has_no_terrain_occlusion = np.ones(
            st_dn.shape, dtype=bool
        )
    else:
        qa_radsat = np.asarray(qa_radsat, dtype="uint16")
        qa_has_no_terrain_occlusion = (
            (qa_radsat & LANDSAT_REJECT_QA_RADSAT_MASK) == 0
        )

    return (
        (st_dn > 0) &
        qa_is_clear_land &
        qa_has_valid_uncertainty &
        qa_has_no_terrain_occlusion
    )


@retry_transient_network(max_attempts=4, initial_delay_seconds=2, max_delay_seconds=12)
def _read_landsat_lst_scene(item, bbox, area_name):
    """Read and align ST_B10, QA_PIXEL and ST_QA for one Landsat scene."""
    required_assets = ("lwir11", "qa_pixel", "qa", "qa_radsat")
    missing = [
        key for key in required_assets
        if key not in item.assets
    ]
    if missing:
        raise RuntimeError(
            "Landsat scene is missing required assets: "
            + ", ".join(missing)
        )

    with rasterio.open(item.assets["lwir11"].href) as st_src:
        bounds = transform_bounds(
            "EPSG:4326",
            st_src.crs,
            *bbox
        )

        window = from_bounds(
            *bounds,
            transform=st_src.transform
        ).round_offsets().round_lengths()

        window = window.intersection(
            Window(0, 0, st_src.width, st_src.height)
        )

        if window.width <= 0 or window.height <= 0:
            raise RuntimeError(
                f"No Landsat surface-temperature pixels overlap {area_name}."
            )

        st_dn = st_src.read(1, window=window)
        target_transform = st_src.window_transform(window)
        target_crs = st_src.crs

    aligned_qa = []
    for asset_key in ("qa_pixel", "qa", "qa_radsat"):
        with rasterio.open(item.assets[asset_key].href) as qa_src:
            with WarpedVRT(
                qa_src,
                crs=target_crs,
                transform=target_transform,
                width=st_dn.shape[1],
                height=st_dn.shape[0],
                resampling=Resampling.nearest
            ) as vrt:
                aligned_qa.append(vrt.read(1))

    qa_pixel, st_qa, qa_radsat = aligned_qa

    # Diagnostic breakdown is logged when a scene has no usable pixels.
    # This helps distinguish a genuinely cloudy scene from an overly strict
    # ST uncertainty threshold or an alignment/QA issue.
    st_present = st_dn > 0
    qa_clear_land = (
        (qa_pixel.astype("uint16") & LANDSAT_REJECT_QA_PIXEL_MASK) == 0
    )
    uncertainty_k = st_qa.astype("float32") * LANDSAT_ST_QA_SCALE
    uncertainty_present = (
        (st_qa >= 0) &
        np.isfinite(uncertainty_k)
    )
    uncertainty_within_limit = (
        uncertainty_present &
        (uncertainty_k <= LANDSAT_MAX_ST_UNCERTAINTY_K)
    )
    terrain_clear = (
        (qa_radsat.astype("uint16") & LANDSAT_REJECT_QA_RADSAT_MASK) == 0
    )

    valid = _landsat_lst_valid_mask(
        st_dn,
        qa_pixel,
        st_qa,
        qa_radsat=qa_radsat
    )
    if not np.any(valid):
        uncertainty_samples = uncertainty_k[
            st_present & uncertainty_present
        ]
        if uncertainty_samples.size:
            uncertainty_summary = (
                f"ST_QA_K[min/median/p90/max]="
                f"{np.min(uncertainty_samples):.2f}/"
                f"{np.median(uncertainty_samples):.2f}/"
                f"{np.percentile(uncertainty_samples, 90):.2f}/"
                f"{np.max(uncertainty_samples):.2f}"
            )
        else:
            uncertainty_summary = "ST_QA_K=no valid samples"

        print(
            f"Landsat QA breakdown for {area_name}: "
            f"total={st_dn.size}, "
            f"ST_B10_present={np.count_nonzero(st_present)}, "
            f"clear_land_QA={np.count_nonzero(st_present & qa_clear_land)}, "
            f"ST_QA_present={np.count_nonzero(st_present & uncertainty_present)}, "
            f"ST_QA_within_{LANDSAT_MAX_ST_UNCERTAINTY_K:g}K="
            f"{np.count_nonzero(st_present & uncertainty_within_limit)}, "
            f"terrain_clear={np.count_nonzero(st_present & terrain_clear)}, "
            f"all_filters={np.count_nonzero(valid)}, "
            f"{uncertainty_summary}"
        )
        raise RuntimeError(
            "No Landsat pixels passed the clear-land and uncertainty filters."
        )

    lst_celsius = _landsat_st_to_celsius(st_dn)
    valid_temperatures = lst_celsius[valid]

    return {
        "temperature_array": lst_celsius,
        "valid_mask": valid,
        "valid_temperatures": valid_temperatures,
        "total_pixels": int(st_dn.size),
        "valid_pixels": int(valid_temperatures.size),
    }


def _landsat_scene_rank(candidate):
    """Rank a usable scene by valid-pixel coverage, then by recency."""
    item, scene_result = candidate
    total_pixels = scene_result["total_pixels"]
    valid_pixels = scene_result["valid_pixels"]
    coverage = valid_pixels / total_pixels if total_pixels else 0.0
    acquired_at = item.datetime
    timestamp = (
        acquired_at.timestamp()
        if acquired_at is not None
        else float("-inf")
    )
    return (coverage, valid_pixels, timestamp)


def _select_best_landsat_scene(candidates):
    """
    Select the scene with the highest valid-pixel coverage.
    If coverage ties, prefer more valid pixels, then the newest acquisition.
    """
    if not candidates:
        raise ValueError("At least one usable Landsat scene is required.")
    return max(candidates, key=_landsat_scene_rank)


@lru_cache(maxsize=64)
def analyze_land_surface_temperature(area_name, latitude, longitude):
    """
    Calculate a neighbourhood LST summary from the latest usable
    Landsat 8/9 Collection 2 Level-2 surface-temperature scene.

    The delivered Level-2 grid is 30 m; the TIRS thermal measurement
    is natively 100 m and resampled to that grid. Cloud, cirrus, shadow,
    snow, water, fill, and ST uncertainty > 3.5 K pixels are excluded.
    This is a single-scene daytime surface-temperature observation,
    not current air temperature or a multi-date climatology.
    """

    bbox = [
        longitude - 0.005,
        latitude - 0.005,
        longitude + 0.005,
        latitude + 0.005
    ]

    catalog = _open_stac_catalog()
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=180)

    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=f"{start.date()}/{end.date()}",
        query={"eo:cloud_cover": {"lt": 80}},
        max_items=60
    )

    items = [
        item for item in _list_stac_items(search)
        if item.id.startswith(("LC08_L2SP_", "LC09_L2SP_"))
        and all(key in item.assets for key in (
            "lwir11", "qa_pixel", "qa", "qa_radsat"
        ))
    ]

    items.sort(
        key=lambda item: item.datetime or datetime.min.replace(
            tzinfo=timezone.utc
        ),
        reverse=True
    )

    if not items:
        raise RuntimeError(
            f"No Landsat 8/9 Level-2 surface-temperature scenes were found for {area_name}."
        )

    usable_candidates = []
    scene_errors = []
    scenes_evaluated = 0

    # Search newest-first, but compare coverage across candidates rather
    # than taking the first scene with a few passing pixels.
    for candidate in items[:20]:
        scenes_evaluated += 1
        try:
            signed_item = _sign_stac_item(candidate)
            scene_result = _read_landsat_lst_scene(
                signed_item,
                bbox,
                area_name
            )

            # Require at least three valid product-grid pixels for a summary.
            if scene_result["valid_pixels"] < 3:
                raise RuntimeError(
                    "Fewer than 3 valid 30 m product-grid pixels remain."
                )

            usable_candidates.append((signed_item, scene_result))
            coverage = (
                scene_result["valid_pixels"]
                / scene_result["total_pixels"]
                * 100
            )
            print(
                f"Landsat candidate scored for {area_name} "
                f"({candidate.id}): "
                f"{scene_result['valid_pixels']}/"
                f"{scene_result['total_pixels']} valid pixels "
                f"({coverage:.2f}%)."
            )

            # A 100% coverage scene is the maximum possible. Since the
            # search is newest-first, no unvisited scene can beat it.
            if scene_result["valid_pixels"] == scene_result["total_pixels"]:
                print(
                    f"Landsat scene search reached full coverage for "
                    f"{area_name}; stopping at newest full-coverage scene."
                )
                break

        except Exception as exc:
            if is_transient_network_error(exc):
                raise
            scene_errors.append(str(exc))
            print(
                f"Landsat LST scene skipped for {area_name} "
                f"({candidate.id}): {exc}"
            )

    if not usable_candidates:
        detail = scene_errors[-1] if scene_errors else "No usable scene."
        raise RuntimeError(
            f"No usable Landsat surface-temperature scene was found for "
            f"{area_name}. Last issue: {detail}"
        )

    selected_item, selected_result = _select_best_landsat_scene(
        usable_candidates
    )
    selected_coverage = (
        selected_result["valid_pixels"]
        / selected_result["total_pixels"]
        * 100
    )
    print(
        f"Selected Landsat scene for {area_name}: {selected_item.id} "
        f"with {selected_result['valid_pixels']}/"
        f"{selected_result['total_pixels']} valid pixels "
        f"({selected_coverage:.2f}%), after evaluating "
        f"{scenes_evaluated} scene(s) and comparing "
        f"{len(usable_candidates)} usable candidate(s)."
    )

    values = selected_result["valid_temperatures"]
    mean_lst = float(np.mean(values))
    median_lst = float(np.median(values))
    p90_lst = float(np.percentile(values, 90))

    slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        area_name.lower()
    ).strip("_")

    image_filename = f"lst_{slug}.png"
    image_path = IMAGE_DIR / image_filename

    plot_values = np.where(
        selected_result["valid_mask"],
        selected_result["temperature_array"],
        np.nan
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(plot_values, cmap="inferno")
    fig.colorbar(image, ax=ax, label="Land surface temperature (°C)")
    ax.set_title(f"{area_name} - Landsat Land Surface Temperature")
    ax.axis("off")
    fig.savefig(
        image_path,
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)

    return {
        "area_name": area_name,
        "mean_lst_c": round(mean_lst, 2),
        "median_lst_c": round(median_lst, 2),
        "p90_lst_c": round(p90_lst, 2),
        "valid_pixels": selected_result["valid_pixels"],
        "total_pixels": selected_result["total_pixels"],
        "valid_pixel_percentage": round(
            selected_result["valid_pixels"]
            / selected_result["total_pixels"] * 100,
            2
        ),
        "observation_date": selected_item.datetime.isoformat(),
        "scene_id": selected_item.id,
        "scene_cloud_cover": selected_item.properties.get(
            "eo:cloud_cover"
        ),
        "product_grid_resolution_m": 30,
        "native_thermal_resolution_m": 100,
        "scenes_evaluated": scenes_evaluated,
        "usable_scenes_compared": len(usable_candidates),
        "selection_strategy": (
            "Highest valid-pixel coverage; newest acquisition wins ties"
        ),
        "max_st_uncertainty_k": LANDSAT_MAX_ST_UNCERTAINTY_K,
        "source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
        "image": f"images/{image_filename}",
        "qa_mask": (
            "Fill, dilated cloud, cirrus, cloud, cloud shadow, snow, "
            "water, terrain occlusion and ST uncertainty above 3.5 K excluded"
        )
    }


# --------------------------------------------------
# HISTORICAL LAND SURFACE TEMPERATURE OBSERVATIONS
# --------------------------------------------------

def analyze_land_surface_temperature_history(
    area_name,
    latitude,
    longitude,
    years=3,
    min_valid_coverage=0.20,
    max_candidates_per_month=2
):
    """Build monthly Landsat LST observations with durable month checkpoints.

    A completed month is cached with the exact candidate scene IDs evaluated.
    On a later run, its selected observation is reused only if the current
    catalogue returns the same candidate IDs for that month. An interrupted
    month is not marked complete and is retried on the next run.
    """
    if not isinstance(years, int) or not 1 <= years <= 5:
        raise ValueError("Historical analysis years must be between 1 and 5.")

    if not 0 < min_valid_coverage <= 1:
        raise ValueError("Minimum valid pixel coverage must be between 0 and 1.")

    if not isinstance(max_candidates_per_month, int) or max_candidates_per_month < 1:
        raise ValueError("At least one candidate scene per month must be allowed.")

    bbox = [
        longitude - 0.005,
        latitude - 0.005,
        longitude + 0.005,
        latitude + 0.005
    ]

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * years)
    checkpoint_path = _landsat_history_checkpoint_path(
        area_name,
        latitude,
        longitude,
        years,
        min_valid_coverage,
        max_candidates_per_month,
    )
    checkpoint = _load_landsat_history_checkpoint(checkpoint_path)

    catalog = _open_stac_catalog()
    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=f"{start.date()}/{end.date()}",
        query={"eo:cloud_cover": {"lt": 80}},
        max_items=240
    )

    items = [
        item for item in _list_stac_items(search)
        if item.id.startswith(("LC08_L2SP_", "LC09_L2SP_"))
        and item.datetime is not None
        and all(key in item.assets for key in (
            "lwir11", "qa_pixel", "qa", "qa_radsat"
        ))
    ]

    items.sort(key=lambda item: item.datetime, reverse=True)

    if not items:
        raise RuntimeError(
            f"No Landsat 8/9 surface-temperature scenes were found for "
            f"{area_name} in the requested historical period."
        )

    monthly_candidates = {}
    for item in items:
        month_key = item.datetime.strftime("%Y-%m")
        monthly_candidates.setdefault(month_key, []).append(item)

    observations = []
    scenes_evaluated = 0
    usable_scenes = 0
    cached_months_reused = 0
    months_without_usable_data = []
    completed_months_this_run = set()
    network_interrupted = False
    interrupted_month = None

    # Older calendar months are processed first. Each successfully completed
    # month is atomically saved before moving on to the next month.
    for month_key in sorted(monthly_candidates):
        candidates = monthly_candidates[month_key][
            :max_candidates_per_month
        ]
        candidate_scene_ids = [candidate.id for candidate in candidates]
        cached_month = checkpoint["months"].get(month_key)

        if (
            cached_month
            and cached_month.get("candidate_scene_ids") == candidate_scene_ids
            and "observation" in cached_month
        ):
            cached_months_reused += 1
            completed_months_this_run.add(month_key)
            cached_observation = cached_month.get("observation")
            if cached_observation is None:
                months_without_usable_data.append(month_key)
            else:
                observations.append(cached_observation)
            usable_scenes += int(cached_month.get("usable_scenes", 0))
            print(
                f"Historical Landsat month reused from checkpoint for "
                f"{area_name} ({month_key}); candidate scenes unchanged."
            )
            continue

        usable_month_candidates = []
        month_scenes_evaluated = 0

        for candidate in candidates:
            scenes_evaluated += 1
            month_scenes_evaluated += 1
            try:
                signed_item = _sign_stac_item(candidate)
                scene_result = _read_landsat_lst_scene(
                    signed_item,
                    bbox,
                    area_name
                )

                valid_pixels = scene_result["valid_pixels"]
                total_pixels = scene_result["total_pixels"]
                coverage = (
                    valid_pixels / total_pixels
                    if total_pixels else 0.0
                )

                if valid_pixels < 3 or coverage < min_valid_coverage:
                    print(
                        f"Historical Landsat scene below coverage threshold "
                        f"for {area_name} ({candidate.id}): "
                        f"{valid_pixels}/{total_pixels} "
                        f"({coverage * 100:.2f}%; required "
                        f"{min_valid_coverage * 100:.1f}%)."
                    )
                    continue

                usable_month_candidates.append((signed_item, scene_result))

            except Exception as exc:
                if is_transient_network_error(exc):
                    network_interrupted = True
                    interrupted_month = month_key
                    print(
                        f"Transient network failure while evaluating "
                        f"{area_name} ({month_key}, {candidate.id}). "
                        "This month remains incomplete; all previously "
                        "completed months are safely checkpointed."
                    )
                    break
                print(
                    f"Historical Landsat scene skipped for {area_name} "
                    f"({candidate.id}): {exc}"
                )

        if network_interrupted:
            break

        observation = None
        if usable_month_candidates:
            selected_item, selected_result = _select_best_landsat_scene(
                usable_month_candidates
            )
            usable_scenes += len(usable_month_candidates)

            values = selected_result["valid_temperatures"]
            coverage = (
                selected_result["valid_pixels"]
                / selected_result["total_pixels"] * 100
            )

            observation = {
                "month": month_key,
                "observation_date": selected_item.datetime.isoformat(),
                "scene_id": selected_item.id,
                "mean_lst_c": round(float(np.mean(values)), 2),
                "median_lst_c": round(float(np.median(values)), 2),
                "p90_lst_c": round(float(np.percentile(values, 90)), 2),
                "valid_pixels": selected_result["valid_pixels"],
                "total_pixels": selected_result["total_pixels"],
                "valid_pixel_percentage": round(coverage, 2),
                "scene_cloud_cover": selected_item.properties.get(
                    "eo:cloud_cover"
                )
            }
            observations.append(observation)

            print(
                f"Historical Landsat month selected for {area_name} "
                f"({month_key}): {selected_item.id}, "
                f"{selected_result['valid_pixels']}/"
                f"{selected_result['total_pixels']} valid pixels "
                f"({coverage:.2f}%)."
            )
        else:
            months_without_usable_data.append(month_key)

        # A no-data result is also checkpointed, since all candidates for that
        # month were actually evaluated. If the catalogue candidates change,
        # the ID comparison above invalidates this entry automatically.
        checkpoint["months"][month_key] = {
            "candidate_scene_ids": candidate_scene_ids,
            "observation": observation,
            "usable_scenes": len(usable_month_candidates),
            "scenes_evaluated": month_scenes_evaluated,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_landsat_history_checkpoint(checkpoint_path, checkpoint)
        completed_months_this_run.add(month_key)

    if not observations and not network_interrupted:
        raise RuntimeError(
            f"No monthly Landsat observations met the "
            f"{min_valid_coverage * 100:.1f}% valid-pixel coverage "
            f"requirement for {area_name}."
        )

    pending_months = [
        month_key for month_key in sorted(monthly_candidates)
        if month_key not in completed_months_this_run
    ]

    return {
        "area_name": area_name,
        "source": "Landsat 8/9 Collection 2 Level-2 ST_B10",
        "period_start": start.date().isoformat(),
        "period_end": end.date().isoformat(),
        "years_requested": years,
        "observations": observations,
        "months_with_data": len(observations),
        "months_without_usable_data": months_without_usable_data,
        "scenes_evaluated": scenes_evaluated,
        "usable_scenes_compared": usable_scenes,
        "cached_months_reused": cached_months_reused,
        "network_interrupted": network_interrupted,
        "interrupted_month": interrupted_month,
        "pending_months": pending_months,
        "history_checkpoint_path": str(checkpoint_path),
        "minimum_valid_coverage_percentage": round(
            min_valid_coverage * 100, 1
        ),
        "max_candidates_per_month": max_candidates_per_month,
        "selection_strategy": (
            "Best valid-pixel coverage per calendar month; "
            "newest acquisition wins coverage ties"
        ),
        "product_grid_resolution_m": 30,
        "native_thermal_resolution_m": 100,
        "max_st_uncertainty_k": LANDSAT_MAX_ST_UNCERTAINTY_K,
        "qa_mask": (
            "Fill, dilated cloud, cirrus, cloud, cloud shadow, snow, "
            "water, terrain occlusion and ST uncertainty above "
            f"{LANDSAT_MAX_ST_UNCERTAINTY_K:g} K excluded"
        )
    }
