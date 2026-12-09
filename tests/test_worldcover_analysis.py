import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from app.services import satellite_service


class FakeSearch:
    def __init__(self, items):
        self._items = items

    def items(self):
        return self._items


class FakeCatalog:
    def __init__(self, item):
        self.item = item

    def search(self, **kwargs):
        assert kwargs["collections"] == ["esa-worldcover"]
        return FakeSearch([self.item])


class FakeItem:
    id = "ESA_WorldCover_10m_2021_v200_N18E072"
    properties = {"esa_worldcover:product_version": "2.0.0"}

    def __init__(self):
        self.assets = {"map": type("Asset", (), {"href": "fake-worldcover.tif"})()}


def test_built_up_coverage_counts_worldcover_class_50_and_ignores_nodata(
    monkeypatch,
):
    # 4 built-up pixels among 16 valid pixels = 25 percent.
    land_cover = np.array(
        [
            [50, 50, 10, 10, 0],
            [50, 10, 20, 20, 0],
            [10, 10, 50, 10, 0],
            [10, 20, 20, 20, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )

    memory_file = MemoryFile()
    with memory_file.open(
        driver="GTiff",
        height=5,
        width=5,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(73.755, 20.005, 0.002, 0.002),
        nodata=0,
    ) as dataset:
        dataset.write(land_cover, 1)

    item = FakeItem()
    monkeypatch.setattr(
        satellite_service.Client,
        "open",
        lambda url: FakeCatalog(item),
    )
    monkeypatch.setattr(
        satellite_service.planetary_computer,
        "sign_inplace",
        lambda candidate: candidate,
    )
    monkeypatch.setattr(
        satellite_service.rasterio,
        "open",
        lambda *args, **kwargs: memory_file.open(),
    )
    satellite_service.analyze_built_up_coverage.cache_clear()

    try:
        result = satellite_service.analyze_built_up_coverage(
            "Test Neighbourhood",
            20.0,
            73.75,
        )
    finally:
        satellite_service.analyze_built_up_coverage.cache_clear()
        memory_file.close()

    assert result["built_up_pixels"] == 4
    assert result["valid_pixels"] == 16
    assert result["built_up_percentage"] == 25.0
    assert result["dataset_year"] == 2021
    assert result["product_version"] == "v200"
