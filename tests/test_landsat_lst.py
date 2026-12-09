import numpy as np
import pytest

from app.services.satellite_service import (
    _landsat_lst_valid_mask,
    _landsat_st_to_celsius,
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
