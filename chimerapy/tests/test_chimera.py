from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.tests.helper import assert_quantity_allclose

from sunpy.coordinates import frames
from sunpy.map import Map, all_coordinates_from_map, make_fitswcs_header

from chimerapy.chimera import byte_scale, calculate_area_map, chimera, filter_ch, generate_candidate_mask

DATA_DIR = Path(__file__).parent / "data"
RANGES = [(1.2, 3.9), (1.4, 3.0), (0.8, 2.7)]

@pytest.fixture(scope="session")
def m171():
    return Map("https://jsoc1.stanford.edu/data/aia/synoptic/2016/10/31/H0200/AIA20161031_0232_0171.fits")


@pytest.fixture(scope="session")
def m193():
    return Map("https://jsoc1.stanford.edu/data/aia/synoptic/2016/10/31/H0200/AIA20161031_0232_0193.fits")


@pytest.fixture(scope="session")
def m211():
    return Map("https://jsoc1.stanford.edu/data/aia/synoptic/2016/10/31/H0200/AIA20161031_0232_0211.fits")


def test_generate_candidate_mask(m171, m193, m211):
    # Frozen baseline of generate_candidate_mask for the 2016-10-31 synoptic maps.
    # Regenerate with:
    # import numpy as np; from sunpy.map import Map
    # from chimerapy.chimera import generate_candidate_mask as g
    # m=[Map(u) for u in ('.../AIA20161031_0232_0171.fits', ...0193..., ...0211...)]
    # np.savez_compressed('chimerapy/tests/data/candidate_mask_2016-10-31.npz',
    #                     mask=np.asarray(g(*m)).astype(bool))
    expected_mask = np.load(DATA_DIR / "candidate_mask_2016-10-31.npz")["mask"]

    result_mask = generate_candidate_mask(m171, m193, m211)

    assert result_mask.shape == m171.data.shape, "Mask shape does not match expected shape."
    np.testing.assert_array_equal(np.asarray(result_mask).astype(bool), expected_mask)


def test_calculate_area_map(m171):
    area_map, disk_mask = calculate_area_map(m171)
    total_area = area_map.sum()
    hemi_sphere_area = 2 * np.pi * m171.rsun_meters**2
    assert_allclose(total_area, hemi_sphere_area, rtol=5e-4)  # 0.05% seems pretty ok?


@pytest.mark.parametrize("theta", ([5, 10, 15, 45, 75, 90] * u.deg))
def test_filter_by_area_size(m171, theta):
    hpc_coords = all_coordinates_from_map(m171)
    hgs_coords = hpc_coords.transform_to("heliographic_stonyhurst")
    ref = m171.reference_coordinate
    radial_angle = hgs_coords.separation(ref)
    data = np.zeros_like(m171.data)
    data[radial_angle <= theta] = 1
    m171.data[:, :] = data
    label_mask, regions = filter_ch(data, m171, min_area=0 * u.m**2)
    expected_area = 2 * np.pi * (1 - np.cos(theta)) * m171.rsun_meters**2
    assert_allclose(regions[0].surface_area, expected_area, rtol=0.01)


@pytest.mark.parametrize("pos", ([5, 10, 15, 45, 75, 90] * u.deg))
def test_filter_by_area_position(m171, pos):
    rtol = 0.01
    theta = 10 * u.deg
    hpc_coords = all_coordinates_from_map(m171)
    hgs_coords = hpc_coords.transform_to("heliographic_stonyhurst")
    ref = m171.reference_coordinate
    center = ref.transform_to("heliographic_stonyhurst").spherical_offsets_by(0 * u.deg, pos)
    radial_angle = hgs_coords.separation(center)
    data = np.zeros_like(m171.data)
    data[radial_angle <= theta] = 1
    m171.data[:, :] = data
    label_mask, regions = filter_ch(data, m171, min_area=0 * u.m**2)
    expected_area = 2 * np.pi * (1 - np.cos(theta)) * m171.rsun_meters**2
    if u.allclose(pos, 90 * u.deg):
        expected_area *= 0.5  # half behind the limb
        rtol = 0.10  # more error as area per pixel is huge
    assert_quantity_allclose(regions[0].surface_area, expected_area, rtol=rtol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("lower", "upper"), RANGES)
def test_byte_scale_endpoints(dtype, lower, upper):
    logs = np.array([-np.inf, lower - 1, lower, upper, upper + 1, np.inf, np.nan], dtype=dtype)
    actual = byte_scale(logs, lower, upper)
    assert actual.dtype == np.uint8
    assert_array_equal(actual, [0, 0, 0, 255, 255, 255, 0])


@pytest.fixture
def maps():
    # Includes 0/0, nonzero/0, clipping, and byte sums greater than 255.
    intensities = np.array(
        [
            [153, 2, 16, 67, 59, 4, 56, 11],
            [10, 318, 18, 38, 49, 49, 4, 63],
            [10, 92, 3, 960, 207, 18, 8, 15],
        ], dtype=np.float64,
    ).reshape(3, 2, 4)
    center = SkyCoord(
        0 * u.arcsec, 0 * u.arcsec,
        frame=frames.Helioprojective, observer="earth", obstime="2018-12-16",
    )
    result = []
    for data, exposure in zip(intensities, [2, 3, 4], strict=True):
        header = make_fitswcs_header(data, center, scale=[1, 1] * u.arcsec / u.pix, exposure=exposure * u.s)
        result.append(Map(data * exposure, header))
    return result


def test_candidate_byte_scaling(maps):
    # Hand-checked bytes in 171/193/211 order:
    # [93, 0, 0, 59, 54, 0, 51, 0]
    # [ 0,176,0, 28, 46,46,  0,63]
    # [26,156,0,255,204,61, 13,50]
    # At index 3, 255 + 28 must remain 283, not wrap to 27.
    expected_byte = np.array([[True, False, False, False], [False, False, True, False]])
    expected_continuous = np.array([[True, False, True, False], [False, False, True, False]])
    assert_array_equal(generate_candidate_mask(*maps, byte_scaling=True), expected_byte)
    assert_array_equal(generate_candidate_mask(*maps), expected_continuous)
    assert_array_equal(generate_candidate_mask(*maps, byte_scaling=False), expected_continuous)


@pytest.mark.parametrize("byte_scaling", [False, True])
def test_chimera_byte_scaling(maps, byte_scaling):
    candidate, labels, properties = chimera(*maps, byte_scaling=byte_scaling)
    assert_array_equal(candidate, generate_candidate_mask(*maps, byte_scaling=byte_scaling))
    # These tiny regions are below the default minimum area.
    assert not labels.any()
    assert len(properties) == 0
