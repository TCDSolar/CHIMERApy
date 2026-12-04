import numpy as np
from numpy.typing import NDArray
from skimage import measure
from skimage.draw import polygon2mask

import astropy.units as u
from astropy.table import QTable
from astropy.units import Quantity

from sunpy.map import Map, all_coordinates_from_map, coordinate_is_on_solar_disk

from chimerapy import log

__all__ = ["byte_scale", "generate_candidate_mask", "calculate_area_map", "filter_ch", "extract_ch_properties", "chimera"]


def byte_scale(data, lower, upper):
    """
    Scale floating-point intensities to unsigned bytes using CHIMERA's limits.

    Parameters
    ----------
    data : `numpy.ndarray`
        Input values with dtype `numpy.float32` or `numpy.float64`.
    lower : `float`
        Lower scaling limit. Values at or below this limit map to zero.
    upper : `float`
        Upper scaling limit. Values at or above this limit map to 255.
        Must exceed ``lower`` after the limit conversion described below.

    Returns
    -------
    scaled : `numpy.ndarray`
        Array with the same shape as ``data`` and dtype `numpy.uint8`, with
        values between 0 and 255. NaNs and negative infinity map to zero;
        positive infinity maps to 255.

    Notes
    -----
    This follows floating-point IDL
    `BYTSCL <https://www.nv5geospatialsoftware.com/docs/BYTSCL.html>`_
    scaling with a fixed maximum byte value of 255. Both limits are first
    converted to single precision, as in the original CHIMERA source, and
    then to the input array's dtype. The input precision is retained.

    The scale factor ``255.9999 / (upper - lower)`` is calculated in double
    precision and then converted to the input dtype. Subtraction of the
    lower limit and multiplication by this factor use the input dtype.
    Results are clipped to 0--255 and truncated to bytes. This operation
    order matters at byte boundaries; rounding ``255 * normalised_data``
    gives different results.

    Examples
    --------
    >>> byte_scale(np.array([0.0, 0.5, 1.0]), 0.0, 1.0)
    array([  0, 127, 255], dtype=uint8)
    """
    dtype = data.dtype.type
    lower, upper = dtype(np.float32(lower)), dtype(np.float32(upper))
    # IDL calculates the factor in double precision, then converts it to the
    # input type before subtracting and multiplying. Reordering changes bins.
    scale = dtype(255.9999 / (float(upper) - float(lower)))
    scaled = np.clip((data - lower) * scale, 0, 255)
    return np.where(np.isnan(scaled), 0, scaled).astype(np.uint8)


def generate_candidate_mask(m171, m193, m211, *, byte_scaling=False):
    r"""
    Generate coronal hole candidate mask based image ratios.

    Parameters
    ----------
    m171 : `sunpy.map.Map`
        This is the 171 Ångström UV map.
    m193 : `sunpy.map.Map`
        This is the 193 Ångström UV map.
    m211 : `sunpy.map.Map`
        This is the 211 Ångström UV map.
    byte_scaling : `bool`, optional
        Scale clipped logarithmic intensities to integer bytes using IDL
        BYTSCL before thresholding. Defaults to `False`, retaining continuous
        scaling to 0--255.

    Returns
    -------
    `numpy.ndarray`
        A binary version the Chimera mask.
    """

    coords = all_coordinates_from_map(m171)
    disk_mask = coordinate_is_on_solar_disk(coords)

    m171 = m171 / m171.exposure_time
    m193 = m193 / m193.exposure_time
    m211 = m211 / m211.exposure_time

    threshold_171v193 = 1.5102
    threshold_171v211 = 0.6357
    threshold_193v211 = 0.7

    d171_min, d171_max = 1.2, 3.9
    d193_min, d193_max = 1.4, 3.0
    d211_min, d211_max = 0.8, 2.7

    d171_clipped = np.clip(np.log10(m171.data), d171_min, d171_max)
    d171_clipped_scaled = ((d171_clipped - d171_min) / (d171_max - d171_min)) * 255

    d193_clipped = np.clip(np.log10(m193.data), d193_min, d193_max)
    d193_clipped_scaled = ((d193_clipped - d193_min) / (d193_max - d193_min)) * 255

    d211_clipped = np.clip(np.log10(m211.data), d211_min, d211_max)
    d211_clipped_scaled = ((d211_clipped - d211_min) / (d211_max - d211_min)) * 255

    if byte_scaling:
        # Promote bytes before ratios and addition (uint8 addition wraps).
        d171_clipped_scaled = byte_scale(d171_clipped, d171_min, d171_max).astype(np.float32)
        d193_clipped_scaled = byte_scale(d193_clipped, d193_min, d193_max).astype(np.float32)
        d211_clipped_scaled = byte_scale(d211_clipped, d211_min, d211_max).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        mask_171_211 = (d171_clipped_scaled / d211_clipped_scaled) >= (
            (np.mean(m171.data[disk_mask]) * threshold_171v211) / np.mean(m211.data[disk_mask])
        )

        mask_211_193 = (d211_clipped_scaled + d193_clipped_scaled) < (
            threshold_193v211 * (np.mean(m193.data[disk_mask]) + np.mean(m211.data[disk_mask]))
        )

        mask_171_193 = (d171_clipped_scaled / d193_clipped_scaled) >= (
            (np.mean(m171.data[disk_mask]) * threshold_171v193) / np.mean(m193.data[disk_mask])
        )

    final_mask = mask_171_211 * mask_211_193 * mask_171_193
    return final_mask


def calculate_area_map(im_map: Map):
    """
    Generate map where each pixel is the area the pixel subtends on the solar surface.

    Parameters
    ----------
    im_map : `~sunpy.map.Map`
        Processed SunPy map.

    Returns
    -------
    area_map : `~numpy.ndarray`
        Surface area each pixel subtends on the sun.
    """
    coordinates = all_coordinates_from_map(im_map)
    disk_mask = coordinate_is_on_solar_disk(coordinates)

    pixel_scale = im_map.scale[0] * 1 * u.pixel
    pixel_size = np.arcsin(pixel_scale / im_map.rsun_obs).to_value(u.rad) * im_map.rsun_meters
    pixel_area = pixel_size**2

    radial_angle = np.arccos(np.cos(coordinates.Tx[disk_mask]) * np.cos(coordinates.Ty[disk_mask]))
    ratio = (radial_angle / im_map.rsun_obs).decompose()
    theta = np.arcsin(ratio)
    cos_correction = np.cos(theta)

    area_map = np.full(im_map.data.shape, 0) << pixel_area.unit
    area_map[disk_mask] = pixel_area / cos_correction
    return area_map, disk_mask


@u.quantity_input()
def filter_ch(mask: NDArray, map_obj: Map, min_area: Quantity["area"] = 1e4 * u.Mm**2, on_disk: bool = True):  # noqa: F821
    r"""
    Filter coronal hole candidate masks

    Parameters
    ----------
    mask :
        Candidate CH mask
    map_obj

    min_area
        Remove CH with area below this value.
    on_disk :
        Remove CHs that are not on the disk (above the limb)
    """
    area_map, disk_mask = calculate_area_map(map_obj)

    labeled_mask = measure.label(mask * disk_mask if on_disk else mask)
    regions = measure.regionprops(labeled_mask)
    regions = sorted(regions, key=lambda r: r.area, reverse=True)

    log.debug(f"Found {len(regions)} coronal hole candidate regions")

    filtered_label_mask = np.zeros_like(labeled_mask)
    region_label = 1

    filtered_regions = []
    for region in regions:
        region_mask = labeled_mask == region.label
        area_approx = area_map[region_mask].sum()
        # First approx filter to speed up code as can have 1000s of tiny regions in full res data
        if area_approx > min_area * 0.75:
            contours = measure.find_contours(region_mask)
            if contours:
                encompassing_contour = sorted(contours, key=lambda x: x.size, reverse=True)[0]
                filled_region_mask = polygon2mask(region_mask.shape, encompassing_contour)
                region_surface_area = area_map[filled_region_mask].sum()
                if region_surface_area >= min_area and not np.all(region_mask & disk_mask):
                    region.surface_area = region_surface_area
                    filtered_regions.append(region)
                    filtered_label_mask[filled_region_mask] = region_label
                    region.label = region_label
                    log.debug(f"Keeping region {region.label}, new label {region_label}")
                    region_label += 1

    return filtered_label_mask, filtered_regions


def extract_ch_properties(filtered_regions, map_obj):
    r"""
    Extract coronal hole properties

    Parameters
    ----------
    filtered_regions :
        List of coronal hole
    map_obj
        Corresponding map
    Returns
    -------

    """
    coronal_hole_properties = []

    for region in filtered_regions:
        coords = region.coords
        world_coords = map_obj.pixel_to_world(coords[:, 1] * u.pix, coords[:, 0] * u.pix)

        wb = world_coords[np.nanargmax(world_coords.Tx)]
        eb = world_coords[np.nanargmin(world_coords.Tx)]

        nb = world_coords[np.nanargmax(world_coords.Ty)]
        sb = world_coords[np.nanargmin(world_coords.Ty)]

        extent_lon = (
            wb.transform_to("heliographic_stonyhurst").lon - eb.transform_to("heliographic_stonyhurst").lon
        )
        extent_lat = (
            sb.transform_to("heliographic_stonyhurst").lat - nb.transform_to("heliographic_stonyhurst").lat
        )

        centroid = region.centroid
        centroid_world = map_obj.pixel_to_world(centroid[1] * u.pix, centroid[0] * u.pix)

        coronal_hole_properties.append(
            {
                "area_pixels": region.area * u.pixel**2,
                "area_meters2": region.surface_area.to(u.Mm**2),
                "centroid_world": centroid_world,
                "centroid_heliographic": centroid_world.transform_to("heliographic_stonyhurst"),
                "eb": eb,
                "wb": wb,
                "sb": sb,
                "nb": nb,
                "extent_lon": extent_lon,
                "extent_lat": extent_lat,
            }
        )

    ch_props_table = QTable(coronal_hole_properties)

    return ch_props_table


def chimera(m171, m193, m211, *, byte_scaling=False):
    r"""
    Run CHIMERA detection algorithm on input maps

    Parameters
    ----------
    m171
        171 Angstrom
    m193
        193 Angstrom
    m211
        211 Angstrom
    byte_scaling : `bool`, optional
        Use IDL BYTSCL byte intensities before thresholding, as described in
        `generate_candidate_mask`. Defaults to `False`.

    Returns
    -------

    """
    ch_mask = generate_candidate_mask(m171, m193, m211, byte_scaling=byte_scaling)
    labeled_mask, filtered_regions = filter_ch(ch_mask, m171)
    coronal_holes = extract_ch_properties(filtered_regions, m171)

    return ch_mask, labeled_mask, coronal_holes


if __name__ == "__main__":
    m171 = Map("https://jsoc1.stanford.edu/data/aia/synoptic/2016/10/31/H0200/AIA20161031_0232_0171.fits")
    m193 = Map("https://jsoc1.stanford.edu/data/aia/synoptic/2016/10/31/H0200/AIA20161031_0232_0193.fits")
    m211 = Map("https://jsoc1.stanford.edu/data/aia/synoptic/2016/10/31/H0200/AIA20161031_0232_0211.fits")
    chimera(m171, m193, m211)
