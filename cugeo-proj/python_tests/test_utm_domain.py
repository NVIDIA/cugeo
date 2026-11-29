# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier actual-runtime oracle checks for fixed WGS84 and GRS80 UTM row admission."""
import os

import numpy as np
import pyproj
import pytest

from cugeo.proj import RowFailure, RowStatus, Transformer


def device_stream():
    try:
        import cupy as cp
    except ImportError:
        if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
            raise
        pytest.skip("UNTESTED: CuPy unavailable")
    return cp, cp.cuda.Stream(non_blocking=True)


@pytest.mark.parametrize("source", [32617, 32601])
@pytest.mark.parametrize("device", [False, True])
def test_inverse_overlap_and_unsnapped_equator(source, device):
    x = np.array([199980., 500000., 500000., 500000., 500000., 199980.])
    y = np.array([3100020., 5e-6, -5e-6, np.nextafter(5e-6, 0.), np.nextafter(5e-6, np.inf), 3100020.])
    valid = np.array([True, True, True, True, True, False])
    oracle = pyproj.Transformer.from_crs(source, 4326, always_xy=True)
    expected = oracle.transform(x, y, errcheck=True)
    assert np.isfinite(expected).all()
    with Transformer.from_crs(source, 4326) as transformer:
        assert transformer.explain()["proj_version"] == pyproj.proj_version_str
        if device:
            cp, stream = device_stream()
            with stream:
                # Interleaved input views exercise the public strided path.
                xy = cp.asarray(np.column_stack([x, y]))
                validity = cp.asarray(valid)
            result = transformer.transform_device(xy[:, 0], xy[:, 1], validity=validity, stream=stream, return_status=True)
            actual = tuple(cp.asnumpy(v) for v in result)
        else:
            actual = transformer.transform(x, y, validity=valid, return_status=True)
    np.testing.assert_array_equal(actual[2], np.where(valid, 0, 1))
    assert np.isnan(actual[0][~valid]).all() and np.isnan(actual[1][~valid]).all()
    _, _, metres = pyproj.Geod(ellps="WGS84").inv(expected[0][valid], expected[1][valid], actual[0][valid], actual[1][valid])
    assert len(metres) and np.isfinite(metres).all() and np.max(metres) <= 1e-6


@pytest.mark.parametrize("device", [False, True])
def test_inverse_normalization_threshold_neighborhoods(device):
    from tools.cugeo_proj_dev.oracle.utm import normalization_neighborhoods, longitude_representations_agree
    if device:
        cp, stream = device_stream()
    for zone in range(1, 61):
        for south in (False, True):
            epsg = (32700 if south else 32600) + zone
            forward = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
            oracle = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
            x, y = normalization_neighborhoods(forward.transform, oracle.transform)
            expected = oracle.transform(x, y, errcheck=True)
            with Transformer.from_crs(epsg, 4326) as transformer:
                assert transformer.explain()["proj_version"] == pyproj.proj_version_str
                if device:
                    with stream:
                        dx, dy = cp.asarray(x), cp.asarray(y)
                    result = transformer.transform_device(dx, dy, stream=stream, return_status=True)
                    actual = tuple(cp.asnumpy(v) for v in result)
                else:
                    actual = transformer.transform(x, y, return_status=True)
            assert np.all(actual[2] == 0)
            assert np.all(longitude_representations_agree(actual[0], expected[0]))
            _, _, metres = pyproj.Geod(ellps="WGS84").inv(*expected, actual[0], actual[1])
            assert len(metres) and np.isfinite(metres).all() and np.max(metres) <= 1e-6


GRS80_GEOGRAPHIC = "+proj=longlat +ellps=GRS80 +no_defs +type=crs"
# Beyond this CUDA forward northing magnitude, metres, a GRS 1980 UTM row is
# outside the implementation limits (docs/operations.md, coordinate acceptance).
GRS80_MAXIMUM_FORWARD_NORTHING = 1e8


def grs80_utm(zone, south):
    return f"+proj=utm +zone={zone}{' +south' if south else ''} +ellps=GRS80 +units=m +no_defs +type=crs"


def neighbors(value):
    return (np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf))


def edge(inside, outside, accepted):
    """The adjacent binary64 pair across runtime PROJ's acceptance edge."""
    while np.nextafter(inside, outside) != outside:
        middle = 0.5 * (inside + outside)
        if middle in (inside, outside):
            middle = np.nextafter(inside, outside)
        if accepted(middle):
            inside = middle
        else:
            outside = middle
    return inside, outside


def grs80_forward_rows(zone, forward):
    def accepted(longitude, latitude):
        return np.isfinite(forward.transform(longitude, latitude, errcheck=False)).all()
    centre = -183.0 + 6 * zone
    rows = [(longitude, latitude)
            for delta in (-180., -90., -4., -3., 0., 3., 4., 90., 180.)
            for latitude in (-90., -80., -1., -0., 0., 1., 84., 90.)
            for longitude in neighbors(centre + delta)]
    rows += [(centre + wrap, 1.) for wrap in (-540., -360., 360., 540.)]
    # Far off-zone equatorial rows whose PROJ northing exceeds the CUDA bound.
    rows += [(centre + sign * 88.36, sign * -2.22) for sign in (-1., 1.)]
    for latitude in (0., .1, 2.5, -2.5, 8.):
        for side in (-1., 1.):
            for start in (60., 120.):
                inside, outside = centre + side * start, centre + side * 90.
                if accepted(outside, latitude) or not accepted(inside, latitude):
                    continue
                pair = edge(inside, outside, lambda longitude: accepted(longitude, latitude))
                rows += [(longitude, latitude) for value in pair for longitude in neighbors(value)]
    for sign in (-1., 1.):
        for radians in (np.pi / 2, np.pi / 2 + 1e-12):
            rows += [(centre + 30., latitude) for latitude in neighbors(sign * np.degrees(radians))]
        rows += [(longitude, 1.) for longitude in neighbors(sign * np.degrees(10.))]
    rows += [(centre, np.nextafter(0., 1.)), (-0., -0.), (centre, 1e300), (1e300, 0.)]
    return rows


def grs80_inverse_rows(forward, inverse):
    from tools.cugeo_proj_dev.oracle.utm import normalization_neighborhoods

    def accepted(x):
        return np.isfinite(inverse.transform(x, 0., errcheck=False)).all()
    rows = []
    for outside in (500000. + 2e7, 500000. - 2e7):
        rows += [(x, 0.) for value in edge(500000., outside, accepted) for x in neighbors(value)]
    for longitude in (-180., 180.):
        for latitude in (-80., 0., 80.):
            x, y = forward.transform(longitude, latitude, errcheck=False)
            if np.isfinite([x, y]).all():
                rows += [(x + k * np.spacing(x), y) for k in range(-32, 33)]
    x, y = normalization_neighborhoods(
        lambda lon, lat: forward.transform(lon, lat, errcheck=False),
        lambda x, y: inverse.transform(x, y, errcheck=False))
    rows += list(zip(x, y))
    rows += [(x, y) for x in np.linspace(-1.8e7, 1.9e7, 38) for y in np.linspace(-3e7, 3e7, 31)]
    rows += [(500000., 1e9), (500000., np.nextafter(0., 1.)), (-0., -0.), (1e300, 0.), (500000., -1e300)]
    return rows


def grs80_expected(oracle, x, y, forward, device):
    """Runtime PROJ's statuses, causes and coordinates for finite rows; rows
    beyond the CUDA forward northing bound fail with the implementation
    limit on CUDA."""
    expected = np.array(oracle.transform(x, y, errcheck=False))
    ok = np.isfinite(expected).all(axis=0)
    status = np.where(ok, RowStatus.OK, RowStatus.OUT_OF_DOMAIN)
    cause = np.where(ok, RowFailure.NONE, RowFailure.OUTSIDE_OPERATION_DOMAIN)
    if forward:
        near = ok & (np.abs(np.abs(expected[1]) - GRS80_MAXIMUM_FORWARD_NORTHING) <= 1.)
        assert not near.any(), "a row's PROJ northing cannot decide the CUDA bound"
        guarded = ok & (np.abs(expected[1]) > GRS80_MAXIMUM_FORWARD_NORTHING)
        assert guarded.any(), "no row reaches the CUDA northing bound"
        if device:
            status[guarded] = RowStatus.OUT_OF_DOMAIN
            cause[guarded] = RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS
    return expected, status, cause


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_grs80_zones_follow_runtime_proj(direction, device):
    """GRS 1980 UTM accepts, rejects and computes every row as the selected
    runtime PROJ algorithm does, in every zone and hemisphere."""
    from tools.cugeo_proj_dev.oracle.utm import longitude_representations_agree

    if device:
        cp, stream = device_stream()
    geod = pyproj.Geod(ellps="GRS80")
    for zone in range(1, 61):
        for south in (False, True):
            projected = grs80_utm(zone, south)
            forward = pyproj.Transformer.from_crs(GRS80_GEOGRAPHIC, projected, always_xy=True)
            inverse = pyproj.Transformer.from_crs(projected, GRS80_GEOGRAPHIC, always_xy=True)
            if direction == "forward":
                source, target, oracle = GRS80_GEOGRAPHIC, projected, forward
                rows = grs80_forward_rows(zone, forward)
            else:
                source, target, oracle = projected, GRS80_GEOGRAPHIC, inverse
                rows = grs80_inverse_rows(forward, inverse)
            x, y = (np.array(values, dtype=np.float64) for values in zip(*rows))
            expected, status, cause = grs80_expected(oracle, x, y, direction == "forward", device)
            x = np.concatenate([x, [np.nan, np.inf, 0., x[0]]])
            y = np.concatenate([y, [0., 0., -np.inf, y[0]]])
            valid = np.ones(x.size, dtype=bool)
            valid[-1] = False
            status = np.concatenate([status, [RowStatus.INVALID_INPUT] * 3 + [RowStatus.NULL_INPUT]])
            cause = np.concatenate([cause, [RowFailure.INVALID_INPUT] * 3 + [RowFailure.NONE]])
            with Transformer.from_crs(source, target) as transformer:
                explain = transformer.explain()
                assert explain["proj_version"] == pyproj.proj_version_str
                assert explain["method_profile"] == "grs80-utm"
                results = []
                if device:
                    with stream:
                        # Interleaved views with validity run the strided kernel;
                        # whole arrays without validity run the contiguous one.
                        xy = cp.asarray(np.column_stack([x, y]))
                        validity = cp.asarray(valid)
                        dx, dy = cp.asarray(x[:-1]), cp.asarray(y[:-1])
                    for args, mask in (((xy[:, 0], xy[:, 1]), validity), ((dx, dy), None)):
                        result = transformer.transform_device(
                            *args, validity=mask, stream=stream, return_status=True, return_failures=True)
                        results.append(tuple(cp.asnumpy(value) for value in result))
                else:
                    results.append(transformer.transform(
                        x, y, validity=valid, return_status=True, return_failures=True))
            for actual in results:
                n = actual[0].size
                np.testing.assert_array_equal(actual[2], status[:n], err_msg=f"{target} statuses")
                np.testing.assert_array_equal(
                    np.asarray(actual[3], dtype=np.int64), cause[:n], err_msg=f"{target} causes")
                failed = status[:n] != 0
                assert np.isnan(actual[0][failed]).all() and np.isnan(actual[1][failed]).all()
                success = np.flatnonzero(~failed)
                assert success.size
                reference = expected[:, success]
                if direction == "forward":
                    metres = np.hypot(actual[0][success] - reference[0], actual[1][success] - reference[1])
                else:
                    assert np.all(longitude_representations_agree(actual[0][success], reference[0]))
                    _, _, metres = geod.inv(reference[0], reference[1], actual[0][success], actual[1][success])
                assert np.isfinite(metres).all() and np.max(metres) <= 1e-6, f"{target}: {np.max(metres)}"
