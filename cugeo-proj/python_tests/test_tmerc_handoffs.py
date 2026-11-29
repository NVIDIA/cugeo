# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier GRS 1980 UTM zone handoffs against independent PROJ operations."""

import os
import subprocess
import sys

import numpy as np
import pyproj
import pytest

from cugeo.proj import RowFailure, Transformer, built_with_cuda

GEOGRAPHIC = "+proj=longlat +ellps=GRS80 +type=crs"


def utm(zone, south=False):
    return f"+proj=utm +zone={zone} {'+south' if south else ''} +ellps=GRS80 +units=m +type=crs"


@pytest.fixture(params=[False, True], ids=["host", "cuda"])
def backend(request):
    if not request.param:
        return None
    return cuda_backend()


def cuda_backend():
    if not built_with_cuda():
        if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
            pytest.fail("CUDA backend required")
        pytest.skip("UNTESTED: host-only library")
    try:
        import cupy as cp
        cp.cuda.Device().use()
        cp.cuda.runtime.free(0)
    except Exception as error:
        if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
            raise
        pytest.skip(f"UNTESTED: CUDA unavailable: {error}")
    return cp


def rows(transformer, x, y, backend, validity=None):
    kwargs = dict(return_status=True, return_failures=True, validity=validity)
    if backend is None:
        return transformer.transform(np.asarray(x), np.asarray(y), **kwargs)
    stream = backend.cuda.Stream(non_blocking=True)
    with stream:
        xy = backend.asarray(np.column_stack([x, y]))
    result = transformer.transform_device(xy[:, 0], xy[:, 1], stream=stream, **kwargs)
    return tuple(backend.asnumpy(v) for v in result)


def proj_rows(source, target, x, y, validity=None):
    """Runtime PROJ's coordinates, statuses and causes for the rows."""
    expected = np.asarray(pyproj.Transformer.from_crs(
        source, target, always_xy=True
    ).transform(x, y, errcheck=False))
    finite = np.isfinite(x) & np.isfinite(y)
    ok = np.isfinite(expected).all(axis=0)
    statuses = np.where(ok, 0, np.where(finite, 3, 2))
    causes = np.where(ok, RowFailure.NONE, np.where(
        finite, RowFailure.OUTSIDE_OPERATION_DOMAIN, RowFailure.INVALID_INPUT))
    if validity is not None:
        null = ~np.asarray(validity)
        statuses[null], causes[null] = 1, RowFailure.NONE
    return expected, statuses, causes


def check(actual, expected, statuses, causes):
    x, y, status, failure = actual
    np.testing.assert_array_equal(status, statuses)
    np.testing.assert_array_equal(failure, causes)
    ok = np.asarray(statuses) == 0
    error = np.hypot(x[ok] - expected[0][ok], y[ok] - expected[1][ok])
    assert error.size and np.isfinite(error).all() and error.max() <= 1e-6
    assert np.isnan(x[~ok]).all() and np.isnan(y[~ok]).all()


@pytest.mark.parametrize("always_xy", [True, False], ids=["plan", "route"])
@pytest.mark.parametrize("zone", [14, 30, 33])
@pytest.mark.parametrize("south", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_meridian(backend, always_xy, zone, south, reverse):
    source, target = utm(zone, south), utm(zone + 1, south)
    if reverse:
        source, target = target, source
    longitude = zone * 6.0 - 180.0
    latitude = np.array([0., 10., 60., 80. if south else 84., 10., 10., 10., 10., 10.])
    if south:
        latitude = -latitude
    lon = np.full(latitude.size, longitude)
    outside = 128 * np.finfo(float).eps * max(1., abs(longitude) + 6.)
    lon[4:6] += [outside, -outside]
    x, y = (np.asarray(v) for v in pyproj.Transformer.from_crs(
        GEOGRAPHIC, source, always_xy=True
    ).transform(lon, latitude, errcheck=True))
    x[6], x[7] = 1e20, np.nan
    validity = [True] * 8 + [False]
    with Transformer.from_crs(source, target, always_xy=always_xy) as transformer:
        check(rows(transformer, x, y, backend, validity=validity),
              *proj_rows(source, target, x, y, validity))


@pytest.mark.parametrize("always_xy", [True, False], ids=["plan", "route"])
@pytest.mark.parametrize("reverse", [False, True])
def test_signed_equator_and_antimeridian(backend, always_xy, reverse):
    for source, target, lon, lat in [
        (utm(31), utm(31, True), [1., 3., 5., 3., 3.], [0., -0., 0., 1e-9, -1e-9]),
        (utm(60), utm(1), [180., 179.], [0., 30.]),
    ]:
        if reverse:
            source, target = target, source
            if lon[0] == 180.:
                lon = [-180., -179.]
        x, y = (np.asarray(v) for v in pyproj.Transformer.from_crs(
            GEOGRAPHIC, source, always_xy=True
        ).transform(lon, lat, errcheck=True))
        with Transformer.from_crs(source, target, always_xy=always_xy) as transformer:
            check(rows(transformer, x, y, backend), *proj_rows(source, target, x, y))


@pytest.mark.parametrize("always_xy", [True, False], ids=["plan", "route"])
@pytest.mark.parametrize("zone", [10, 20, 25, 35, 40, 50])
def test_forward_zone_edges_follow_proj(backend, always_xy, zone):
    target = utm(zone)
    west = zone * 6. - 186.
    east = west + 6.
    lon = np.array([west, east, (west + east) / 2,
                    np.nextafter(west, -np.inf), np.nextafter(east, np.inf),
                    west - 128 * np.finfo(float).eps * max(1., abs(west), abs(east)),
                    east + 128 * np.finfo(float).eps * max(1., abs(west), abs(east))])
    lat = np.full(lon.size, 30.)
    with Transformer.from_crs(GEOGRAPHIC, target, always_xy=always_xy) as transformer:
        check(rows(transformer, lon, lat, backend), *proj_rows(GEOGRAPHIC, target, lon, lat))


@pytest.mark.parametrize("always_xy", [True, False], ids=["plan", "route"])
def test_native_boundary_graph_replay(always_xy):
    cuda_backend()
    subprocess.run([
        sys.executable, "-c",
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1])['_native_boundary_graph_replay'](sys.argv[2] == 'True')",
        os.path.abspath(__file__), str(always_xy),
    ], check=True, env=os.environ | {
        "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_MODULE_LOADING": "LAZY",
    })


def _native_boundary_graph_replay(always_xy):
    import ctypes as ct
    from cugeo.proj._ffi.buffers import _device_buffer, _device_status
    from cugeo.proj._ffi.library import _check, _error, _lib
    from cugeo.proj._ffi.structures import _Buffer, _Io, _Io3d

    cp = cuda_backend()
    source, target = utm(30), utm(31)
    x, y = (np.asarray(v) for v in pyproj.Transformer.from_crs(
        GEOGRAPHIC, source, always_xy=True
    ).transform([0., 0., -1e-9, 0.], [0., 60., 30., 10.], errcheck=True))
    x[3] = np.nan
    expected = proj_rows(source, target, x, y)
    stream = cp.cuda.Stream(non_blocking=True)
    with Transformer.from_crs(source, target, always_xy=always_xy) as transformer:
        with stream:
            dx, dy = cp.asarray(x), cp.asarray(y)
            ox, oy = cp.empty_like(dx), cp.empty_like(dy)
            status = cp.empty(x.size, dtype=cp.uint8)
            causes = cp.empty_like(status)
        native = transformer._backend
        native._ensure_workspace(x.size)
        prefix = "cugeo_proj_" + ("" if always_xy else "route_")
        library, error = _lib(), _error()
        io = _Io() if always_xy else _Io3d()
        io.abi_size = ct.sizeof(io)
        io.x, io.y = _device_buffer(dx), _device_buffer(dy)
        io.out_x, io.out_y = _device_buffer(ox), _device_buffer(oy)
        io.status = _device_status(status)
        failure = _device_status(causes)
        io.failure_causes = ct.pointer(failure)
        if not always_xy:
            io.z, io.out_z = _Buffer(), _Buffer()
        execution = ct.c_void_p()
        stream.synchronize()
        stream.begin_capture()
        try:
            code = getattr(library, prefix + "enqueue")(
                native._prepared, native._workspace, ct.byref(io), stream.ptr,
                ct.byref(execution), ct.byref(error))
        finally:
            graph = stream.end_capture()
        _check(code, error)
        try:
            for _ in range(2):
                graph.launch(stream)
                _check(getattr(library, prefix + "execution_wait")(
                    execution, ct.byref(error)), error)
                check(tuple(cp.asnumpy(v) for v in (ox, oy, status, causes)), *expected)
        finally:
            del graph
            getattr(library, prefix + "execution_release")(execution)
