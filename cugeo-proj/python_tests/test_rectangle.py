# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier ctypes ABI calls; identity and chart bounds are analytic models."""

import ctypes as ct
import json
import sys
import math
import os
import struct
import subprocess

import pytest

from cugeo.proj._ffi.library import _error, _lib
from cugeo.proj._ffi.structures import _Bitmap, _Buffer, _Io3d, _Status
from cugeo.proj import Resolution
from runtime_proj import PJ_COORD, runtime_proj


@pytest.mark.parametrize(
    "source,target,order,bounds,expected",
    [
        ("EPSG:4326", "EPSG:4326", 0, (3, 45, 4, 46), 0),
        ("EPSG:4326", "EPSG:4326", 0, (3, 45, 3, 45), 0),
        ("EPSG:4326", "EPSG:4326", 0, (0.0, 45, -0.0, 46), 0),
        ("EPSG:4326", "EPSG:4326", 0, (-0.0, 45, 0.0, 46), 0),
        ("EPSG:4326", "EPSG:4326", 0, (0.0, 45, 0.0, 46), 0),
        ("EPSG:4326", "EPSG:4326", 0, (-0.0, 45, -0.0, 46), 0),
        ("EPSG:4326", "EPSG:4326", 0, (float.fromhex("0x1p-1074"), 45, 0, 46), 1),
        ("EPSG:4326", "EPSG:4326", 0, (0, 45, -float.fromhex("0x1p-1074"), 46), 1),
        ("EPSG:4326", "EPSG:4326", 0, (sys.float_info.min / 4, 45, sys.float_info.min / 8, 46), 1),
        ("EPSG:4326", "EPSG:4326", 0, (-sys.float_info.min / 8, 45, -sys.float_info.min / 4, 46), 1),
        ("EPSG:4326", "EPSG:4326", 1, (45, 120, 46, 121), 0),
        ("EPSG:4326", "EPSG:4326", 1, (120, 45, 121, 46), 2),
        ("EPSG:4807", "EPSG:4807", 1, (98, 190, 99, 195), 0),
        ("EPSG:4326", "EPSG:4326", 0, (3, 89, 4, 91), 2),
        ("EPSG:4326", "EPSG:4326", 0, (179, 45, 181, 46), 2),
        ("EPSG:4326", "EPSG:4326", 0, (4, 45, 3, 46), 1),
        ("EPSG:4326", "EPSG:4326", 0, (3, float("nan"), 4, 46), 1),
        ("EPSG:4979", "EPSG:4979", 0, (3, 45, 4, 46), 1),
        ("EPSG:32631", "EPSG:4326", 0, (400000, 9900000, 600000, 10100000), 2),
        ("EPSG:32631", "EPSG:4326", 0, (400000, 4000000, 600000, 6000000), 0),
        ("EPSG:32733", "EPSG:4326", 0, (350000, 4200000, 540000, 6100000), 0),
        ("EPSG:32731", "EPSG:4326", 0, (400000, -100000, 600000, 100000), 2),
        ("EPSG:32731", "EPSG:4326", 0, (400000, 9900000, 600000, 10100000), 0),
        ("EPSG:32660", "EPSG:4326", 0, (500000, 7000000, 650000, 8000000), 2),
        ("EPSG:32760", "EPSG:4326", 0, (500000, 2000000, 650000, 3000000), 2),
        ("EPSG:4326", "EPSG:32631", 0, (1, 36, 5, 54), 0),
        ("EPSG:4326", "EPSG:3857", 0, (1, 36, 5, 80), 0),
        ("EPSG:3857", "EPSG:4326", 0, (100000, 4000000, 600000, 15000000), 0),
    ],
)
def test_borrowed_host_rectangle_query(source, target, order, bounds, expected):
    lib = _lib()
    error = _error()
    selected = ct.c_void_p()
    host = ct.c_void_p()
    request = json.dumps({"source": source, "target": target}).encode()
    assert lib.cugeo_proj_resolution_create(request, 0, 0, None,  ct.byref(selected), ct.byref(error)) == 0
    try:
        code = lib.cugeo_proj_host_transform_create(
            selected, order, 0, 0, None,  ct.byref(host), ct.byref(error)
        )
        assert code == 0
    finally:
        lib.cugeo_proj_resolution_release(selected)
    try:
        code = lib.cugeo_proj_host_transform_certify_rectangle(host, *bounds, ct.byref(error))
        assert code == expected
        assert error.code == expected
    finally:
        lib.cugeo_proj_host_transform_release(host)


def selected_host(source, target, order=0, **options):
    with Resolution.resolve(source, target, **options) as selected:
        info = selected.explain()["resolution"]
        error, host = _error(), ct.c_void_p()
        code = _lib().cugeo_proj_host_transform_create(
            selected._live(), order, 0, 0, None,  ct.byref(host), ct.byref(error)
        )
        assert code == 0, (code, error.message)
        return host, info


def inverse_host(host):
    error, inverse = _error(), ct.c_void_p(1)
    code = _lib().cugeo_proj_host_transform_create_inverse(host, 0, 0, None,  ct.byref(inverse), ct.byref(error))
    assert code == 0 and inverse.value, (code, error.message)
    return inverse


def native_rows(host, points, valid=None, layout="strided"):
    count = len(points)
    valid = [True] * count if valid is None else valid
    x, y, ox, oy = [(ct.c_double * (2 * count + 1))() for _ in range(4)]
    for row, point in enumerate(points):
        x[2 * row + 1], y[2 * row + 1] = point
    if layout == "inplace":
        ox, oy = x, y
    if layout == "aos":
        x = y = (ct.c_double * max(2 * count, 2))(*(v for p in points for v in p))
        ox = oy = (ct.c_double * max(2 * count, 2))()
    def buffer(a, axis):
        offset = axis * 8 if layout == "aos" else 8
        return _Buffer(ct.sizeof(_Buffer), 0, ct.cast(a, ct.c_void_p), ct.sizeof(a), offset, 16, count)
    statuses, causes = (ct.c_uint8 * count)(), (ct.c_uint8 * count)()
    def status(a):
        return _Status(ct.sizeof(_Status), 0, a, ct.sizeof(a), 0, 1, count)
    inputs, outputs = (ct.c_uint8 * ((count + 10) // 8))(), (ct.c_uint8 * ((count + 10) // 8))()
    for row, present in enumerate(valid):
        if present:
            inputs[(row + 3) // 8] |= 1 << ((row + 3) % 8)
    bitmap_in = _Bitmap(ct.sizeof(_Bitmap), 0, inputs, ct.sizeof(inputs), 3, count)
    bitmap_out = _Bitmap(ct.sizeof(_Bitmap), 0, outputs, ct.sizeof(outputs), 3, count)
    failures = status(causes)
    io = _Io3d(ct.sizeof(_Io3d), 0, buffer(x, 0), buffer(y, 1), _Buffer(),
               buffer(ox, 0), buffer(oy, 1), _Buffer(), ct.pointer(bitmap_in), ct.pointer(bitmap_out),
               status(statuses), ct.pointer(failures))
    error = _error()
    code = _lib().cugeo_proj_host_transform_3d(host, ct.byref(io), 0, 0, None,  ct.byref(error))
    assert code == 0, (code, error.message)
    return [
        {"xy": [ox[2 * i + (0 if layout == "aos" else 1)], oy[2 * i + 1]],
         "status": statuses[i], "cause": causes[i],
         "valid": bool(outputs[(i + 3) // 8] & (1 << ((i + 3) % 8)))}
        for i in range(count)
    ]


def oracle_rows(definition, points, direction, valid=None):
    proj = runtime_proj()
    context = proj.proj_context_create()
    assert context
    operation = None
    try:
        proj.proj_context_set_enable_network(context, 0)
        operation = proj.proj_create(context, definition.encode())
        assert operation, definition
        rows = []
        for (x, y), present in zip(points, [True] * len(points) if valid is None else valid):
            status = cause = 0
            xy = [math.nan, math.nan]
            if not present:
                status = 1
            elif not all(map(math.isfinite, (x, y))):
                status, cause = 2, 1
            else:
                proj.proj_errno_reset(operation)
                coordinate = proj.proj_trans(operation, direction, PJ_COORD((x, y, 0, math.inf)))
                code = proj.proj_errno(operation)
                if code:
                    status, cause = (3, 2) if code in (2049, 2050) else (4, 5)
                elif not all(map(math.isfinite, coordinate.v[:2])):
                    status, cause = 4, 5
                else:
                    xy = list(coordinate.v[:2])
            rows.append({"xy": xy, "status": status, "cause": cause, "valid": bool(present)})
        return rows
    finally:
        if operation:
            proj.proj_destroy(operation)
        proj.proj_context_destroy(context)


def assert_rows(actual, expected, axes, order):
    if not actual or len(actual) != len(expected):
        raise ValueError("empty or incomplete oracle")
    factors = [axis["unit_to_si"] for axis in axes]
    if order == 0 and axes[0]["direction"] == "north":
        factors.reverse()
    angular = all(axis["unit"] in ("degree", "grad", "radian") for axis in axes)
    for got, want in zip(actual, expected):
        if set(got) != {"xy", "status", "cause", "valid"} or set(want) != set(got):
            raise ValueError("missing or unknown oracle fields")
        if len(got["xy"]) != 2 or len(want["xy"]) != 2:
            raise ValueError("missing coordinate ordinate")
        assert (got["status"], got["cause"], got["valid"]) == (want["status"], want["cause"], want["valid"])
        if want["status"]:
            assert all(math.isnan(v) and struct.unpack("Q", struct.pack("d", v))[0] & (1 << 51) for v in got["xy"])
        else:
            discrepancy = math.hypot(*[(a-b)*f for a, b, f in zip(got["xy"], want["xy"], factors)])
            assert math.isfinite(discrepancy)
            assert discrepancy * (6_400_000 if angular else 1) <= 1e-6


def inverse_cases():
    yield "EPSG:4326", "EPSG:4326", [(3.25, 45.5), (-0.0, 0.0)], 0
    yield "EPSG:32631", "EPSG:32631", [(412345.5, 5123456.25)], 0
    yield "EPSG:3857", "EPSG:3857", [(12345.25, -812345.75)], 0
    yield "EPSG:4326", "EPSG:3857", [(3.25, 45.5), (-73.125, -12.25)], 0
    yield "EPSG:3857", "EPSG:4326", [(412345.5, 5123456.25)], 0
    yield "EPSG:4326", "EPSG:32632", [(48.25, 8.125)], 1
    yield "EPSG:4326", "+proj=utm +zone=32 +datum=WGS84 +units=us-ft +type=crs", [(8.125, 48.25)], 0
    yield "EPSG:4326", "+proj=utm +zone=19 +south +datum=WGS84 +units=ft +axis=neu +type=crs", [(-33.25, -70.125)], 1
    for zone in range(1, 61):
        for south in (False, True):
            crs = f"EPSG:{(32700 if south else 32600)+zone}"
            yield "EPSG:4326", crs, [(-183+6*zone-1.25, -36.25 if south else 48.25), (-183+6*zone, 0)], 0
            yield crs, "EPSG:4326", [(412345.5, 5123456.25), (500000, 10000000 if south else 0)], 0


@pytest.mark.parametrize("source,target,points,order", list(inverse_cases()))
def test_same_selected_inverse_matches_runtime_proj(source, target, points, order):
    host, info = selected_host(source, target, order)
    inverse = None
    definition = info["selected"]["definition" if order else "always_xy_definition"]
    try:
        forward = oracle_rows(definition, points, 1)
        assert_rows(native_rows(host, points), forward, info["target_ordinates"], order)
        assert all(row["status"] == 0 for row in forward)
        inverse = inverse_host(host)
    finally:
        _lib().cugeo_proj_host_transform_release(host)
    try:
        inputs = [row["xy"] for row in forward] + [forward[0]["xy"], (math.nan, 0), (0, math.inf), (0, 0)]
        valid = [True] * (len(inputs)-1) + [False]
        expected = oracle_rows(definition, inputs, -1, valid)
        assert_rows(native_rows(inverse, inputs, valid), expected, info["source_ordinates"], order)
    finally:
        _lib().cugeo_proj_host_transform_release(inverse)


@pytest.mark.parametrize("layout", ["strided", "aos", "inplace"])
def test_inverse_layouts_and_empty_rows(layout):
    host, info = selected_host("EPSG:4326", "EPSG:32632", 1)
    inverse = inverse_host(host)
    _lib().cugeo_proj_host_transform_release(host)
    try:
        points = [(412345.5, 5123456.25), (412345.5, 5123456.25), (math.nan, 0), (0, 0)]
        valid = [True, True, True, False]
        assert_rows(native_rows(inverse, points, valid, layout), oracle_rows(info["selected"]["definition"], points, -1, valid), info["source_ordinates"], 1)
        assert native_rows(inverse, [], [], layout) == []
    finally:
        _lib().cugeo_proj_host_transform_release(inverse)


@pytest.mark.parametrize("target", ["EPSG:4269", "EPSG:32613"])
def test_inverse_retains_original_region(target):
    source = "EPSG:4326" if target == "EPSG:4269" else "EPSG:4269"
    host, info = selected_host(source, target, area_of_interest=(-104, 39, -103, 40))
    inverse = inverse_host(host)
    _lib().cugeo_proj_host_transform_release(host)
    try:
        points = [(-103.5, 39.5), (-102.5, 39.5), (math.nextafter(-104, -math.inf), 39.5)]
        definition = info["selected"]["always_xy_definition"]
        projected = oracle_rows(definition, points, 1)
        assert all(row["status"] == 0 for row in projected)
        inputs = [row["xy"] for row in projected]
        expected = oracle_rows(definition, inputs, -1)
        for row in expected:
            x, y = row["xy"]
            if not (-104 <= x <= -103 and 39 <= y <= 40):
                # PROJ answers the row; the region refuses it.
                row.update(xy=[math.nan, math.nan], status=3, cause=6)
        assert expected[0]["status"] == 0 and expected[1]["status"] == 3
        assert_rows(native_rows(inverse, inputs), expected, info["source_ordinates"], 0)
        error = _error()
        outside = projected[1]["xy"] * 2
        assert _lib().cugeo_proj_host_transform_certify_rectangle(inverse, *outside, ct.byref(error)) == 2
        if target == "EPSG:4269":
            assert _lib().cugeo_proj_host_transform_certify_rectangle(inverse, -103.8, 39.2, -103.2, 39.8, ct.byref(error)) == 0
    finally:
        _lib().cugeo_proj_host_transform_release(inverse)


@pytest.mark.parametrize("source,target,point", [
    ("EPSG:4326", "EPSG:3857", (100000, 21000000)),
    ("EPSG:3857", "EPSG:4326", (3, 86)),
])
def test_inverse_preserves_intermediate_implementation_domain(source, target, point):
    host, info = selected_host(source, target)
    inverse = inverse_host(host)
    _lib().cugeo_proj_host_transform_release(host)
    try:
        expected = oracle_rows(info["selected"]["always_xy_definition"], [point], -1)
        assert expected[0]["status"] == 0
        # PROJ answers the row; the implementation bound refuses it.
        expected[0].update(xy=[math.nan, math.nan], status=3, cause=6)
        assert_rows(native_rows(inverse, [point]), expected, info["source_ordinates"], 0)
        error = _error()
        assert _lib().cugeo_proj_host_transform_certify_rectangle(inverse, *point, *point, ct.byref(error)) == 2
    finally:
        _lib().cugeo_proj_host_transform_release(inverse)


def test_inverse_identity_copies_signed_zero():
    host, _ = selected_host("EPSG:4326", "EPSG:4326")
    inverse = inverse_host(host)
    _lib().cugeo_proj_host_transform_release(host)
    try:
        points = [(-0.0, 0.0), (0.0, -0.0)]
        rows = native_rows(inverse, points)
        for row, point in zip(rows, points):
            assert (row["status"], row["cause"], row["valid"]) == (0, 0, True)
            assert struct.pack("dd", *row["xy"]) == struct.pack("dd", *point)
    finally:
        _lib().cugeo_proj_host_transform_release(inverse)


@pytest.mark.parametrize("source,target,points", [
    ("EPSG:4326", "EPSG:32631", [(500000, -5e-6), (500000, 5e-6), (1e300, 0), (math.ulp(0.0), 0)]),
    ("EPSG:4326", "EPSG:32731", [(500000, 10000000+5e-6), (500000, 10000000-5e-6), (1e300, 0)]),
    ("EPSG:32631", "EPSG:4326", [(362, 45), (-178, 45), (3, 90), (3, 91), (1e300, 0)]),
])
def test_inverse_runtime_domain_edges(source, target, points):
    host, info = selected_host(source, target)
    inverse = inverse_host(host)
    _lib().cugeo_proj_host_transform_release(host)
    try:
        assert_rows(native_rows(inverse, points),
                    oracle_rows(info["selected"]["always_xy_definition"], points, -1),
                    info["source_ordinates"], 0)
    finally:
        _lib().cugeo_proj_host_transform_release(inverse)


def test_inverse_oracle_controls():
    axes = [{"unit_to_si": math.pi/180, "unit": "degree", "direction": name} for name in ("east", "north")]
    row = {"xy": [3, 45], "status": 0, "cause": 0, "valid": True}
    for actual, expected in [([], []), ([{}], [row]), ([row], [{}]),
                             ([row], [row | {"xy": []}]),
                             ([row], [row | {"xy": [3]}])]:
        with pytest.raises(ValueError):
            assert_rows(actual, expected, axes, 0)
    with pytest.raises(AssertionError):
        assert_rows([row], [row | {"xy": [4, 45]}], axes, 0)


def test_inverse_does_not_select_again(tmp_path):
    source = tmp_path / "guard.c"
    source.write_text(r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
static int denied;
static void *cloned_context, *cloned_operation;
static int clone_calls, bad_drop_order;
int inverse_selection_denied(void) { return denied; }
int inverse_clone_live(void) { return cloned_context != 0 || cloned_operation != 0 || bad_drop_order; }
void inverse_clone_reset(void) { clone_calls = 0; }
#define GUARD() do { if (getenv("CUGEO_TEST_INVERSE_RESELECT")) { ++denied; return 0; } } while (0)
void *proj_create_crs_to_crs(void *c, const char *s, const char *t, void *a) {
  GUARD(); typedef void *(*fn)(void *,const char *,const char *,void *);
  return ((fn)dlsym(RTLD_NEXT,"proj_create_crs_to_crs"))(c,s,t,a);
}
void *proj_create_crs_to_crs_from_pj(void *c, const void *s, const void *t, void *a, const char *const *o) {
  GUARD(); typedef void *(*fn)(void *,const void *,const void *,void *,const char *const *);
  return ((fn)dlsym(RTLD_NEXT,"proj_create_crs_to_crs_from_pj"))(c,s,t,a,o);
}
void *proj_create_operations(void *c, const void *s, const void *t, const void *f) {
  GUARD(); typedef void *(*fn)(void *,const void *,const void *,const void *);
  return ((fn)dlsym(RTLD_NEXT,"proj_create_operations"))(c,s,t,f);
}
void *proj_create_operation_factory_context(void *c, const char *a) {
  GUARD(); typedef void *(*fn)(void *,const char *);
  return ((fn)dlsym(RTLD_NEXT,"proj_create_operation_factory_context"))(c,a);
}
void *proj_context_clone(void *c) {
  typedef void *(*fn)(void *);
  void *result = ((fn)dlsym(RTLD_NEXT,"proj_context_clone"))(c);
  if (getenv("CUGEO_TEST_INVERSE_CLONE_FAIL")) cloned_context = result;
  return result;
}
void *proj_clone(void *c, const void *o) {
  const char *failure = getenv("CUGEO_TEST_INVERSE_CLONE_FAIL");
  if (failure && clone_calls++ == atoi(failure)) return 0;
  typedef void *(*fn)(void *,const void *);
  void *result = ((fn)dlsym(RTLD_NEXT,"proj_clone"))(c,o);
  if (failure && !cloned_operation) cloned_operation = result;
  return result;
}
void *proj_destroy(void *o) {
  if (o == cloned_operation) cloned_operation = 0;
  typedef void *(*fn)(void *);
  return ((fn)dlsym(RTLD_NEXT,"proj_destroy"))(o);
}
void *proj_context_destroy(void *c) {
  if (c == cloned_context) {
    if (cloned_operation) bad_drop_order = 1;
    cloned_context = 0;
  }
  typedef void *(*fn)(void *);
  return ((fn)dlsym(RTLD_NEXT,"proj_context_destroy"))(c);
}
''')
    guard = tmp_path / "guard.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-ldl", "-o", str(guard)], check=True)
    code = r'''
import ctypes as ct, os
from test_rectangle import selected_host, inverse_host, native_rows, _error, _lib
from runtime_proj import runtime_proj
proj = ct.CDLL(runtime_proj()._name, mode=ct.RTLD_GLOBAL)
host, info = selected_host("EPSG:4326", "EPSG:32631")
os.environ["CUGEO_TEST_INVERSE_RESELECT"] = "1"
inverse = inverse_host(host)
_lib().cugeo_proj_host_transform_release(host)
error = _error()
assert _lib().cugeo_proj_host_transform_certify_rectangle(inverse, 500000, 4000000, 500000, 6000000, ct.byref(error)) == 0
assert native_rows(inverse, [(500000, 5000000)])[0]["status"] == 0
_lib().cugeo_proj_host_transform_release(inverse)
process = ct.CDLL(None)
assert process.inverse_selection_denied() == 0
selected = ct.c_void_p()
assert _lib().cugeo_proj_resolution_create(b'{"source":"EPSG:4326","target":"EPSG:32631"}', 0, 0, None,  ct.byref(selected), ct.byref(error)) != 0
assert process.inverse_selection_denied() > 0
os.environ.pop("CUGEO_TEST_INVERSE_RESELECT")
host, info = selected_host("EPSG:4326", "EPSG:32631")
for failure in (0, 1):
    process.inverse_clone_reset()
    os.environ["CUGEO_TEST_INVERSE_CLONE_FAIL"] = str(failure)
    inverse = ct.c_void_p(1)
    assert _lib().cugeo_proj_host_transform_create_inverse(host, 0, 0, None,  ct.byref(inverse), ct.byref(error)) == 3
    assert inverse.value is None
    assert process.inverse_clone_live() == 0
    os.environ.pop("CUGEO_TEST_INVERSE_CLONE_FAIL")
    assert native_rows(host, [(3, 45)])[0]["status"] == 0
_lib().cugeo_proj_host_transform_release(host)
'''
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ | {"LD_PRELOAD": str(guard), "PYTHONPATH": os.pathsep.join([os.getcwd(), str(os.path.dirname(__file__))])})
