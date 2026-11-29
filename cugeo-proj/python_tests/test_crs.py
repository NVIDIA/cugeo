# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier CRS values against the independently called runtime PROJ C API."""

import contextlib
import ctypes as ct
import gc
import json
import os
import pathlib
import shlex
import shutil
import re
import subprocess
import sys
from unittest.mock import patch

import pytest

from cugeo.proj import CRS, BufferError, InvalidArgumentError, InvalidCrsError, ProjError, Resolution, UnsupportedError, ResourceLimitError
from cugeo.proj._ffi.library import _error, _lib
from runtime_proj import PJ_COORD, runtime_proj


@pytest.mark.parametrize("name", ("literal chart "+"a"*300000, "地理 café 🛰"*24000), ids=("ascii", "unicode"))
def test_bounded_normalization_complete_literals_and_request_admission(oracle, name):
    import cugeo.proj._crs_preparation as preparation

    proj, context = oracle
    definition = "+proj=tmerc +lat_0=12 +lon_0=19 +k=0.9997 +ellps=GRS80 +units=km +type=crs"
    with owned(oracle, definition) as original:
        mapping = json.loads(proj.proj_as_projjson(context, original, None))
    mapping["name"] = name
    json_text = json.dumps(mapping, ensure_ascii=False)
    with owned(oracle, json_text) as original:
        wkt = proj.proj_as_wkt(context, original, 2, None).decode()
        expected_axes = tuple(axes(oracle, original))
    for input_value in (wkt, json_text, mapping):
        with patch.object(preparation._ENCODER, "iterencode", wraps=preparation._ENCODER.iterencode) as encode:
            with pytest.raises(ResourceLimitError) as failure:
                CRS.from_user_input(input_value, memory_budget_bytes=200000)
            assert failure.value.memory_info["required_bytes"] > 200000
            assert failure.value.memory_info["known_peak_bytes"] is None
            assert encode.call_count == 0, "request was encoded before admission"
        value = CRS.from_user_input(input_value, memory_budget_bytes=32 << 20, retained_input_bytes=4096)
        assert value.name == name
        assert value.to_wkt("WKT2_2019") == wkt
        assert tuple(tuple(getattr(axis, field) for field in axis.__dataclass_fields__) for axis in value.axis_info) == expected_axes
        facts = value.memory_info
        assert facts["retained_input_bytes"] == 4096
        assert 4096 < facts["known_peak_bytes"] <= 32 << 20
        assert facts["retained_bytes"] > 0
        assert facts["opaque_resources_bytes"] is None
        with pytest.raises(TypeError):
            facts["retained_bytes"] = 0
        with pytest.raises(AttributeError):
            value.memory_info = None


@pytest.mark.parametrize("input_value", (4326, "EPSG:4326", {"proj": "longlat", "datum": "WGS84", "no_defs": True}))
def test_bounded_normalization_ordinary_forms_retention_and_identity(oracle, input_value):
    value = CRS.from_user_input(input_value, memory_budget_bytes=1 << 20, retained_input_bytes=8192)
    proj, context = oracle
    with owned(oracle, "EPSG:4326") as expected, owned(oracle, value.to_wkt("WKT2_2019")) as actual:
        # The legacy parameter CRS has longitude/latitude axes.
        criterion = 2 if isinstance(input_value, dict) else 1
        assert proj.proj_is_equivalent_to_with_ctx(context, expected, actual, criterion)
    facts = value.memory_info
    assert facts["known_peak_bytes"] > facts["retained_input_bytes"] == 8192
    assert CRS.from_user_input(value, memory_budget_bytes=1) is value
    assert value.memory_info is facts
    unadmitted = CRS.from_user_input(input_value)
    assert unadmitted.memory_info is None
    with pytest.raises(ResourceLimitError):
        CRS.from_user_input(input_value, memory_budget_bytes=1 << 20, retained_input_bytes=1 << 20)


def test_bounded_foreign_protocol_once_errors_and_known_return_span(oracle):
    proj, context = oracle
    with owned(oracle, "EPSG:4326") as original:
        text = proj.proj_as_wkt(context, original, 2, None).decode()

    class Foreign:
        calls = 0

        def to_wkt(self):
            self.calls += 1
            return text

    foreign = Foreign()
    value = CRS.from_user_input(foreign, memory_budget_bytes=1 << 20)
    assert foreign.calls == 1
    assert value.to_wkt("WKT2_2019") == text
    assert value.memory_info["external_input_bytes"] == sys.getsizeof(text)
    assert value.memory_info["external_resources_bytes"] is None

    class Failing:
        def to_wkt(self):
            raise LookupError("external callback")

    with pytest.raises(LookupError):
        CRS.from_user_input(Failing(), memory_budget_bytes=1 << 20)

    class Invalid:
        def to_wkt(self):
            return 4326

    with pytest.raises(TypeError):
        CRS.from_user_input(Invalid(), memory_budget_bytes=1 << 20)


def test_bounded_metadata_refuses_before_decode_after_admitted_construction():
    import cugeo.proj.crs as owner
    from cugeo.proj._crs_preparation import Preparation
    from cugeo.proj._ffi.structures import _PreparationInfo

    library = _lib()
    create = library.cugeo_proj_crs_create
    query = library.cugeo_proj_crs_info
    request = Preparation.request
    required = []

    def observe_request(preparation, value):
        result = request(preparation, value)
        required.append(preparation.peak)
        return result

    def observe_create(*arguments):
        result = create(*arguments)
        assert result == 0
        required.append(ct.cast(arguments[3], ct.POINTER(_PreparationInfo)).contents.peak_bytes)
        return result

    def observe_info(*arguments):
        result = query(*arguments)
        assert result == 0
        required.append(ct.cast(arguments[3], ct.POINTER(_PreparationInfo)).contents.peak_bytes)
        return result

    with patch.object(Preparation, "request", observe_request), patch.object(library, "cugeo_proj_crs_create", observe_create), patch.object(library, "cugeo_proj_crs_info", observe_info):
        value = CRS.from_user_input(4326, memory_budget_bytes=1 << 20)
    capacity = max(*required, value.memory_info["retained_bytes"])
    assert capacity < value.memory_info["known_peak_bytes"], "metadata guard compared no larger preparation phase"
    with patch.object(library, "cugeo_proj_crs_info", wraps=library.cugeo_proj_crs_info) as info, patch.object(owner.json, "loads", wraps=owner.json.loads) as decode, patch.object(library, "cugeo_proj_crs_release", wraps=library.cugeo_proj_crs_release) as release:
        with pytest.raises(ResourceLimitError):
            CRS.from_user_input(4326, memory_budget_bytes=capacity)
        assert info.call_count > 0, "construction failed before reaching metadata"
        assert decode.call_count == 0, "metadata was decoded before admission"
        assert release.call_count == 1, "failed metadata preparation must release its native owner"
    restored = CRS.from_user_input(4326, memory_budget_bytes=1 << 20)
    assert restored.to_wkt("WKT2_2019") == value.to_wkt("WKT2_2019")


def test_bounded_metadata_completion_failure_releases_before_propagation(oracle):
    from cugeo.proj._crs_preparation import Preparation

    complete = Preparation.retained_metadata
    phases = []

    def observe(preparation, metadata, axes):
        before = preparation.peak
        result = complete(preparation, metadata, axes)
        phases.append((before, preparation.peak))
        return result

    with patch.object(Preparation, "retained_metadata", observe):
        value = CRS.from_user_input(4326, memory_budget_bytes=1 << 20)
    before, peak = phases[-1]
    assert peak > before, "completion control compared no larger preparation phase"
    library = _lib()
    with patch.object(library, "cugeo_proj_crs_release", wraps=library.cugeo_proj_crs_release) as release:
        with pytest.raises(ResourceLimitError) as failure:
            CRS.from_user_input(4326, memory_budget_bytes=peak-1)
        assert failure.value.memory_info["required_bytes"] > peak-1
        assert release.call_count == 1, "rollback must release before returning the live exception"
    restored = CRS.from_user_input(4326, memory_budget_bytes=peak)
    proj, context = oracle
    with owned(oracle, "EPSG:4326") as expected:
        expected_text = proj.proj_as_wkt(context, expected, 2, None).decode()
    assert restored.to_wkt("WKT2_2019") == value.to_wkt("WKT2_2019") == expected_text


@pytest.mark.parametrize("options,expected", (
    ({"memory_budget_bytes": 0}, InvalidArgumentError),
    ({"memory_budget_bytes": -1}, InvalidArgumentError),
    ({"memory_budget_bytes": True}, TypeError),
    ({"retained_input_bytes": -1}, InvalidArgumentError),
    ({"retained_input_bytes": 1.0}, TypeError),
    ({"retained_input_bytes": ct.c_size_t(-1).value}, ResourceLimitError),
    ({"retained_input_bytes": ct.c_size_t(-1).value+1}, InvalidArgumentError),
))
def test_bounded_preparation_option_types(options, expected):
    with pytest.raises(expected):
        CRS.from_user_input(4326, **options)


def test_bounded_projjson_foreign_containers_are_snapshotted_once(oracle):
    proj, context = oracle
    with owned(oracle, "EPSG:4326") as original:
        mapping = json.loads(proj.proj_as_projjson(context, original, None))
        expected = proj.proj_as_wkt(context, original, 2, None).decode()

    class Axes(list):
        calls = 0

        def __iter__(self):
            self.calls += 1
            if self.calls != 1:
                raise AssertionError('foreign sequence was evaluated twice')
            return super().__iter__()

    axes_input = Axes(mapping['coordinate_system']['axis'])
    mapping['coordinate_system']['axis'] = axes_input
    value = CRS.from_user_input(mapping, memory_budget_bytes=1 << 20)
    assert axes_input.calls == 1
    assert value.to_wkt('WKT2_2019') == expected


INPUTS = json.loads((pathlib.Path(__file__).parents[1] / "tests/fixtures/crs_inputs.json").read_text())
DEFINITIONS = tuple(INPUTS["definitions"])
assert DEFINITIONS, "CRS oracle population is empty"


@pytest.fixture(scope="module")
def oracle():
    proj = runtime_proj()
    for name, arguments, result in (
        ("proj_is_equivalent_to_with_ctx", [ct.c_void_p] * 3 + [ct.c_int], ct.c_int),
        ("proj_as_wkt", [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p], ct.c_char_p),
        ("proj_as_proj_string", [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p], ct.c_char_p),
        ("proj_cs_get_axis_count", [ct.c_void_p] * 2, ct.c_int),
        ("proj_get_id_auth_name", [ct.c_void_p, ct.c_int], ct.c_char_p),
        ("proj_get_id_code", [ct.c_void_p, ct.c_int], ct.c_char_p),
    ):
        function = getattr(proj, name)
        function.argtypes, function.restype = arguments, result
    context = proj.proj_context_create()
    assert context, "independent oracle context must exist"
    proj.proj_context_set_enable_network(context, 0)
    assert proj.proj_context_get_database_path(context), "missing oracle database"
    try:
        yield proj, context
    finally:
        proj.proj_context_destroy(context)


@contextlib.contextmanager
def owned(oracle, definition):
    proj, context = oracle
    obj = proj.proj_create(context, definition.encode())
    assert obj, f"oracle cannot parse {definition}"
    try:
        yield obj
    finally:
        proj.proj_destroy(obj)


def axes(oracle, obj):
    proj, context = oracle
    kind = proj.proj_get_type(obj)
    if kind == 19:
        child = proj.proj_get_source_crs(context, obj)
        assert child
        try:
            return axes(oracle, child)
        finally:
            proj.proj_destroy(child)
    if kind == 16:
        result = []
        index = 0
        while child := proj.proj_crs_get_sub_crs(context, obj, index):
            try:
                result.extend(axes(oracle, child))
            finally:
                proj.proj_destroy(child)
            index += 1
        assert index, "compound oracle compared no components"
        return result
    cs = proj.proj_crs_get_coordinate_system(context, obj)
    assert cs
    try:
        count = proj.proj_cs_get_axis_count(context, cs)
        assert count > 0, "axis oracle compared no axes"
        result = []
        for index in range(count):
            fields = [ct.c_char_p() for _ in range(6)]
            factor = ct.c_double()
            assert proj.proj_cs_get_axis_info(context, cs, index, *[ct.byref(v) for v in fields[:3]], ct.byref(factor), *[ct.byref(v) for v in fields[3:]]) == 1
            result.append(tuple(v.value.decode() if v.value else None for v in fields[:3]) + (fields[3].value.decode() if fields[3].value else None, factor.value, *(v.value.decode() if v.value else None for v in fields[4:])))
        return result
    finally:
        proj.proj_destroy(cs)


@pytest.mark.parametrize("definition", DEFINITIONS)
def test_types_axes_exports_and_complete_roundtrip(oracle, definition):
    proj, context = oracle
    value = CRS.from_string(definition)
    with owned(oracle, definition) as original:
        assert tuple(tuple(getattr(axis, name) for name in axis.__dataclass_fields__) for axis in value.axis_info) == tuple(axes(oracle, original))
        for version, dialect in (("WKT1_GDAL", 4), ("WKT2_2015", 0), ("WKT2_2019", 2)):
            exported = proj.proj_as_wkt(context, original, dialect, None)
            supported = False
            if exported:
                with owned(oracle, exported.decode()) as reparsed:
                    supported = bool(proj.proj_is_equivalent_to_with_ctx(context, original, reparsed, 1))
            if supported:
                required = value.to_wkt_into(version=version)
                assert required == len(exported)+1
                storage = bytearray([197])*(required+2)
                assert value.to_wkt_into(memoryview(storage)[1:-1], version=version) == required
                assert storage == b'\xc5'+exported+b'\0\xc5'
                with owned(oracle, value.to_wkt(version)) as actual:
                    assert proj.proj_is_equivalent_to_with_ctx(context, original, actual, 1) == 1
            else:
                with pytest.raises(UnsupportedError):
                    value.to_wkt(version)
                with pytest.raises(UnsupportedError):
                    value.to_wkt_into(version=version)
        for output in (json.dumps(value.to_dict(projjson=True)), value.to_string()):
            with owned(oracle, output) as actual:
                assert proj.proj_is_equivalent_to_with_ctx(context, original, actual, 1) == 1
        expected_proj4 = proj.proj_as_proj_string(context, original, 0, None)
        if expected_proj4:
            assert value.to_proj4() == expected_proj4.decode()
            mapping = value.to_dict()
            parameters = dict(token.removeprefix("+").split("=", 1) if "=" in token
                              else (token.removeprefix("+"), True)
                              for token in shlex.split(expected_proj4.decode()))
            parameters.pop("type", None)
            assert mapping.keys() == parameters.keys()
            for key, expected in parameters.items():
                actual = mapping[key]
                if isinstance(actual, (int, float)) and not isinstance(actual, bool):
                    assert actual == float(expected)
                else:
                    assert actual == expected
        else:
            with pytest.raises(UnsupportedError):
                value.to_proj4()
            with pytest.raises(UnsupportedError):
                value.to_dict()


@pytest.mark.parametrize("name", ("declared chart " + "a"*300000, "地理 café 🛰"*24000))
def test_wkt_into_large_literal_non_authority_crs(oracle, name):
    proj, context = oracle
    definition = "+proj=tmerc +lat_0=12 +lon_0=19 +k=0.9997 +x_0=23456 +y_0=-789 +ellps=GRS80 +units=km +type=crs"
    with owned(oracle, definition) as original:
        text = proj.proj_as_wkt(context, original, 2, None).decode()
    before, _, tail = text.partition('"')
    _, _, tail = tail.partition('"')
    text = before+'"'+name+'"'+tail
    value = CRS.from_wkt(text)
    with owned(oracle, text) as original:
        for version, dialect in ((None, 4), ("WKT1_GDAL", 4), ("WKT2_2015", 0), ("WKT2_2019", 2)):
            expected = proj.proj_as_wkt(context, original, dialect, None)
            assert expected and name.encode() in expected
            required = value.to_wkt_into(version=version)
            assert required == len(expected)+1
            storage = bytearray([197])*(required+2)
            for size in (0, 1, required-1):
                with pytest.raises(BufferError):
                    value.to_wkt_into(memoryview(storage)[1:1+size], version=version)
                assert storage == bytes([197])*(required+2)
            assert value.to_wkt_into(memoryview(storage)[1:-1], version=version) == required
            assert storage == b'\xc5'+expected+b'\0\xc5'
            assert value.to_wkt(version).encode() == expected
            with owned(oracle, bytes(storage[1:-2]).decode()) as exported:
                assert proj.proj_is_equivalent_to_with_ctx(context, original, exported, 1) == 1
    del value
    gc.collect()
    assert storage[1:-2] == expected


def test_wkt_into_invalid_storage_and_dialects_preserve_canaries():
    value = CRS.from_epsg(32631)
    required = value.to_wkt_into()
    storage = bytearray([197])*(required+2)
    for target in (bytes(storage), memoryview(storage).toreadonly(), memoryview(storage)[::2]):
        with pytest.raises(InvalidArgumentError):
            value.to_wkt_into(target)
        assert storage == bytes([197])*(required+2)
    with pytest.raises(TypeError):
        value.to_wkt_into(object())
    for dialect, error in (("WKT1_ESRI", InvalidArgumentError), (2, TypeError)):
        with pytest.raises(error):
            value.to_wkt_into(storage, version=dialect)
        assert storage == bytes([197])*(required+2)


@pytest.mark.parametrize("left,right", (
    ("EPSG:4326", "OGC:CRS84"), ("EPSG:4326", "EPSG:6318"),
    ("EPSG:7911", "EPSG:7912"), ("EPSG:4326", "EPSG:4979"),
    ("EPSG:7405", "EPSG:27700"),
    (DEFINITIONS[10], "+proj=longlat +ellps=clrk66 +towgs84=1,2,3 +type=crs"),
    ("EPSG:32631", "+proj=utm +zone=31 +datum=WGS84 +type=crs"),
))
def test_semantic_equality_not_identification_or_spelling(oracle, left, right):
    proj, context = oracle
    with owned(oracle, left) as a, owned(oracle, right) as b:
        expected = bool(proj.proj_is_equivalent_to_with_ctx(context, a, b, 1))
    assert (CRS.from_string(left) == right) is expected
    assert (CRS.from_string(left) != right) is not expected


def test_all_constructors_and_copy_lifetimes(oracle):
    projected = CRS.from_epsg(32631)
    for value in (
        CRS.from_epsg("32631"), CRS.from_authority("EPSG", 32631),
        CRS.from_string("EPSG:32631"), CRS.from_wkt(projected.wkt),
        CRS.from_proj4("+proj=utm +zone=31 +datum=WGS84"),
        CRS(proj="utm", zone=31, datum="WGS84"),
        CRS.from_dict({"proj": "utm", "zone": 32}, zone=31, datum="WGS84"),
        CRS.from_dict(projected.to_dict(projjson=True)),
        CRS.from_string(json.dumps({"proj": "utm", "zone": 31, "datum": "WGS84"})),
    ):
        assert value == projected
    assert CRS.from_user_input(projected) is projected
    mapping = projected.to_dict(projjson=True)
    copied = CRS.from_dict(mapping)
    mapping.clear()
    del projected
    gc.collect()
    assert copied.to_epsg() == 32631
    compound = CRS.from_epsg(7405)
    children = compound.sub_crs_list
    del compound
    gc.collect()
    assert len(children) == 2
    assert children[0] == "EPSG:27700"
    assert children[1] == "EPSG:5701"
    bound = CRS.from_string(DEFINITIONS[10])
    source, target = bound.source_crs, bound.target_crs
    del bound
    gc.collect()
    assert source.type_name == "Geographic 2D CRS"
    assert target.type_name == "Geographic 2D CRS"
    assert CRS.from_authority("ESRI", 54009).is_projected
    assert CRS.from_dict(init="epsg:4326").is_geographic


def test_protocol_types_errors_immutability_and_unhashability():
    crs = CRS.from_epsg(4326)
    class Foreign:
        def to_wkt(self):
            return crs.wkt
    assert crs == Foreign()
    assert CRS.from_user_input(Foreign()) == crs
    class Fault:
        def to_wkt(self):
            raise RuntimeError("foreign failure")
    for call in (CRS.from_user_input, crs.equals):
        with pytest.raises(RuntimeError):
            call(Fault())
    class Wrong:
        def to_wkt(self):
            return 4326
    with pytest.raises(TypeError):
        CRS.from_user_input(Wrong())
    assert crs != Wrong()
    for invalid in (None, True, object(), [], "", "not-a-crs", -1, 0):
        assert not crs.equals(invalid)
    for call in (hash, lambda c: {c}, lambda c: {c: 1}):
        with pytest.raises(TypeError):
            call(crs)
    with pytest.raises(AttributeError):
        crs.name = "changed"
    with pytest.raises(AttributeError):
        crs.axis_info[0].name = "changed"
    fresh = crs.to_dict(projjson=True)
    fresh.clear()
    assert crs.to_dict(projjson=True)
    for threshold in (-1, 101):
        with pytest.raises(InvalidArgumentError):
            crs.to_epsg(threshold)
    for threshold in (True, 70.0, "70"):
        with pytest.raises(TypeError):
            crs.to_authority(threshold)
    for code in (0, -1, "-1", "abc"):
        with pytest.raises(InvalidArgumentError):
            CRS.from_epsg(code)
    for value in (True, 4326.0, None):
        with pytest.raises(TypeError):
            CRS.from_epsg(value)
    with pytest.raises(InvalidArgumentError):
        crs.to_wkt("WKT1_ESRI")
    with pytest.raises(TypeError):
        crs.to_wkt(2)
    with pytest.raises(TypeError):
        CRS.from_dict(proj="utm", zone=[])


@pytest.mark.parametrize("definition", ("", "EPSG:999999999", "+proj=not_real", "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad", '{"type":"crs"}', 'GEOGCRS["incomplete"]'))
def test_invalid_definitions(definition):
    with pytest.raises(InvalidCrsError):
        CRS.from_string(definition)


def test_empty_constructors_are_invalid():
    for call in (CRS, CRS.from_dict, lambda: CRS.from_dict({})):
        with pytest.raises(InvalidCrsError):
            call()


def test_coordinate_metadata_is_unsupported():
    with pytest.raises(UnsupportedError):
        CRS.from_string("EPSG:9989@2020.0")
    with pytest.raises(UnsupportedError):
        _ = CRS.from_epsg(4326) == "EPSG:9989@2020.0"


@pytest.mark.parametrize("definition", (
    "WGS84", "WGS 84", "NAD83(2011)",
    "urn:ogc:def:crs,crs:EPSG::27700,crs:EPSG::5701",
    "http://www.opengis.net/def/crs/EPSG/0/4326",
))
def test_valid_text_outside_finite_scope_is_unsupported(oracle, definition):
    proj, _ = oracle
    with owned(oracle, definition) as reference:
        assert proj.proj_get_type(reference) in (12, 16)
    with pytest.raises(UnsupportedError):
        CRS.from_string(definition)
    with pytest.raises(UnsupportedError):
        _ = CRS.from_epsg(4326) == definition


def test_authority_shortening_preserves_full_semantics(oracle):
    proj, context = oracle
    definition = "+proj=longlat +datum=potsdam +type=crs"
    value = CRS.from_string(definition)
    candidate = value.to_authority()
    assert candidate is not None, "control must offer a plausible authority"
    with owned(oracle, definition) as original, owned(oracle, ":".join(candidate)) as identified:
        assert proj.proj_is_equivalent_to_with_ctx(context, original, identified, 1) == 0
        with owned(oracle, value.to_string()) as exported:
            assert proj.proj_is_equivalent_to_with_ctx(context, original, exported, 1) == 1
    assert CRS.from_epsg(4326).to_string() == "EPSG:4326"
    assert CRS.from_epsg(32631).to_string() == "EPSG:32631"


def test_missing_database_is_availability_failure(tmp_path):
    env = os.environ | {"PROJ_DATA": str(tmp_path), "PROJ_LIB": str(tmp_path)}
    code = '''
from cugeo.proj import CRS, ProjError
try:
    CRS.from_string("EPSG:4326")
except ProjError:
    pass
else:
    raise AssertionError("unavailable database was not PROJ_ERROR")
'''
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_equality_preserves_database_failure(tmp_path):
    code = '''
import os, sys
from cugeo.proj import CRS, ProjError
value = CRS.from_epsg(4326)
os.environ.update(PROJ_DATA=sys.argv[1], PROJ_LIB=sys.argv[1])
for other in ("EPSG:4326", "WGS84", "invalid CRS text"):
    try:
        value == other
    except ProjError:
        pass
    else:
        raise AssertionError("comparison swallowed database failure")
'''
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def test_geographic_projected_and_other_units():
    for code in (4326, 6318):
        value = CRS.from_epsg(code)
        assert value.is_geographic and not value.is_projected
        assert value.linear_units == "unknown"
        assert value.units_factor == (value.axis_info[0].unit_name, value.axis_info[0].unit_conversion_factor)
        with pytest.raises(UnsupportedError):
            _ = value.linear_units_factor
    for code in (32631, 7405):
        value = CRS.from_epsg(code)
        assert value.is_projected and not value.is_geographic
        assert value.units_factor == value.linear_units_factor
    for code in (4978, 5703):
        value = CRS.from_epsg(code)
        assert not value.is_geographic and not value.is_projected
        with pytest.raises(UnsupportedError):
            _ = value.units_factor


def test_caller_buffers_outputs_and_native_ownership():
    lib, error = _lib(), _error()
    handle = ct.c_void_p(1)
    request = ct.create_string_buffer(b'{"format":"authority","authority":"EPSG","code":"4326"}')
    assert lib.cugeo_proj_crs_create(request, 0, 0, None, ct.byref(handle), ct.byref(error)) == 0
    request.value = b'{}'
    required = ct.c_size_t()
    child = ct.c_void_p(1)
    try:
        assert lib.cugeo_proj_crs_export(handle, 2, None, 0, ct.byref(required), ct.byref(error)) == 0
        output = ct.create_string_buffer(required.value)
        short = ct.create_string_buffer(b"sentinel")
        assert lib.cugeo_proj_crs_export(handle, 2, short, len(short), ct.byref(required), ct.byref(error)) == 4
        assert short.value == b"sentinel"
        assert lib.cugeo_proj_crs_export(handle, 2, output, len(output), ct.byref(required), ct.byref(error)) == 0
        assert lib.cugeo_proj_crs_component(handle, 0, 0, ct.byref(child), ct.byref(error)) == 0
        assert not child.value
        equal = ct.c_uint32(99)
        assert lib.cugeo_proj_crs_equals(handle, None, 0, ct.byref(equal), ct.byref(error)) == 1
        assert equal.value == 0
    finally:
        lib.cugeo_proj_crs_release(handle)
    assert CRS.from_wkt(output.value.decode()).to_epsg() == 4326
    assert lib.cugeo_proj_crs_create(b'{"format":"definition","value":"bad"}', 0, 0, None, ct.byref(child), ct.byref(error)) == 9
    assert not child.value
    error.abi_size = 0
    child = ct.c_void_p(1)
    assert lib.cugeo_proj_crs_create(request, 0, 0, None, ct.byref(child), ct.byref(error)) == 1
    assert not child.value


@pytest.mark.parametrize("parameters", (
    {"unused_parameter": 42},
    {"unused_flag": True, "omitted_flag": False},
    {"no_defs": True},
))
def test_constructor_parameters_follow_proj_including_ignored_keys(oracle, parameters):
    proj, context = oracle
    mapping = {"proj": "utm", "zone": 31, "datum": "WGS84", **parameters}
    tokens = []
    for key, value in mapping.items():
        if value is True:
            tokens.append(f"+{key}")
        elif value is not False:
            tokens.append(f"+{key}={value}")
    definition = " ".join(tokens)
    with owned(oracle, definition + " +type=crs") as reference:
        for value in (
            CRS(**mapping), CRS.from_dict(mapping),
            CRS.from_string(json.dumps(mapping)), CRS.from_proj4(definition),
        ):
            with owned(oracle, value.to_wkt("WKT2_2019")) as actual:
                assert proj.proj_is_equivalent_to_with_ctx(context, reference, actual, 1) == 1


def test_unknown_method_options_are_not_constructor_parameters():
    value = CRS.from_epsg(4326)
    for method in (value.to_wkt, value.to_dict, value.to_authority, value.to_epsg):
        with pytest.raises(TypeError):
            method(unused_parameter=42)
    with pytest.raises(InvalidCrsError):
        CRS.from_dict(type="crs")


def test_missing_names_and_identifiers_are_not_guessed(oracle):
    definition = DEFINITIONS[-1]
    value = CRS.from_wkt(definition)
    with owned(oracle, definition) as reference:
        expected = axes(oracle, reference)
    assert value.name is None
    assert value.to_authority() is None and value.to_epsg() is None
    assert all(axis.name is None and axis.abbrev is None for axis in value.axis_info)
    assert all(axis.unit_auth_code is None and axis.unit_code is None for axis in value.axis_info)
    assert [(a.unit_name, a.unit_conversion_factor) for a in value.axis_info] == [(a[3], a[4]) for a in expected]
    for field in ("linear_units", "linear_units_factor", "units_factor"):
        with pytest.raises(UnsupportedError):
            getattr(value, field)


def test_foreign_wkt_is_called_once_and_transform_retains_the_definition(oracle):
    import weakref
    from cugeo.proj import Transformer

    calls = []
    class Foreign:
        def to_wkt(self):
            calls.append(True)
            return CRS.from_epsg(4326).wkt
    value = CRS.from_user_input(Foreign())
    assert len(calls) == 1
    reference = weakref.ref(value)
    transformer = Transformer.from_crs(value, CRS.from_epsg(32631))
    del value
    gc.collect()
    assert reference() is None
    try:
        proj, context = oracle
        operation = proj.proj_create_crs_to_crs(context, b"EPSG:4326", b"EPSG:32631", None)
        assert operation
        normalized = proj.proj_normalize_for_visualization(context, operation)
        assert normalized
        try:
            expected = proj.proj_trans(normalized, 1, PJ_COORD((3.0, 50.0, 0.0, 0.0)))
            actual = transformer.transform([3.0], [50.0])
            assert actual[0][0] == pytest.approx(expected.v[0], abs=1e-6)
            assert actual[1][0] == pytest.approx(expected.v[1], abs=1e-6)
        finally:
            proj.proj_destroy(normalized)
            proj.proj_destroy(operation)
    finally:
        transformer.close()


def test_host_payload_discovery_and_unloadable_payload(tmp_path):
    from cugeo.proj import native_library_path

    assert native_library_path().is_file()
    code = '''
import sys
from cugeo.proj import CRS, native_library_path
assert 'cupy' not in sys.modules
try:
    CRS.from_epsg(4326)
except ImportError:
    pass
else:
    raise AssertionError("unloadable payload did not raise ImportError")
'''
    subprocess.run([sys.executable, "-c", code], env=os.environ | {"CUGEO_PROJ_LIBRARY": str(tmp_path / "absent.so")}, check=True)


def test_coordinate_metadata_wrappers_are_not_unwrapped(oracle):
    proj, context = oracle
    with owned(oracle, "EPSG:9989@2020.0") as metadata:
        assert proj.proj_get_type(metadata) == 29
        json_text = proj.proj_as_projjson(context, metadata, None).decode()
        wkt_text = proj.proj_as_wkt(context, metadata, 2, None).decode()
    for call, value in ((CRS.from_dict, json.loads(json_text)), (CRS.from_wkt, wkt_text)):
        with pytest.raises(UnsupportedError):
            call(value)


def test_dynamic_datum_reference_epoch_is_part_of_semantic_equality(oracle):
    proj, context = oracle
    original = CRS.from_epsg(7912)
    changed = original.to_dict(projjson=True)
    changed["datum"]["frame_reference_epoch"] += 1
    with owned(oracle, original.to_wkt("WKT2_2019")) as left, owned(oracle, json.dumps(changed)) as right:
        expected = bool(proj.proj_is_equivalent_to_with_ctx(context, left, right, 1))
    assert original.equals(changed) is expected


def test_native_identification_thresholds_follow_runtime_order(oracle):
    proj, context = oracle
    for name, arguments, restype in (
        ("proj_identify", [ct.c_void_p, ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.POINTER(ct.POINTER(ct.c_int))], ct.c_void_p),
        ("proj_int_list_destroy", [ct.POINTER(ct.c_int)], None),
    ):
        function = getattr(proj, name)
        function.argtypes, function.restype = arguments, restype
    for definition in DEFINITIONS:
        value = CRS.from_string(definition)
        with owned(oracle, definition) as reference:
            for authority in (None, b"EPSG"):
                confidence = ct.POINTER(ct.c_int)()
                matches = proj.proj_identify(context, reference, authority, None, ct.byref(confidence))
                assert matches, "identification oracle failed"
                try:
                    candidates = []
                    for index in range(proj.proj_list_get_count(matches)):
                        candidate = proj.proj_list_get(context, matches, index)
                        assert candidate
                        try:
                            auth = proj.proj_get_id_auth_name(candidate, 0)
                            code = proj.proj_get_id_code(candidate, 0)
                            if auth and code:
                                candidates.append((confidence[index], auth.decode(), code.decode()))
                        finally:
                            proj.proj_destroy(candidate)
                    for threshold in (0, 70, 100):
                        first = next(((a, c) for score, a, c in candidates if score >= threshold), None)
                        if authority is None:
                            assert value.to_authority(threshold) == first
                        else:
                            assert value.to_epsg(threshold) == (int(first[1]) if first else None)
                finally:
                    proj.proj_list_destroy(matches)
                    proj.proj_int_list_destroy(confidence)


def test_selected_library_without_required_symbols_is_an_import_error():
    selected = runtime_proj()._name
    assert pathlib.Path(selected).is_file(), "qualification requires a real incompatible payload"
    code = '''
from cugeo.proj import CRS
try:
    CRS.from_epsg(4326)
except ImportError as error:
    assert isinstance(error.__cause__, AttributeError)
else:
    raise AssertionError("incompatible selected library did not raise ImportError")
'''
    subprocess.run([sys.executable, "-c", code], env=os.environ | {"CUGEO_PROJ_LIBRARY": selected}, check=True)


def test_epsg_decimal_strings_do_not_depend_on_python_integer_digit_limits():
    assert CRS.from_epsg("+0004326").to_epsg() == 4326
    with pytest.raises(InvalidCrsError):
        CRS.from_epsg("9" * 5000)


@pytest.mark.parametrize("create", (
    CRS.from_epsg, lambda code: CRS.from_authority("EPSG", code), CRS.from_user_input,
    lambda code: Resolution.resolve(code, 4326),
))
def test_integer_codes_do_not_depend_on_python_integer_digit_limits(create):
    huge = 10**5000
    with pytest.raises(InvalidCrsError):
        create(huge)


def test_large_integer_code_equality_and_numeric_errors():
    huge = 10**5000
    assert not CRS.from_epsg(4326).equals(huge)
    with pytest.raises(InvalidArgumentError):
        CRS.from_epsg(-huge)
    with pytest.raises(InvalidCrsError):
        CRS.from_authority("EPSG", -huge)


def test_large_integer_proj_parameter_marshalling_uses_native_parser(oracle):
    proj, context = oracle
    with owned(oracle, "+proj=longlat +datum=WGS84 +type=crs +unused=" + "1" + "0" * 5000) as reference:
        value = CRS.from_dict(proj="longlat", datum="WGS84", unused=10**5000)
        with owned(oracle, value.to_wkt("WKT2_2019")) as actual:
            assert proj.proj_is_equivalent_to_with_ctx(context, reference, actual, 1) == 1


def test_selected_relative_library_survives_directory_change(tmp_path):
    from cugeo.proj import native_library_path
    selected = native_library_path().resolve()
    code = '''
import ctypes, os, pathlib, sys
from cugeo.proj import CRS, built_with_cuda, native_library_path
value = CRS.from_epsg(4326)
os.chdir(sys.argv[1])
selected = native_library_path()
assert selected.is_file()
assert selected.samefile(sys.argv[2])
consumer = ctypes.CDLL(str(selected))
assert consumer.cugeo_proj_built_with_cuda() == int(built_with_cuda())
assert value.to_epsg() == 4326
'''
    subprocess.run([sys.executable, "-c", code, str(tmp_path), str(selected)],
                   env=os.environ | {"CUGEO_PROJ_LIBRARY": os.path.relpath(selected)}, check=True)


def test_incompatible_cpp_client_refuses_before_plan_creation(tmp_path):
    root = pathlib.Path(__file__).parents[1]
    include = tmp_path / "include"
    shutil.copytree(root / "include", include)
    header = include / "cugeo/proj/proj.h"
    text = header.read_text()
    match = re.search(r"#define CUGEO_PROJ_ABI_VERSION (\d+)u", text)
    assert match
    header.write_text(text.replace(match[0], f"#define CUGEO_PROJ_ABI_VERSION {int(match[1]) + 1}u"))
    source = tmp_path / "client.cpp"
    source.write_text("""#include <cugeo/proj/transform.hpp>
int main() {
  try { auto plan = cugeo::proj::plan::from_epsg(4326, 32631); }
  catch (const cugeo::proj::error& error) {
    return error.code() == cugeo::proj::error_code::unsupported ? 0 : 2;
  }
  return 1;
}
""")
    library = pathlib.Path(_lib()._name).resolve()
    executable = tmp_path / "client"
    subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I" + str(include),
                    str(source), str(library), "-Wl,-rpath," + str(library.parent),
                    "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
