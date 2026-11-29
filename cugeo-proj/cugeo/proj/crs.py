# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable, complete CRS values interpreted by the selected native PROJ service."""

from __future__ import annotations

import ctypes as ct
import json
import sys
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ._ffi.library import _check, _error, _integer_text, _lib, _string_call
from .errors import InvalidArgumentError, InvalidCrsError, UnsupportedError, ResourceLimitError
from ._crs_preparation import Preparation, _count
from .execution import _refuse_copy


def _prepared_check(code, error, preparation):
    try:
        _check(code, error)
    except ResourceLimitError as failure:
        failure.memory_info = preparation.info(admitted=False)
        raise


@dataclass(frozen=True, slots=True)
class AxisInfo:
    """Declared axis metadata; SI factors convert angles to radians, lengths to metres."""

    name: str | None
    abbrev: str | None
    direction: str | None
    unit_name: str | None
    unit_conversion_factor: float | None
    unit_auth_code: str | None
    unit_code: str | None


def _text(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _threshold(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("confidence_threshold must be an integer")
    if not 0 <= value <= 100:
        raise InvalidArgumentError("confidence_threshold must be in 0..100")
    return value


class CRS:
    """Owned CRS with declared axes, datum and components preserved.

    Construction and native queries require a loadable cugeo-proj payload and
    PROJ database. The host payload needs no CUDA. Calls on one value require
    caller serialization, including comparisons; copied metadata is immutable.
    """

    __slots__ = ("__handle", "__library", "__metadata", "__memory_info", "__weakref__")
    # Revisit only after an equality-consistent upstream hash includes cross-type
    # comparisons: https://github.com/rasterio/rasterio/issues/3677
    __hash__ = None
    __reduce_ex__ = _refuse_copy

    def __new__(cls, initialdata=None, **kwargs):
        return cls.from_dict(initialdata, **kwargs)

    def __init__(self, initialdata=None, **kwargs):
        pass

    def __setattr__(self, name, value):
        raise AttributeError("CRS is immutable")

    def __delattr__(self, name):
        raise AttributeError("CRS is immutable")

    @classmethod
    def _adopt(cls, library, handle, preparation=None):
        finalizer = None
        try:
            preparation = preparation or Preparation(None, 0)
            required, facts, error = ct.c_size_t(), preparation.facts(), _error()
            limit = preparation.limit or 0
            owner_controls = preparation.owner_controls(cls)
            code = library.cugeo_proj_crs_info(handle, limit, preparation.current,
                ct.byref(facts), None, 0, ct.byref(required), ct.byref(error))
            preparation.native_facts(facts)
            _prepared_check(code, error, preparation)
            controls = sys.getsizeof(bytearray())+required.value+1
            preparation.retain(controls)
            output = bytearray(required.value)
            storage = ct.c_char.from_buffer(output)
            objects = preparation.metadata(required.value, facts.metadata_axis_count)
            code = library.cugeo_proj_crs_info(handle, limit, preparation.current,
                ct.byref(facts), ct.byref(storage), len(output), ct.byref(required), ct.byref(error))
            preparation.native_facts(facts)
            _prepared_check(code, error, preparation)
            metadata = json.loads(ct.string_at(ct.byref(storage), required.value-1))
            preparation.retain(objects)
            del storage, output
            preparation.release(controls)
            value = object.__new__(cls)
            object.__setattr__(value, "_CRS__handle", handle)
            object.__setattr__(value, "_CRS__library", library)
            finalizer = weakref.finalize(value, library.cugeo_proj_crs_release, handle)
            metadata["axis_info"] = tuple(AxisInfo(**axis) for axis in metadata["axis_info"])
            if metadata["horizontal_unit"] is not None:
                metadata["horizontal_unit"] = tuple(metadata["horizontal_unit"])
            object.__setattr__(value, "_CRS__metadata", MappingProxyType(metadata))
            retained = preparation.native_retained+preparation.construction_retained+owner_controls+preparation.retained_metadata(metadata, len(metadata['axis_info']))
            object.__setattr__(value, "_CRS__memory_info", preparation.info(retained_result=retained))
            return value
        except BaseException:
            if finalizer is None:
                library.cugeo_proj_crs_release(handle)
            else:
                finalizer()
            raise

    @classmethod
    def _create(cls, _preparation=None, **request):
        preparation = _preparation or Preparation(None, 0)
        try:
            payload, charge = preparation.request(request)
        except ValueError as error:
            raise InvalidCrsError(f"CRS mapping cannot be encoded: {error}") from error
        library = _lib()
        handle = ct.c_void_p()
        error = _error()
        facts = preparation.facts()
        storage = ct.c_char.from_buffer(payload)
        before = preparation.current
        code = library.cugeo_proj_crs_create(ct.byref(storage), preparation.limit or 0,
            preparation.current, ct.byref(facts), ct.byref(handle), ct.byref(error))
        preparation.native_facts(facts)
        _prepared_check(code, error, preparation)
        preparation.native_retained = preparation.current-before
        del storage, payload
        preparation.release(charge)
        del facts, error, request
        return cls._adopt(library, handle, preparation)

    @classmethod
    def from_epsg(cls, code):
        """Resolve a positive integer or decimal integer string in the runtime database."""
        if isinstance(code, bool) or not isinstance(code, (int, str)):
            raise TypeError("EPSG code must be an integer or decimal integer string")
        if isinstance(code, str):
            digits = code[1:] if code[:1] in ("+", "-") else code
            if not digits or not digits.isascii() or not digits.isdecimal():
                raise InvalidArgumentError("EPSG code must be a positive decimal integer")
            if code.startswith("-") or not digits.strip("0"):
                raise InvalidArgumentError("EPSG code must be positive")
            return cls.from_authority("EPSG", digits.lstrip("0"))
        if code <= 0:
            raise InvalidArgumentError("EPSG code must be positive")
        return cls.from_authority("EPSG", code)

    @classmethod
    def from_authority(cls, auth_name, code):
        """Resolve an authority name and integer/string code without guessing CRS kind."""
        _text(auth_name, "authority")
        if isinstance(code, bool) or not isinstance(code, (int, str)):
            raise TypeError("authority code must be an integer or string")
        return cls._create(format="authority", authority=auth_name,
                           code=_integer_text(code) if isinstance(code, int) else code)

    @classmethod
    def from_wkt(cls, wkt):
        """Copy WKT1/WKT2 CRS text. Coordinate metadata with an epoch is unsupported."""
        return cls._create(format="wkt", value=_text(wkt, "WKT"))

    @classmethod
    def from_proj4(cls, text):
        """Parse PROJ CRS parameters, supplying CRS interpretation if type is absent."""
        return cls._create(format="proj4", value=_text(text, "PROJ text"))

    @classmethod
    def from_dict(cls, initialdata=None, **kwargs):
        """Copy PROJ parameters or PROJJSON; keyword values override mapping keys."""
        return cls._from_dict(initialdata, kwargs, Preparation(None, 0))

    @classmethod
    def _from_dict(cls, initialdata, kwargs, preparation):
        if initialdata is not None and not isinstance(initialdata, Mapping):
            raise TypeError("initialdata must be a mapping")
        mapping = preparation.mapping({} if initialdata is None else initialdata)
        for key in kwargs:
            preparation.check(2*sys.getsizeof({0: None})*(len(mapping)+1))
            mapping[key] = kwargs[key]
        if not all(isinstance(key, str) for key in mapping):
            raise TypeError("CRS mapping keys must be strings")
        if "proj" in mapping or "init" in mapping:
            if not all(isinstance(value, (str, int, float, bool)) for value in mapping.values()):
                raise TypeError("PROJ parameters require scalar string/number/boolean values")
            for key, value in mapping.items():
                if isinstance(value, int) and not isinstance(value, bool):
                    converted = preparation.integer(value, _integer_text)
                    mapping[key] = converted
        else:
            try:
                mapping = preparation.json_snapshot(mapping)
            except ValueError as error:
                raise InvalidCrsError(f"CRS mapping cannot be encoded: {error}") from error
        return cls._create(_preparation=preparation, format="mapping", value=mapping)

    @classmethod
    def from_string(cls, text):
        """Parse admitted authority, WKT, PROJ parameters or JSON mapping text."""
        return cls._create(format="definition", value=_text(text, "CRS text"))

    @classmethod
    def from_user_input(cls, value, *, memory_budget_bytes=None, retained_input_bytes=0):
        """Normalize a CRS, EPSG integer, string, mapping or foreign to_wkt protocol.

        An existing canonical CRS is returned unchanged. Foreign to_wkt is called
        once; its exceptions propagate and its result must be text.
        """
        if isinstance(value, CRS):
            if memory_budget_bytes is not None:
                _count(memory_budget_bytes, 'memory_budget_bytes', positive=True)
            _count(retained_input_bytes, 'retained_input_bytes')
            if memory_budget_bytes is not None and retained_input_bytes > memory_budget_bytes:
                raise ResourceLimitError('Retained inputs exceed CRS preparation capacity')
            return value
        preparation = Preparation(memory_budget_bytes, retained_input_bytes)
        if isinstance(value, bool):
            raise TypeError("boolean is not a CRS")
        if isinstance(value, int):
            if value <= 0:
                raise InvalidArgumentError("EPSG code must be positive")
            return cls._create(_preparation=preparation, format="authority", authority="EPSG",
                code=preparation.integer(value, _integer_text))
        if isinstance(value, str):
            return cls._create(_preparation=preparation, format="definition", value=value)
        if isinstance(value, Mapping):
            return cls._from_dict(value, {}, preparation)
        method = getattr(value, "to_wkt", None)
        if not callable(method):
            raise TypeError("CRS input must be a CRS, EPSG integer, string, mapping or to_wkt object")
        definition = _text(method(), "to_wkt() result")
        preparation.external = str.__sizeof__(definition)
        return cls._create(_preparation=preparation, format="wkt", value=definition)

    @property
    def memory_info(self):
        """Read-only bounded preparation facts, or None for unadmitted values.

        Facts describe creation, including supplied retained bytes and known
        peak requests; opaque PROJ allocations remain unknown. Reusing this
        value does not attribute historical preparation to the new operation.
        """
        return self.__memory_info

    @property
    def name(self):
        return self.__metadata["name"]

    @property
    def type_name(self):
        return self.__metadata["type_name"]

    @property
    def axis_info(self):
        return self.__metadata["axis_info"]

    @property
    def is_geographic(self):
        return self.__metadata["is_geographic"]

    @property
    def is_projected(self):
        return self.__metadata["is_projected"]

    def _unit(self):
        value = self.__metadata["horizontal_unit"]
        if value is None:
            raise UnsupportedError("missing capability: horizontal unit metadata is unavailable")
        return value

    @property
    def linear_units(self):
        if self.is_geographic:
            return "unknown"
        if not self.is_projected:
            raise UnsupportedError("missing capability: linear units require a projected CRS")
        return self._unit()[0]

    @property
    def linear_units_factor(self):
        if not self.is_projected:
            raise UnsupportedError("missing capability: linear units require a projected CRS")
        return self._unit()

    @property
    def units_factor(self):
        return self._unit()

    def _component(self, role, index=0):
        handle = ct.c_void_p()
        error = _error()
        _check(self.__library.cugeo_proj_crs_component(self.__handle, role, index, ct.byref(handle), ct.byref(error)), error)
        return type(self)._adopt(self.__library, handle) if handle else None

    @property
    def sub_crs_list(self):
        return tuple(self._component(0, index) for index in range(self.__metadata["component_count"]))

    @property
    def source_crs(self):
        return self._component(1)

    @property
    def target_crs(self):
        return self._component(2)

    def to_authority(self, confidence_threshold=70):
        matches = _string_call(self.__library.cugeo_proj_crs_identify, self.__handle, None, _threshold(confidence_threshold))
        return (matches[0]["authority"], matches[0]["code"]) if matches else None

    def to_epsg(self, confidence_threshold=70):
        matches = _string_call(self.__library.cugeo_proj_crs_identify, self.__handle, b"EPSG", _threshold(confidence_threshold))
        return int(matches[0]["code"]) if matches else None

    def _export(self, format):
        function = self.__library.cugeo_proj_crs_export
        required = ct.c_size_t()
        error = _error()
        _check(function(self.__handle, format, None, 0, ct.byref(required), ct.byref(error)), error)
        output = ct.create_string_buffer(required.value)
        _check(function(self.__handle, format, output, len(output), ct.byref(required), ct.byref(error)), error)
        return output.value.decode()

    @staticmethod
    def _wkt_version(version):
        if version is not None:
            _text(version, "WKT version")
        versions = {None: 0, "WKT1_GDAL": 0, "WKT2_2015": 1, "WKT2_2019": 2}
        if version not in versions:
            raise InvalidArgumentError("unsupported WKT version option")
        return versions[version]

    def to_wkt(self, version=None):
        """Export loss-checked WKT1_GDAL (default), WKT2_2015 or WKT2_2019."""
        return self._export(self._wkt_version(version))

    def to_wkt_into(self, buffer=None, *, version=None) -> int:
        """Return required UTF-8 bytes including NUL, optionally filling buffer.

        buffer must expose writable C-contiguous storage, borrowed only for
        this call. Short storage raises BufferError without writes. Readonly or
        noncontiguous storage raises InvalidArgumentError; nonbuffers raise
        TypeError. Dialects and semantic loss checks
        match to_wkt. Serialize calls on this CRS. Size queries create no full
        Python/Rust text copy; opaque PROJ export/validation storage is unknown.
        """
        dialect = self._wkt_version(version)
        required = ct.c_size_t()
        error = _error()
        if buffer is None:
            _check(self.__library.cugeo_proj_crs_export(self.__handle, dialect,
                None, 0, ct.byref(required), ct.byref(error)), error)
        else:
            view = memoryview(buffer)
            if view.readonly or not view.c_contiguous:
                raise InvalidArgumentError("WKT output requires writable C-contiguous storage")
            storage = ct.c_char.from_buffer(view) if view.nbytes else ct.c_char()
            _check(self.__library.cugeo_proj_crs_export(self.__handle, dialect,
                ct.byref(storage), view.nbytes, ct.byref(required), ct.byref(error)), error)
        return required.value

    @property
    def wkt(self):
        return self.to_wkt()

    def to_dict(self, projjson=False):
        """Return fresh PROJJSON, or explicitly lossy legacy PROJ parameters."""
        if not isinstance(projjson, bool):
            raise TypeError("projjson must be boolean")
        return json.loads(self._export(3 if projjson else 6))

    def to_proj4(self):
        """Export legacy PROJ parameters; modern metadata and declared axes may be lost."""
        return self._export(4)

    def to_string(self):
        """Return an equivalent authority identifier, otherwise full WKT2_2019."""
        return self._export(5)

    def equals(self, other):
        """Compare full native semantics, preserving declared axis order.

        Invalid inputs compare unequal. Availability and capability failures and
        exceptions from foreign to_wkt implementations propagate.
        """
        if not isinstance(other, (CRS, str, int, Mapping)):
            method = getattr(other, "to_wkt", None)
            if not callable(method):
                return False
            other = method()
            if not isinstance(other, str):
                return False
            constructor = CRS.from_wkt
        else:
            constructor = CRS.from_user_input
        try:
            other = constructor(other)
        except (TypeError, InvalidArgumentError, InvalidCrsError):
            return False
        result = ct.c_uint32()
        error = _error()
        _check(self.__library.cugeo_proj_crs_equals(self.__handle, other.__handle, 0, ct.byref(result), ct.byref(error)), error)
        return bool(result.value)

    def __eq__(self, other):
        return self.equals(other)

    def __ne__(self, other):
        return not self.equals(other)

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        return f"CRS.from_wkt({self.to_wkt('WKT2_2019')!r})"

    def runtime_info(self):
        """Return fresh runtime PROJ/database identity for diagnostics."""
        return _string_call(self.__library.cugeo_proj_crs_runtime, self.__handle)
