# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detached RPC00B values; longitude/latitude are degrees and height is metres."""
from __future__ import annotations

from dataclasses import dataclass, fields
from collections.abc import Mapping
import ctypes as ct

__all__ = ["RPC"]

_COEFFICIENTS = ("line_num_coeff", "line_den_coeff", "samp_num_coeff", "samp_den_coeff")
_SCALARS = ("err_bias", "err_rand", "line_off", "samp_off", "lat_off", "long_off",
            "height_off", "line_scale", "samp_scale", "lat_scale", "long_scale", "height_scale")


@dataclass(slots=True)
class RPC:
    """Detached Rasterio-shaped coefficients, without executable-model admission.

    Four supplied coefficient sequences retain RPC00B order. Error estimates
    are RMS metres per horizontal axis: None is absent, -1 unknown, zero known.
    Values own no dataset, transformer, DEM or CUDA resource.
    """

    height_off: float
    height_scale: float
    lat_off: float
    lat_scale: float
    line_den_coeff: list[float]
    line_num_coeff: list[float]
    line_off: float
    line_scale: float
    long_off: float
    long_scale: float
    samp_den_coeff: list[float]
    samp_num_coeff: list[float]
    samp_off: float
    samp_scale: float
    err_bias: float | None = None
    err_rand: float | None = None

    def to_dict(self):
        """Return named supplied values with independent coefficient lists."""
        return {field.name: list(getattr(self, field.name)) if field.name in _COEFFICIENTS
                else getattr(self, field.name) for field in fields(self)}

    def to_gdal(self):
        """Return GDAL strings, omitting only absent error estimates (None)."""
        return {name.upper(): " ".join(map(str, value)) if name in _COEFFICIENTS else str(value)
                for name, value in self.to_dict().items()
                if value is not None or name not in ("err_bias", "err_rand")}

    @classmethod
    def from_gdal(cls, rpcs):
        """Convert GDAL strings using native token parsing, without model validation.

        Required missing fields raise KeyError. Scalars consume their first
        token and coefficient sequences at most twenty. Errors retain -1/zero.
        """
        from . import _core
        from ._ffi.errors import RPCError, native_failure
        if not isinstance(rpcs, Mapping):
            raise TypeError("rpcs must be a GDAL-domain mapping")
        out = {}
        for key, value in rpcs.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("GDAL RPC keys and values must be strings")
            if "\0" in key or "\0" in value:
                raise RPCError("GDAL RPC text contains NUL", code=1)
            buffer = (ct.c_double * 20)()
            required, error = ct.c_size_t(), _core._error()
            code = _core._lib().cugeo_raster_rpc_parse_gdal_field(
                key.encode(), value.encode(), buffer, len(buffer), ct.byref(required), ct.byref(error))
            if code:
                raise native_failure(code, error, RPCError)
            out[key] = list(buffer[:required.value]) if key.lower() in _COEFFICIENTS else buffer[0]
        values = {field.name: out[field.name.upper()] for field in fields(cls)
                  if field.name not in ("err_bias", "err_rand")}
        return cls(**values, err_bias=out.get("ERR_BIAS"), err_rand=out.get("ERR_RAND"))

    @classmethod
    def _from_native(cls, values):
        return cls(**dict(zip(_SCALARS, values[:12])),
                   **{name: list(values[12 + 20*i:32 + 20*i]) for i, name in enumerate(_COEFFICIENTS)})

    def _native_values(self):
        from .errors import RPCError
        if any(len(getattr(self, name)) != 20 for name in _COEFFICIENTS):
            raise RPCError("RPC requires four sequences of twenty coefficients", code=1)
        return tuple(-1.0 if getattr(self, name) is None else getattr(self, name) for name in _SCALARS) + tuple(
            value for name in _COEFFICIENTS for value in getattr(self, name))


def _snapshot(value):
    if isinstance(value, RPC):
        return RPC(**value.to_dict())
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("rpcs must be RPC or a GDAL-domain mapping")


def _creation_values(value):
    """Adapt explicit RPC values through native GDAL-domain tag extraction."""
    from . import _core
    from ._ffi.errors import RPCError, native_failure
    domain = value.to_gdal() if isinstance(value, RPC) else _snapshot(value)
    if any(not isinstance(key, str) or not isinstance(text, str) for key, text in domain.items()):
        raise TypeError("GDAL RPC keys and values must be strings")
    if any('\0' in key or '\0' in text for key, text in domain.items()):
        raise RPCError("GDAL RPC text contains NUL", code=1)
    keys = (ct.c_char_p * len(domain))(*(key.encode() for key in domain))
    texts = (ct.c_char_p * len(domain))(*(text.encode() for text in domain.values()))
    output = (ct.c_double * 92)()
    required, error = ct.c_size_t(), _core._error()
    code = _core._lib().cugeo_raster_rpc_metadata_from_gdal(
        keys, texts, len(domain), output, len(output), ct.byref(required), ct.byref(error))
    if code:
        raise native_failure(code, error, RPCError)
    return tuple(output)


@dataclass(frozen=True, slots=True)
class _RpcSnapshot:
    tag: tuple[float, ...] = ()
    domain: tuple[tuple[str, str], ...] = ()
    unavailable: bool = False

    def value(self) -> RPC:
        if self.unavailable:
            from .io._metadata import _unsupported_metadata
            _unsupported_metadata("RPC domain")
        return RPC._from_native(self.tag) if self.tag else RPC.from_gdal(dict(self.domain))

    @classmethod
    def capture(cls, tag, catalog):
        if tag:
            return cls(tag=tuple(tag))
        from .io._types import MetadataStatus
        domain = next((domain for domain in catalog.domains
                       if domain.bidx == 0 and domain.name.upper() == "RPC"), None)
        if domain is None:
            return None if catalog.discovery is MetadataStatus.PRESENT else cls(unavailable=True)
        if domain.status is not MetadataStatus.PRESENT:
            return cls(unavailable=True)
        if not domain.items:
            return None
        from .io._metadata import _catalog_tags
        return cls(domain=tuple(_catalog_tags(catalog, 0, "RPC").items()))
