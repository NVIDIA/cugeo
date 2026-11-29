# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded manifest bindings for one explicit prepared-table workload owner.

Registration is explicit. Repeated matching declarations reuse their captured
token, even after path replacement; new content requires a new manifest digest
and registration. Expired tokens require explicit registration again. These
bindings retain no sampled fields or CUDA allocations. Returned borrow contexts
own retryable table leases.
"""

import os
import threading

from cugeo.raster import CugeoRasterError, _core
from cugeo.raster._ffi.errors import ErrorCode
from cugeo.raster._ffi.lifecycle import _close_resources, finalize_or_abort
from prepared_tables import _counters


def descriptor(configuration):
    path = os.path.abspath(os.fspath(configuration["paths"]["lut"]))
    digest = configuration["hashes"].get("lut")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(value not in "0123456789abcdefABCDEF" for value in digest)
    ):
        raise ValueError("A declared LUT SHA-256 is required")
    return path, digest.lower()


def work_delta(before, after):
    return {
        name: after[name] - before[name]
        for name in _counters()
        if "high_water" not in name
    }


class LutResources:
    """Bindings over caller-owned PreparedSen2CorTables; close that owner explicitly."""

    def __init__(self, tables):
        self.tables = tables
        self._tokens = {}

    def validate_stream(self, stream):
        self.tables._guard()
        if stream.ptr != self.tables.stream:
            raise ValueError("LUT workload stream differs")

    def register(self, configurations):
        """Capture each distinct declaration once; explicitly renew expired tokens."""
        for configuration in configurations:
            key = descriptor(configuration)
            token = self._tokens.get(key)
            if token is not None:
                try:
                    self.tables.registered_sha256(token)
                except CugeoRasterError as error:
                    if error.code != 1:
                        raise
                else:
                    continue
            token = self.tables.register(*key)
            live = {}
            for declaration, previous in self._tokens.items():
                try:
                    self.tables.registered_sha256(previous)
                except CugeoRasterError as error:
                    if error.code != 1:
                        raise
                else:
                    live[declaration] = previous
            self._tokens = {**live, key: token}

    def verify(self, configuration):
        """Validate a captured token against a declaration without reopening its path."""
        key = descriptor(configuration)
        if key not in self._tokens:
            raise ValueError("LUT resource is not registered in this workload")
        token = self._tokens[key]
        if self.tables.registered_sha256(token) != key[1]:
            raise ValueError("Captured LUT identity differs from declaration")
        return token

    def borrow(self, configuration, *, observed=None, band=None, resolution=None):
        """Return a retryable borrow context; record observed work on entry."""
        return _Borrow(self, configuration, observed, band, resolution)

    def receipt(self, before):
        after = self.tables.receipt()
        return {"before": before, "after": after, "work": work_delta(before, after)}


class _Borrow:
    """Own a table context and its observation range through successful cleanup."""

    def __init__(self, resources, configuration, observed, band, resolution):
        self._request = resources, configuration, observed, band, resolution
        self._lease = None
        self._range_open = False
        self._active = True

    def __enter__(self):
        if not self._active or self._lease is not None or self._range_open:
            raise ValueError("Table borrow requires an unused context")
        resources, configuration, observed, band, resolution = self._request
        try:
            token = resources.verify(configuration)
            before = resources.tables.receipt()
            self._nvtx = resources.tables._cp.cuda.nvtx
            self._nvtx.RangePush("sen2cor/prepare")
            self._thread = threading.get_ident()
            self._range_open = True
            self._lease = resources.tables.borrow(
                token,
                band=band or configuration["calibration"]["band"],
                resolution=configuration["resolution"]
                if resolution is None
                else resolution,
                spacecraft=configuration["spacecraft"],
            )
            self._pop_range()
            lut = self._lease.__enter__()
            after = resources.tables.receipt()
            if observed is not None:
                use = {
                    "band": lut.band,
                    "resolution": lut.resolution,
                    "spacecraft": lut.spacecraft,
                    "provenance": lut.provenance,
                    "uploaded_bytes": after["upload_bytes"] - before["upload_bytes"],
                }
                observed["lut_uses"].append(use)
                if use["uploaded_bytes"]:
                    observed["lut_uploads"].append(
                        {"bytes": use["uploaded_bytes"], "provenance": lut.provenance}
                    )
            return lut
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def _pop_range(self):
        if self._range_open:
            if threading.get_ident() != self._thread:
                raise CugeoRasterError(
                    "Table observation range belongs to another thread",
                    code=ErrorCode.INVALID_ARGUMENT,
                )
            self._nvtx.RangePop()
            self._range_open = False

    def close(self):
        if self._active:
            if self._lease is not None:
                self._lease.__exit__(None, None, None)
                self._lease = None
            self._pop_range()
            self._active = False

    def __exit__(self, kind, error, traceback):
        if not _close_resources((self,), error) and error is not None:
            error.cleanup_owner = self

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_active", _abort)
