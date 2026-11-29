# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded source-only retention of immutable Sen2Cor device tables.

Registration verifies captured bytes against the declared SHA-256 once. Tokens
are owner-local; hits never reopen paths. Replacement requires registration.
Keys compare exact bytes, band, exact resolution, spacecraft, context and device.
Sampling uses the existing native XDR/interpolation contract and fresh caller
fields. No installed cache ABI or geometry-dependent field retention is added.

The creating process/thread/context/device and explicit nondefault stream must
remain live/current through successful close. Scoped borrows pin storage; only
idle entries are evicted. Retention declines use bounded temporary CUDA tables.
Default retained/temporary/registered-source bounds are 2752512/344064/1048576
bytes and eight source records. Registration reads at most 319489 transient
bytes. A miss additionally uses bounded C-ABI staging and native decoding
storage; these host temporaries are outside registered-source payload counters.
Internal metadata is bounded by payload/record capacities; leases and sampled
fields belong to callers. Allocator reservations are separate from live payload;
shared pools are never trimmed.

Preparation and sampling block on the supplied stream. A failed drain preserves
buffers/foreign owners and poisons submission until retryable close succeeds.
Close rejects live borrows; omitted cleanup fails stop on uncertain completion.
Released shared active tables remain charged until a stream drain; capacity
pressure and source retirement drain before reclaiming their storage.
Receipt counters count observed registrations, preparations and reuse. Completed
native preparation establishes one parse and 172032 uploaded bytes; failed
native transfer work is unknown rather than reported as zero.
"""

from __future__ import annotations

import copy
import ctypes as ct
import hashlib
import operator
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path

from cugeo.raster import CugeoRasterError, _core
from cugeo.raster._ffi import cuda_driver
from cugeo.raster._ffi.arrays import _cuda_stream, _require_cuda_array_ready
from cugeo.raster._ffi.errors import (
    ErrorCode,
    ResourceLimitError,
    close_preserving_primary,
)
from cugeo.raster._ffi.lifecycle import finalize_or_abort
from cugeo.raster.extensions.sentinel2.surface_reflectance import Sen2CorLUT, retrieve_visibility

TABLE_BYTES = Sen2CorLUT.table_shape[0] * Sen2CorLUT.table_shape[1] * 4


class SharedLut:
    """Immutable prepared LUT storage published to streams through a CUDA event.

    Create on the producer device/context. wait() queues readiness on a consumer
    stream in that context and returns strong storage references. Consumers retain
    those references through completion; dropping this handle is not a drain.
    Retention, admission and eviction are caller policy.
    """

    def __init__(self, lut, array, *, stream):
        import cupy as cp

        self._pid = os.getpid()
        self._context = cp.cuda.driver.ctxGetCurrent()
        self._stream = stream
        _shared_stream_context(stream, self._context)
        self.lut = lut
        self.array = array
        self.ready = cp.cuda.Event(disable_timing=True)
        self.ready.record(stream)

    @property
    def nbytes(self):
        return self.array.nbytes

    def wait(self, stream):
        self._guard(stream)
        stream.wait_event(self.ready)
        return self.lut, self.array

    def synchronize(self):
        self._guard(self._stream)
        self.ready.synchronize()

    def _guard(self, stream):
        if os.getpid() != self._pid:
            _fail(ErrorCode.INVALID_ARGUMENT, "Shared LUT process drift")
        _shared_stream_context(stream, self._context)


def _shared_stream_context(stream, context):
    try:
        driver = cuda_driver.driver(unavailable_error=True)
    except CugeoRasterError as error:
        error.code = ErrorCode.CUDA_UNAVAILABLE
        raise
    current = ct.c_void_p()
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    driver.cuCtxGetCurrent.restype = ct.c_int
    status = driver.cuCtxGetCurrent(ct.byref(current))
    if status:
        _fail(ErrorCode.CUDA_ERROR, f"cuCtxGetCurrent failed with status {status}")
    if not context or current.value != context:
        _fail(ErrorCode.INVALID_ARGUMENT, "Shared LUT context drift")
    pointer, _owner = _cuda_stream(stream, "shared LUT")
    if pointer in (0, 1, 2):
        _fail(ErrorCode.INVALID_ARGUMENT, "Shared LUT requires a nondefault stream")
    actual = ct.c_void_p()
    driver.cuStreamGetCtx.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    driver.cuStreamGetCtx.restype = ct.c_int
    status = driver.cuStreamGetCtx(ct.c_void_p(pointer), ct.byref(actual))
    if status:
        _fail(ErrorCode.CUDA_ERROR, f"cuStreamGetCtx failed with status {status}")
    if actual.value != context:
        _fail(ErrorCode.INVALID_ARGUMENT, "Shared LUT stream context drift")


def _fail(code, message):
    kind = ResourceLimitError if code == ErrorCode.RESOURCE_LIMIT else CugeoRasterError
    error = kind(message, code=code)
    raise error


def _capacity(value, name, *, positive=False):
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None
    if value < int(positive):
        raise ValueError(f"{name} has invalid capacity")
    return value


@dataclass(frozen=True, slots=True)
class ResourceToken:
    """Owner-local immutable registration identifier; owns no source bytes."""

    _owner: object = field(repr=False)
    _serial: int


@dataclass(slots=True, weakref_slot=True)
class _Source:
    raw: bytes = field(repr=False)
    digest: str
    name: str
    pins: int = 0


class _Sources:
    def __init__(self, byte_limit, record_limit):
        self.byte_limit = _capacity(byte_limit, "source_bytes")
        self.record_limit = _capacity(record_limit, "max_sources", positive=True)
        self.identity = object()
        self.serial = 0
        self.records = OrderedDict()

    @property
    def nbytes(self):
        return sum(
            len(raw)
            for raw in {id(s.raw): s.raw for s in self.records.values()}.values()
        )

    def get(self, token):
        if not isinstance(token, ResourceToken) or token._owner is not self.identity:
            _fail(ErrorCode.INVALID_ARGUMENT, "LUT resource belongs to another owner")
        source = self.records.get(token._serial)
        if source is None:
            _fail(ErrorCode.INVALID_ARGUMENT, "LUT resource registration has expired")
        self.records.move_to_end(token._serial)
        return source


@dataclass(frozen=True, slots=True)
class _Key:
    digest: str
    raw: bytes = field(repr=False)
    band: str
    resolution: int
    spacecraft: str
    context: int
    device: int

    def __hash__(self):
        return hash(
            (
                self.digest,
                self.band,
                self.resolution,
                self.spacecraft,
                self.context,
                self.device,
            )
        )


@dataclass(slots=True)
class _Entry:
    key: _Key
    retained: bool
    array: object = None
    lut: object = None
    shared: object = None
    pins: int = 0


def _counters():
    names = (
        "source_read_attempts",
        "source_read_bytes",
        "source_hashes",
        "source_hashed_bytes",
        "source_verifications",
        "source_registrations",
        "source_evictions",
        "source_high_water_bytes",
        "prepare_attempts",
        "prepare_failures",
        "parses_completed",
        "uploads_completed",
        "upload_bytes",
        "hits",
        "misses",
        "table_evictions",
        "samples_completed",
        "ddv_completed",
        "drain_failures",
        "retained_high_water_bytes",
        "active_high_water_bytes",
    )
    return {
        **dict.fromkeys(names, 0),
        "source_read_seconds": 0.0,
        "source_hash_seconds": 0.0,
        "prepare_seconds": 0.0,
    }


def _serialized(function):
    @wraps(function)
    def invoke(self, *args, **kwargs):
        if function.__name__ == "close" and self._closed:
            return
        self._guard(closing=function.__name__ in ("close", "_release"))
        if not self._lock.acquire(blocking=False):
            _fail(ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor operation is reentrant")
        try:
            return function(self, *args, **kwargs)
        finally:
            self._lock.release()

    return invoke


class PreparedSen2CorTables:
    """Explicit blocking table owner on one caller context/device/stream.

    Budgets count table/source payload, including provisional/quarantined tables,
    not allocator pool reservations or caller-owned sampled fields. A supplied
    CuPy memory_pool remains caller-owned; its allocator is used for table arrays.
    Register at workload start, use scoped borrow().sample(), and close before
    destroying the context/stream. Borrowed table arrays must stay unmodified.
    A supplied shared_tables owner implements get(key, build) and
    source(path, expected_sha256, capture), choosing cross-wrapper retention.
    Builders own validation and readiness; the caller owns cache budgets/lifetime.
    """

    def __init__(
        self,
        *,
        stream,
        retained_table_bytes=2752512,
        active_table_bytes=344064,
        source_bytes=1048576,
        max_sources=8,
        memory_pool=None,
        shared_tables=None,
    ):
        self._closed = True
        self._pid = os.getpid()
        self._thread = threading.get_ident()
        self._lock = threading.Lock()
        if stream is None:
            raise TypeError("Prepared Sen2Cor tables require an explicit stream")
        self.stream, self._stream_owner = _cuda_stream(
            stream, "prepared Sen2Cor tables"
        )
        if self.stream in (0, 1, 2):
            raise ValueError(
                "Prepared Sen2Cor tables require a non-default stream"
            )
        self.retained_table_bytes = _capacity(
            retained_table_bytes, "retained_table_bytes"
        )
        self.active_table_bytes = _capacity(active_table_bytes, "active_table_bytes")
        self._counts = _counters()
        self._sources = _Sources(source_bytes, max_sources)
        try:
            self._driver = cuda_driver.driver(unavailable_error=True)
        except CugeoRasterError as error:
            error.code = ErrorCode.CUDA_UNAVAILABLE
            raise
        self.context, self.device = self._identity()
        stream_context = ct.c_void_p()
        self._driver.cuStreamGetCtx.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        self._driver.cuStreamGetCtx.restype = ct.c_int
        status = self._driver.cuStreamGetCtx(
            ct.c_void_p(self.stream), ct.byref(stream_context)
        )
        if status:
            _fail(ErrorCode.CUDA_ERROR, f"cuStreamGetCtx failed with status {status}")
        if stream_context.value != self.context:
            _fail(
                ErrorCode.INVALID_ARGUMENT,
                "Prepared Sen2Cor stream belongs to another context",
            )
        import cupy as cp

        self._cp = cp
        self._stream_scope = (
            stream
            if isinstance(stream, cp.cuda.Stream)
            else cp.cuda.ExternalStream(self.stream)
        )
        self._pool = memory_pool
        self._shared_tables = shared_tables
        self._retained = OrderedDict()
        self._active = {}
        self._provisional = None
        self._retained_bytes = self._active_bytes = 0
        self._borrows = 0
        self._poisoned = False
        self._pending_owners = ()
        self._closed = False

    def _identity(self):
        try:
            context = cuda_driver.current_context(
                lambda: self._driver, report_status=True
            )
        except CugeoRasterError as error:
            error.code = ErrorCode.CUDA_ERROR
            raise
        device = ct.c_int()
        self._driver.cuCtxGetDevice.argtypes = [ct.POINTER(ct.c_int)]
        self._driver.cuCtxGetDevice.restype = ct.c_int
        status = self._driver.cuCtxGetDevice(ct.byref(device))
        if status:
            _fail(ErrorCode.CUDA_ERROR, f"cuCtxGetDevice failed with status {status}")
        return context, device.value

    def _guard(self, *, closing=False):
        if self._closed:
            _fail(ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor tables are closed")
        if self._pid != os.getpid() or self._thread != threading.get_ident():
            _fail(ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor process/thread drift")
        if self._identity() != (self.context, self.device):
            _fail(ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor context/device drift")
        if self._poisoned and not closing:
            _fail(
                ErrorCode.CUDA_ERROR,
                "Prepared Sen2Cor tables require successful close after failed drain",
            )

    @_serialized
    def register(self, path, expected_sha256):
        """Capture/verify one source; replacing a path requires another registration."""
        self._guard()
        return self._register_source(path, expected_sha256)

    def _register_source(self, path, expected_sha256):
        sources = self._sources
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256)
        ):
            raise ValueError("Expected an explicit SHA-256 source digest")
        path = Path(path)
        shared = getattr(self, "_shared_tables", None)
        if shared is not None:
            raw, digest = shared.source(
                path, expected_sha256, lambda: self._capture(path, expected_sha256)
            )
        else:
            raw, digest = self._capture(path, expected_sha256)
        for source in sources.records.values():
            if source.digest == digest and source.raw == raw:
                raw = source.raw
                break
        if len(raw) > sources.byte_limit:
            _fail(
                ErrorCode.RESOURCE_LIMIT,
                "resource-limit: captured LUT exceeds source budget",
            )
        while (
            len(sources.records) >= sources.record_limit
            or sources.nbytes
            + (0 if any(s.raw is raw for s in sources.records.values()) else len(raw))
            > sources.byte_limit
        ):
            for serial, source in sources.records.items():
                last = not any(
                    s is not source and s.raw is source.raw
                    for s in sources.records.values()
                )
                if not source.pins and (not last or self._retire_source(source.raw)):
                    del sources.records[serial]
                    self._counts["source_evictions"] += 1
                    break
            else:
                _fail(
                    ErrorCode.RESOURCE_LIMIT,
                    "resource-limit: all captured LUT resources are pinned",
                )
        sources.serial += 1
        sources.records[sources.serial] = _Source(raw, digest, path.name)
        self._counts["source_registrations"] += 1
        self._counts["source_high_water_bytes"] = max(
            self._counts["source_high_water_bytes"], sources.nbytes
        )
        return ResourceToken(sources.identity, sources.serial)

    def _capture(self, path, expected_sha256):
        self._counts["source_read_attempts"] += 1
        tick = time.monotonic()
        try:
            with path.open("rb") as source:
                raw = source.read(319489)
        finally:
            self._counts["source_read_seconds"] += time.monotonic() - tick
        self._counts["source_read_bytes"] += len(raw)
        if len(raw) not in (106496, 319488):
            _fail(
                ErrorCode.INVALID_ARGUMENT, "LUT source has invalid exact byte length"
            )
        tick = time.monotonic()
        digest = hashlib.sha256(raw).hexdigest()
        self._counts["source_hash_seconds"] += time.monotonic() - tick
        self._counts["source_hashes"] += 1
        self._counts["source_hashed_bytes"] += len(raw)
        if digest != expected_sha256.lower():
            raise ValueError("LUT source identity differs from its declared SHA-256")
        self._counts["source_verifications"] += 1
        return raw, digest

    @_serialized
    def registered_sha256(self, resource):
        """Return the captured digest of a live owner-local registration token."""
        return self._sources.get(resource).digest

    def _evict(self, key):
        entry = self._retained[key]
        if entry.shared is not None:
            self._drain_or_poison((entry,))
        del self._retained[key]
        self._retained_bytes -= TABLE_BYTES
        entry.lut = entry.array = entry.shared = None
        self._counts["table_evictions"] += 1

    def _retire_source(self, raw):
        entries = [e for e in self._retained.values() if e.key.raw is raw]
        active = [e for e in self._active.values() if e.key.raw is raw]
        if any(e.pins for e in (*entries, *active)):
            return False
        if active:
            self._drain_or_poison(())
        for entry in entries:
            self._evict(entry.key)
        return True

    def _drain(self):
        cuda_driver.require_uncaptured(
            self.stream, lambda: cuda_driver.runtime_library(_core._lib())
        )
        self._driver.cuStreamSynchronize.argtypes = [ct.c_void_p]
        self._driver.cuStreamSynchronize.restype = ct.c_int
        status = self._driver.cuStreamSynchronize(ct.c_void_p(self.stream))
        if status:
            _fail(
                ErrorCode.CUDA_ERROR, f"cuStreamSynchronize failed with status {status}"
            )
        for entry in tuple(self._active.values()):
            if not entry.pins:
                self._drop_active(entry)

    def _drain_or_poison(self, owners):
        try:
            self._drain()
        except BaseException:
            self._counts["drain_failures"] += 1
            self._poisoned = True
            self._pending_owners = owners
            raise

    def _drop_active(self, entry):
        del self._active[entry.key]
        self._active_bytes -= TABLE_BYTES
        entry.lut = entry.array = entry.shared = None

    def _drop_provisional(self):
        entry = self._provisional
        if entry.retained:
            self._retained_bytes -= TABLE_BYTES
        else:
            self._active_bytes -= TABLE_BYTES
        entry.lut = entry.array = entry.shared = None
        self._provisional = None

    def _payload_bytes(self):
        retained, active = self._retained_bytes, self._active_bytes
        entry = self._provisional
        if entry is not None and entry.array is None:
            if entry.retained:
                retained -= TABLE_BYTES
            else:
                active -= TABLE_BYTES
        return retained, active

    def _record_high_water(self):
        retained, active = self._payload_bytes()
        self._counts["retained_high_water_bytes"] = max(
            self._counts["retained_high_water_bytes"], retained
        )
        self._counts["active_high_water_bytes"] = max(
            self._counts["active_high_water_bytes"], active
        )

    def _allocate_table(self):
        while True:
            try:
                if self._pool is None:
                    memory = self._cp.cuda.Memory(TABLE_BYTES)
                    array = self._cp.ndarray(
                        Sen2CorLUT.table_shape,
                        self._cp.float32,
                        memptr=self._cp.cuda.MemoryPointer(memory, 0),
                    )
                else:
                    with self._cp.cuda.using_allocator(self._pool.malloc):
                        array = self._cp.empty(Sen2CorLUT.table_shape, self._cp.float32)
                break
            except (
                self._cp.cuda.memory.OutOfMemoryError,
                self._cp.cuda.runtime.CUDARuntimeError,
            ) as error:
                if (
                    not isinstance(error, self._cp.cuda.memory.OutOfMemoryError)
                    and error.status != 2
                ):
                    _fail(
                        ErrorCode.CUDA_ERROR,
                        f"CUDA table allocation failed with status {error.status}",
                    )
                idle = next(
                    (key for key, entry in self._retained.items() if not entry.pins),
                    None,
                )
                if idle is None:
                    _fail(
                        ErrorCode.RESOURCE_LIMIT,
                        "resource-limit: CUDA table allocation exhausted",
                    )
                self._evict(idle)
        self._provisional.array = array
        self._record_high_water()
        context = ct.c_void_p()
        self._driver.cuPointerGetAttribute.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_uint64,
        ]
        self._driver.cuPointerGetAttribute.restype = ct.c_int
        status = self._driver.cuPointerGetAttribute(
            ct.byref(context), 1, array.data.ptr
        )
        if status:
            _fail(
                ErrorCode.CUDA_ERROR,
                f"cuPointerGetAttribute failed with status {status}",
            )
        if context.value != self.context:
            _fail(
                ErrorCode.INVALID_ARGUMENT,
                "Table allocator returned storage from another context",
            )
        return array

    @_serialized
    def borrow(self, resource, *, band, resolution, spacecraft):
        """Pin a matching table; misses validate/upload before returning a lease.

        Retained entries are LRU; pinned entries cannot be evicted. A miss that
        cannot be retained uses active capacity, or resource error 8 if it cannot
        fit. Exact resolution and spacecraft remain caller-declared semantics.
        """
        self._guard()
        source = self._sources.get(resource)
        if spacecraft not in ("S2A", "S2B", "S2C"):
            raise ValueError("spacecraft must be S2A, S2B or S2C")
        resolution = operator.index(resolution)
        if resolution not in (10, 20, 60):
            _fail(ErrorCode.INVALID_ARGUMENT, "LUT resolution must be 10, 20 or 60 m")
        key = _Key(
            source.digest,
            source.raw,
            band,
            resolution,
            spacecraft,
            self.context,
            self.device,
        )
        entry = self._retained.get(key) or self._active.get(key)
        if entry is not None:
            self._counts["hits"] += 1
            if entry.retained:
                self._retained.move_to_end(key)
        else:
            self._counts["misses"] += 1
            while self._retained_bytes + TABLE_BYTES > self.retained_table_bytes:
                idle = next((k for k, e in self._retained.items() if not e.pins), None)
                if idle is None:
                    break
                self._evict(idle)
            retained = self._retained_bytes + TABLE_BYTES <= self.retained_table_bytes
            if (
                not retained
                and self._active_bytes + TABLE_BYTES > self.active_table_bytes
                and any(not e.pins for e in self._active.values())
            ):
                self._drain_or_poison(())
            if (
                not retained
                and self._active_bytes + TABLE_BYTES > self.active_table_bytes
            ):
                _fail(
                    ErrorCode.RESOURCE_LIMIT,
                    "resource-limit: active Sen2Cor table budget exhausted",
                )
            entry = _Entry(key, retained)
            self._provisional = entry
            if retained:
                self._retained_bytes += TABLE_BYTES
            else:
                self._active_bytes += TABLE_BYTES
            self._counts["prepare_attempts"] += 1
            tick = time.monotonic()
            try:
                cuda_driver.require_uncaptured(
                    self.stream, lambda: cuda_driver.runtime_library(_core._lib())
                )

                def prepare():
                    entry.array = self._allocate_table()
                    lut = Sen2CorLUT.__new__(Sen2CorLUT)
                    with self._stream_scope:
                        lut._initialize_bytes(
                            source.raw,
                            band=band,
                            resolution=resolution,
                            spacecraft=spacecraft,
                            source_name=source.name,
                            source_sha256=source.digest,
                            out=entry.array,
                            stream=self.stream,
                        )
                    return lut, entry.array

                if self._shared_tables is None:
                    lut, entry.array = prepare()
                    actual_upload = True
                else:

                    def publish():
                        lut, array = prepare()
                        return SharedLut(lut, array, stream=self._stream_scope)

                    entry.shared, actual_upload = self._shared_tables.get(key, publish)
                    if not isinstance(entry.shared, SharedLut):
                        _fail(
                            ErrorCode.INVALID_ARGUMENT,
                            "Expected immutable shared LUT storage",
                        )
                    entry.array = entry.shared.array
                    self._record_high_water()
                    lut, entry.array = entry.shared.wait(self._stream_scope)
                entry.lut = lut
            except BaseException as error:
                self._counts["prepare_failures"] += 1
                if close_preserving_primary(lambda: self._drain_or_poison((entry, source)), error):
                    self._drop_provisional()
                raise
            finally:
                self._counts["prepare_seconds"] += time.monotonic() - tick
            if actual_upload:
                self._counts["parses_completed"] += 1
                self._counts["uploads_completed"] += 1
                self._counts["upload_bytes"] += TABLE_BYTES
            self._provisional = None
            (self._retained if retained else self._active)[key] = entry
        lease = _Lease(self, entry, source)
        source.pins += 1
        entry.pins += 1
        self._borrows += 1
        return lease

    @_serialized
    def _release(self, entry, source):
        self._guard(closing=True)
        entry.pins -= 1
        source.pins -= 1
        self._borrows -= 1
        if (
            not entry.retained
            and not entry.pins
            and not self._poisoned
            and entry.shared is None
        ):
            self._drop_active(entry)

    @_serialized
    def _call(self, function, args, kwargs, counter):
        self._guard()
        if kwargs.get("stream") is None:
            raise TypeError("Prepared Sen2Cor use requires an explicit stream")
        stream, _stream_owner = _cuda_stream(kwargs["stream"], "prepared Sen2Cor use")
        if stream != self.stream:
            _fail(ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor stream drift")
        for value in (*args, *kwargs.values()):
            for array in value if isinstance(value, tuple) else (value,):
                interface = getattr(array, "__cuda_array_interface__", None)
                if interface is not None:
                    _require_cuda_array_ready(
                        interface, self.stream, "prepared Sen2Cor field"
                    )
        try:
            cuda_driver.require_uncaptured(
                self.stream, lambda: cuda_driver.runtime_library(_core._lib())
            )
            with self._stream_scope:
                result = function(*args, **kwargs)
        except BaseException as error:
            close_preserving_primary(lambda: self._drain_or_poison((args, kwargs)), error)
            raise
        self._counts[counter] += 1
        return result

    def retrieve_visibility(self, *args, red_lut, swir_lut, **kwargs):
        """Run existing DDV while retaining both leases and all foreign arrays."""
        for lease in (red_lut, swir_lut):
            if not isinstance(lease, _Lease) or lease._owner is not self:
                _fail(ErrorCode.INVALID_ARGUMENT, "DDV lease belongs to another owner")
            lease._require_open()
        return self._call(
            retrieve_visibility,
            args,
            {**kwargs, "red_lut": red_lut, "swir_lut": swir_lut},
            "ddv_completed",
        )

    def receipt(self):
        """Observed work/live payload; failed native transfer bytes are unknown.

        Payload high water includes storage acquired before a failure, excluding
        admission reservations without storage. Shared references count per owner.
        Caller pool counts cover that complete pool, not per-owner attribution.
        Reservations are unknown after close or with raw CUDA allocations.
        """
        retained, active = self._payload_bytes()
        return {
            **self._counts,
            "source_bytes": self._sources.nbytes,
            "source_records": len(self._sources.records),
            "retained_bytes": retained,
            "active_bytes": active,
            "live_borrows": self._borrows,
            "caller_pool_reserved_bytes": None
            if self._pool is None
            else self._pool.total_bytes(),
            "caller_pool_used_bytes": None
            if self._pool is None
            else self._pool.used_bytes(),
            "poisoned": self._poisoned,
            "failed_transfer_bytes": None if self._counts["prepare_failures"] else 0,
            "context": self.context,
            "device": self.device,
            "stream": self.stream,
            "retained_budget_bytes": self.retained_table_bytes,
            "active_budget_bytes": self.active_table_bytes,
            "source_budget_bytes": self._sources.byte_limit,
            "max_sources": self._sources.record_limit,
        }

    @_serialized
    def close(self):
        """Drain then release entries; failed drain preserves exact owners for retry."""
        if self._closed:
            return
        self._guard(closing=True)
        if self._borrows:
            _fail(
                ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor tables have live borrows"
            )
        self._drain_or_poison(self._pending_owners)
        for entry in (*self._retained.values(), *self._active.values()):
            entry.lut = entry.array = entry.shared = None
        if self._provisional is not None:
            self._drop_provisional()
        self._retained.clear()
        self._active.clear()
        self._sources.records.clear()
        self._shared_tables = None
        self._pending_owners = ()
        self._retained_bytes = self._active_bytes = 0
        self._stream_scope = self._stream_owner = self._pool = None
        self._poisoned = False
        self._closed = True

    def __enter__(self):
        self._guard()
        return self

    def __exit__(self, kind, error, traceback):
        close_preserving_primary(self.close, error)

    def __del__(self, _abort=_core._abort_process):
        if not getattr(self, "_closed", True):
            finalize_or_abort(self, "_driver", _abort)


class _Lease:
    def __init__(self, owner, entry, source):
        self._closed = True
        self._owner = owner
        self._entry = entry
        self._source = source
        self._lut = copy.copy(entry.lut)
        self._lut.provenance = Sen2CorLUT._provenance(
            source.name, source.digest, entry.key.spacecraft, entry.key.resolution
        )
        self._closed = False

    def _require_open(self):
        if self._closed:
            _fail(ErrorCode.INVALID_ARGUMENT, "Prepared Sen2Cor borrow is closed")
        self._owner._guard()

    @property
    def table(self):
        self._require_open()
        return self._lut.table

    @property
    def band(self):
        self._require_open()
        return self._lut.band

    @property
    def resolution(self):
        self._require_open()
        return self._lut.resolution

    @property
    def spacecraft(self):
        self._require_open()
        return self._lut.spacecraft

    @property
    def provenance(self):
        self._require_open()
        return self._lut.provenance

    def sample(self, **kwargs):
        """Sample fresh caller fields through the unchanged native LUT sampler."""
        self._require_open()
        if "out" in kwargs:
            kwargs = {**kwargs, "out": tuple(kwargs["out"])}
        return self._owner._call(self._lut.sample, (), kwargs, "samples_completed")

    def close(self):
        if not self._closed:
            self._owner._release(self._entry, self._source)
            self._lut = self._entry = self._source = None
            self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, kind, error, traceback):
        close_preserving_primary(self.close, error)

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_entry", _abort)
