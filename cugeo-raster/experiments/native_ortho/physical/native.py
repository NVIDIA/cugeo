# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private native physical-model ABI bindings; no numerical preprocessing."""
import ctypes as C
import json
import os
import operator
import threading
from pathlib import Path

from physical.errors import (
    Sen2VMInputError, UnsupportedSen2VMFeatureError, Sen2VMDeviceError,
    Sen2VMResourceLimitError,
)


class Error(C.Structure):
    _fields_ = [('size', C.c_size_t), ('kind', C.c_int32), ('message', C.c_uint8 * 768)]


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('length', C.c_size_t)]


class Native:
    def __init__(self, path=None):
        path = path or os.environ.get('CUGEO_PHYSICAL_MODEL_LIBRARY')
        if not path:
            raise UnsupportedSen2VMFeatureError('set CUGEO_PHYSICAL_MODEL_LIBRARY to the private native physical library')
        self.path = Path(path).resolve(strict=True)
        self.lib = C.CDLL(str(self.path))
        signatures = {
            'open': [C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p)],
            'open_shared': [C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p)],
            'resources_create': [C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
                                 C.POINTER(C.c_void_p)],
            'resources_close': [C.POINTER(C.c_void_p)],
            'resources_terrain': [C.c_void_p, C.c_size_t, C.c_size_t, C.c_char_p],
            'resources_terrain_clear': [C.c_void_p],
            'resources_terrain_evict_unused': [C.c_void_p],
            'resources_terrain_info': [C.c_void_p, C.POINTER(C.c_size_t)],
            'preload_terrain': [C.c_void_p, C.c_size_t, C.c_size_t],
            'plan': [C.c_void_p, C.c_void_p, C.c_size_t],
            'describe': [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(View)],
            'bytes_release': [C.POINTER(C.c_void_p)],
            'sun_state': [C.c_void_p, C.c_char_p, C.c_char_p, C.c_double, C.POINTER(C.c_double), C.c_size_t],
            'sun_vectors': [C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_double), C.c_size_t, C.POINTER(C.c_double), C.c_size_t],
            'compute': [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t, C.c_size_t, C.c_uint64, C.c_size_t, C.c_uint64, C.POINTER(C.c_size_t)],
            'wait': [C.c_void_p, C.c_size_t],
            'query': [C.c_void_p, C.c_size_t, C.POINTER(C.c_uint32)],
            'close': [C.POINTER(C.c_void_p)],
        }
        for name, args in signatures.items():
            f = getattr(self.lib, 'cugeo_local_physical_' + name)
            f.argtypes, f.restype = [*args, C.POINTER(Error)], C.c_int32

    def call(self, name, *args):
        error = Error(size=C.sizeof(Error))
        status = getattr(self.lib, 'cugeo_local_physical_' + name)(*args, C.byref(error))
        if status:
            kind = {2: UnsupportedSen2VMFeatureError, 3: Sen2VMResourceLimitError,
                    4: Sen2VMDeviceError}.get(status, Sen2VMInputError)
            exception = kind(bytes(error.message).split(b'\0', 1)[0].decode('utf-8', 'replace'))
            exception.status = status
            raise exception

    def json_call(self, name, value, *before, after=()):
        payload = json.dumps(value, allow_nan=False).encode()
        self.call(name, *before, payload, len(payload), *after)

    def describe(self, owner):
        storage, view = C.c_void_p(), View()
        self.call('describe', owner, C.byref(storage), C.byref(view))
        try:
            return json.loads(C.string_at(view.data, view.length))
        finally:
            self.call('bytes_release', C.byref(storage))
class PhysicalResources:
    """Typed immutable host preparation shared by independent physical models.

    Limits count retained datastrips, selected calibrations, geoids and raw
    orthometric HGT tiles. They bound entries, not total live memory: caller
    admission includes construction and outstanding leases. Zero disables reuse.
    Files remain immutable during execution. Replacements rebuild on next open.
    enable_terrain() admits immutable ellipsoidal device tiles explicitly.
    Mutable models, atlas metadata and scratch remain model-owned.
    Close drops this handle; live models keep their native resource leases.
    """

    def __init__(self, *, metadata=0, calibration=0, geoids=0, hgt=0, library=None):
        limits = tuple(operator.index(v) for v in (metadata, calibration, geoids, hgt))
        if any(v < 0 or v > C.c_size_t(-1).value for v in limits):
            raise ValueError("resource entry limits must fit size_t")
        self._lock = threading.RLock()
        self._pid = os.getpid()
        self._native, self._owner = Native(library), C.c_void_p()
        self._native.call("resources_create", *limits, C.byref(self._owner))

    def _guard(self):
        if self._pid != os.getpid() or not self._owner.value:
            raise Sen2VMInputError("physical resources are closed or belong to another process")

    def enable_terrain(self, *, context, capacity_bytes, library):
        """Bind retained ellipsoidal tiles before opening any model.

        Capacity charges actual persistent device extents, including live leases
        after clear_terrain(). Model atlas metadata/scratch and preparation
        temporaries are separate. Context/library stay live until all leases end.
        Full capacity raises native resource-limit status 3; no implicit eviction.
        """
        capacity = operator.index(capacity_bytes)
        if capacity < 0 or capacity > C.c_size_t(-1).value:
            raise ValueError("terrain capacity must fit size_t")
        with self._lock:
            self._guard()
            self._native.call("resources_terrain", self._owner, context, capacity,
                              os.fsencode(library))

    def clear_terrain(self):
        """Evict retained tiles; outstanding model/execution leases remain charged."""
        with self._lock:
            self._guard()
            self._native.call("resources_terrain_clear", self._owner)

    def terrain_info(self):
        """Storage totals and cumulative tile_builds/tile_hits/tile_evictions."""
        with self._lock:
            self._guard()
            values = (C.c_size_t * 9)()
            self._native.call("resources_terrain_info", self._owner, values)
            names = ("capacity_bytes", "charged_live_bytes", "charged_high_water_bytes",
                     "retained_device_bytes", "retained_pinned_payload_bytes", "tiles",
                     "tile_builds", "tile_hits", "tile_evictions")
            return dict(zip(names, values, strict=True))

    def evict_unused_terrain(self):
        """Drop only tiles without Rust handoff or native atlas/execution leases.

        Active cached tiles stay available for reuse. Eviction runs only on this
        explicit call; released storage remains subject to native completion.
        """
        with self._lock:
            self._guard()
            self._native.call("resources_terrain_evict_unused", self._owner)

    def close(self):
        with self._lock:
            if self._owner.value:
                self._guard()
                self._native.call("resources_close", C.byref(self._owner))

    def __enter__(self):
        self._guard()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_owner", None) is not None and self._pid == os.getpid():
            self.close()
