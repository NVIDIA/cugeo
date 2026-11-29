# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA driver VMM allocations for on-demand device tests."""

import ctypes as ct

from cugeo.raster._ffi import cuda_driver


class Location(ct.Structure):
    _fields_ = [("type", ct.c_int), ("id", ct.c_int)]


class Allocation(ct.Structure):
    _fields_ = [
        ("type", ct.c_int),
        ("handle_types", ct.c_int),
        ("location", Location),
        ("win32_metadata", ct.c_void_p),
        ("flags", ct.c_ubyte * 8),
    ]


class Access(ct.Structure):
    _fields_ = [("location", Location), ("flags", ct.c_uint)]


class VirtualMemory:
    def __init__(self, cp, stream, chunks=2, mappings=((0, 1), (1, 1))):
        self.cp, self.stream = cp, stream
        self.driver = cuda_driver.driver()
        u64, size = ct.c_uint64, ct.c_size_t
        for name, arguments in (
            (
                "cuMemGetAllocationGranularity",
                [ct.POINTER(size), ct.POINTER(Allocation), ct.c_int],
            ),
            ("cuMemAddressReserve", [ct.POINTER(u64), size, size, u64, u64]),
            ("cuMemAddressFree", [u64, size]),
            ("cuMemCreate", [ct.POINTER(u64), size, ct.POINTER(Allocation), u64]),
            ("cuMemRelease", [u64]),
            ("cuMemMap", [u64, size, size, u64, u64]),
            ("cuMemUnmap", [u64, size]),
            ("cuMemSetAccess", [u64, size, ct.POINTER(Access), size]),
        ):
            function = getattr(self.driver, name)
            function.argtypes, function.restype = arguments, ct.c_int
        self.device = cp.cuda.runtime.getDevice()
        prop = Allocation(type=1, location=Location(1, self.device))
        granularity = size()
        self.call(
            "cuMemGetAllocationGranularity", ct.byref(granularity), ct.byref(prop), 0
        )
        self.granularity = granularity.value
        self.size = chunks * self.granularity
        self.pointer, self.handles, self.maps = u64(), [], []
        self.call("cuMemAddressReserve", ct.byref(self.pointer), self.size, 0, 0, 0)
        try:
            access = Access(Location(1, self.device), 3)
            for offset, count in mappings:
                handle = u64()
                length = count * self.granularity
                address = self.pointer.value + offset * self.granularity
                self.call("cuMemCreate", ct.byref(handle), length, ct.byref(prop), 0)
                self.handles.append(handle)
                self.call("cuMemMap", address, length, 0, handle, 0)
                self.maps.append((address, length))
                self.call("cuMemSetAccess", address, length, ct.byref(access), 1)
        except BaseException:
            self.close()
            raise

    def call(self, name, *arguments):
        code = getattr(self.driver, name)(*arguments)
        if code != 0:
            raise AssertionError(f"{name}: CUDA driver code {code}")

    def array(self, shape, dtype, *, strides=None, offset=0):
        memory = self.cp.cuda.UnownedMemory(
            self.pointer.value, self.size, self, device_id=self.device
        )
        return self.cp.ndarray(
            shape, dtype, self.cp.cuda.MemoryPointer(memory, offset), strides=strides
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.stream.synchronize()
        for address, length in reversed(self.maps):
            self.call("cuMemUnmap", address, length)
        self.maps.clear()
        for handle in reversed(self.handles):
            self.call("cuMemRelease", handle)
        self.handles.clear()
        if self.pointer.value:
            self.call("cuMemAddressFree", self.pointer, self.size)
            self.pointer.value = 0
