#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware probe: settles which reading of free memory an integrated GPU can allocate.

    tools/gpu_run --exclusive -- uv run python tools/integrated_memory_probe.py \
        [--device D] [--chunk-gib G] [--floor-gib F] [--fill FILE... | --evict FILE...]

On a device with CU_DEVICE_ATTRIBUTE_INTEGRATED set, host and device share one DRAM pool and
cuMemGetInfo's free figure does not count memory the kernel can reclaim, such as page cache. The
probe reads cuMemGetInfo and /proc/meminfo together, then allocates device memory in chunks of G
GiB (default 1), writing each chunk so its pages are committed, past the cuMemGetInfo free figure
it read first. It stops at whichever comes first: the first refusal of cuMemAlloc, or the next
chunk taking MemAvailable below F GiB (default 16), so the host keeps F GiB and never reaches swap
or the OOM killer. It also stops, without allocating, when the host has swap in use or the device
is not integrated (exit 2). Every allocation is freed before it exits.

`--fill FILE...` reads the files first, so their pages sit in the page cache; `--evict FILE...`
drops their clean pages (POSIX_FADV_DONTNEED, which needs no privilege). Run it once each way on
the same files to compare a full and a dropped page cache.

It prints one JSON object per line: `start` (the device, the cuMemGetInfo free and total bytes,
the /proc/meminfo fields in bytes and the app-note estimate), one `chunk` per allocation (the
bytes allocated so far, cuMemGetInfo free and the meminfo fields after it), and `end` (the stop
reason, the bytes allocated, the bytes allocated past the first cuMemGetInfo free figure and past
the first MemAvailable, and the readings after the frees). A failing driver call other than
cuMemAlloc's out-of-memory exits 1.

The app-note estimate follows NVIDIA's CUDA for Tegra application note, "Estimating Total
Allocatable Device Memory on an Integrated GPU Device": host-allocated memory is the used memory
(MemTotal - MemAvailable) less the device-allocated memory (NvMapMemUsed), and the allocatable
memory is MemAvailable plus whatever of the host-allocated memory free swap can hold. Where the
kernel has no nvmap the device-allocated memory is unknown and swap cannot take it, so the estimate
is MemAvailable, as the native library's integrated_allocatable_bytes computes it.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

GIB = 1 << 30
CU_DEVICE_ATTRIBUTE_INTEGRATED = 18
CUDA_ERROR_OUT_OF_MEMORY = 2
MEMINFO_FIELDS = (
    "MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree",
    "KReclaimable", "SReclaimable", "AnonPages", "Shmem", "NvMapMemUsed",
)


def meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, int]:
    """The /proc/meminfo fields MEMINFO_FIELDS names, in bytes; absent fields are left out."""
    fields = {}
    for line in path.read_text().splitlines():
        name, _, value = line.partition(":")
        parts = value.split()
        if name in MEMINFO_FIELDS and parts:
            fields[name] = int(parts[0]) * (1024 if parts[1:] == ["kB"] else 1)
    for name in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
        if name not in fields:
            raise SystemExit(f"integrated_memory_probe: /proc/meminfo has no {name}")
    return fields


def app_note_estimate(fields: dict[str, int]) -> int:
    if "NvMapMemUsed" not in fields:
        return fields["MemAvailable"]
    used = fields["MemTotal"] - fields["MemAvailable"]
    host = max(0, used - fields["NvMapMemUsed"])
    return fields["MemAvailable"] + min(host, fields["SwapFree"])


class Driver:
    def __init__(self, device: int) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check("cuInit", self.lib.cuInit(0))
        self.device = ctypes.c_int()
        self.check("cuDeviceGet", self.lib.cuDeviceGet(ctypes.byref(self.device), device))
        integrated = ctypes.c_int()
        self.check("cuDeviceGetAttribute", self.lib.cuDeviceGetAttribute(
            ctypes.byref(integrated), CU_DEVICE_ATTRIBUTE_INTEGRATED, self.device))
        self.integrated = bool(integrated.value)
        self.context = ctypes.c_void_p()
        self.check("cuDevicePrimaryCtxRetain", self.lib.cuDevicePrimaryCtxRetain(
            ctypes.byref(self.context), self.device))
        self.check("cuCtxSetCurrent", self.lib.cuCtxSetCurrent(self.context))

    @staticmethod
    def check(name: str, status: int) -> None:
        if status != 0:
            raise SystemExit(f"integrated_memory_probe: {name} returned CUDA status {status}")

    def mem_get_info(self) -> tuple[int, int]:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.check("cuMemGetInfo", self.lib.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
        return free.value, total.value

    def allocate(self, size: int) -> int | None:
        """A committed allocation of `size` bytes, or None when the driver is out of memory."""
        pointer = ctypes.c_uint64()
        status = self.lib.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(size))
        if status == CUDA_ERROR_OUT_OF_MEMORY:
            return None
        self.check("cuMemAlloc", status)
        self.check("cuMemsetD8", self.lib.cuMemsetD8_v2(pointer, ctypes.c_ubyte(0x5a), ctypes.c_size_t(size)))
        self.check("cuCtxSynchronize", self.lib.cuCtxSynchronize())
        return pointer.value

    def free(self, pointer: int) -> None:
        self.check("cuMemFree", self.lib.cuMemFree_v2(ctypes.c_uint64(pointer)))

    def release(self) -> None:
        self.check("cuDevicePrimaryCtxRelease", self.lib.cuDevicePrimaryCtxRelease_v2(self.device))


def emit(record: dict) -> None:
    print(json.dumps(record, sort_keys=True), flush=True)


def fill(paths: list[Path]) -> None:
    for path in paths:
        with path.open("rb") as handle:
            while handle.read(64 << 20):
                pass


def evict(paths: list[Path]) -> None:
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--chunk-gib", type=int, default=1)
    parser.add_argument("--floor-gib", type=int, default=16)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--fill", type=Path, nargs="+", default=[])
    cache.add_argument("--evict", type=Path, nargs="+", default=[])
    args = parser.parse_args(argv)
    if args.chunk_gib < 1 or args.floor_gib < 1:
        parser.error("--chunk-gib and --floor-gib must be at least 1")
    chunk, floor = args.chunk_gib * GIB, args.floor_gib * GIB
    fill(args.fill)
    evict(args.evict)

    driver = Driver(args.device)
    first_free, total = driver.mem_get_info()
    first = meminfo()
    page_cache = "filled" if args.fill else "evicted" if args.evict else "as found"
    emit({"event": "start", "device": args.device, "integrated": driver.integrated,
          "page_cache": page_cache, "cache_files_bytes": sum(p.stat().st_size for p in args.fill + args.evict),
          "chunk_bytes": chunk, "floor_bytes": floor, "cuda_free": first_free, "cuda_total": total,
          "meminfo": first, "app_note_estimate": app_note_estimate(first)})
    if not driver.integrated:
        driver.release()
        emit({"event": "end", "stop": "device is not integrated", "allocated": 0})
        return 2
    if first["SwapTotal"] != first["SwapFree"]:
        driver.release()
        emit({"event": "end", "stop": "swap in use", "allocated": 0})
        return 2

    pointers: list[int] = []
    stop = None
    try:
        while stop is None:
            fields = meminfo()
            if fields["SwapFree"] < first["SwapFree"]:
                stop = "swap in use"
            elif fields["MemAvailable"] < floor + chunk:
                stop = "floor"
            else:
                pointer = driver.allocate(chunk)
                if pointer is None:
                    stop = "refused"
                else:
                    pointers.append(pointer)
                    free, _ = driver.mem_get_info()
                    emit({"event": "chunk", "allocated": len(pointers) * chunk, "cuda_free": free,
                          "meminfo": meminfo()})
        last_free, _ = driver.mem_get_info()
        last = meminfo()
    finally:
        for pointer in pointers:
            driver.free(pointer)
    allocated = len(pointers) * chunk
    after_free, _ = driver.mem_get_info()
    driver.release()
    emit({"event": "end", "stop": stop, "allocated": allocated,
          "past_cuda_free": allocated - first_free, "past_mem_available": allocated - first["MemAvailable"],
          "cuda_free_at_stop": last_free, "meminfo_at_stop": last,
          "cuda_free_after": after_free, "meminfo_after": meminfo()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
