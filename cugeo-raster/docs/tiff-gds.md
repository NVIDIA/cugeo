<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experimental uncompressed TIFF GDS read

The native `gds` feature adds one explicit direct-cuFile storage path. It is
deliberately smaller than the native TIFF host reader: one complete, non-edge
tile from a native-endian, uncompressed, contiguous-planar TIFF or BigTIFF can
be read into a caller-owned, packed BIP CUDA array. Exact supported dtypes are
`uint8`, `uint16`, and `float32`; photometric interpretation is limited to
BlackIsZero and RGB so the stored samples need no color or polarity transform.

```python
with cugeo.raster.open("aligned-tiled.tif") as dataset:
    result = cugeo.raster.io.gds.read_tile_into(
        dataset, output, window=cugeo.raster.windows.Window(0, 0, 256, 256)
    )
    assert result.receipt.backend == "direct-cufile-gds"
```

During the initial dataset pathname open, the TIFF owner opens both its normal
buffered parser description and an `O_DIRECT` transport description, then
fstat-binds them to the same device/inode/size/mtime/ctime identity before
retaining either for GDS. Failure to acquire `O_DIRECT` does not break ordinary
dataset reads; it records a typed GDS-unavailable state that fails only an
explicit GDS call. The GDS call duplicates the retained `O_DIRECT` description
and passes that duplicate to `cuFileHandleRegister`; it never reopens a
pathname. Path replacement, symlink retargeting, and later working-directory
changes therefore cannot redirect the transport away from the parser's inode.
Tile selection is one checked native chunk-index lookup and does not allocate
or scan the complete chunk list.

Immediately before a read, the parser description and retained transport must
still match each other completely. They must match the full post-parse identity,
except for one narrow pathname-replacement case: device/inode/size/mtime remain
identical while the retained inode's link count decreases by exactly one. That
exception admits the expected ctime change caused by replacing its sole name;
ctime drift with an unchanged link count remains a hard failure. The duplicate
is then checked against the retained description. Tests cover both pathname
replacement and an adversarial same-size in-place tile overwrite whose mtime is
restored; the latter fails on ctime before submission. This is not a content
hash and does not claim to resist privileged restoration of every inode field,
combined mutation plus link manipulation, or storage corruption; callers must
treat the opened dataset as immutable.

The file offset, transfer size, and destination device pointer must all be
4096-byte aligned. The adapter opens the process-global cuFile driver once and
intentionally keeps it open until process exit, so it cannot close the driver
under another library's in-flight work. Before each read it records the runtime
version and control flags and rejects `allow_compat_mode`, `force_compat_mode`,
and `prefer_io_uring`. It resolves the destination pointer's CUDA context and
device, temporarily binds that context, registers the complete destination via
`cuFileBufRegister`, registers the retained descriptor, and invokes synchronous
`cuFileRead`; cleanup deregisters both resources and restores the prior context.
If another library already opened the driver, cugeo-raster records shared ownership
and still never closes it. cugeo-raster rejects a child using a dataset that
cugeo-raster opened before `fork()`, and its native adapter rejects a child when
cugeo-raster initialized its own driver state in the parent. That is the complete
detection boundary: cugeo-raster cannot detect inherited cuFile state initialized
only by another library before cugeo-raster was loaded or first used. Because
NVIDIA defines child use of cuFile state as unsupported, callers must not use
this GDS path in a child if any library initialized cuFile in the parent. Such a
child must `exec()` a fresh process, or the application must establish that no
pre-fork cuFile state existed. The success receipt's `fork_policy` records this
split library/caller contract; it does not claim arbitrary inherited-state
detection.

Success additionally requires cuFile level-3 statistics to have already been
started by the application/configuration. The adapter does not change or reset
these process-global counters. Inside its operation mutex it takes before/after
snapshots and accepts only an exact attributable delta: one total read, the
expected byte count, zero POSIX reads, and exactly one NVFS or P2P direct read.
Concurrent same-process cuFile traffic makes the delta ambiguous and fails the
call after submission; the destination must then be discarded. A successful
typed receipt publishes these deltas, buffer/context diagnostics, `F_GETFL`
flags proving `O_DIRECT`, device/inode, operation name, and exact transferred
byte count. Exact byte count alone is not treated as proof. There is no KvikIO global-setting race,
no GDAL/POSIX fallback, and the ordinary `read()` route is unchanged.

This counter proof has an explicit cooperative-process precondition. Level-3
cuFile telemetry is process-global, not a transactionally correlated per-call
receipt. Other cuFile users in the process must not call `StatsStart`,
`StatsStop`, `StatsReset`, `DriverClose`, or mutate routing configuration while
this path is active. Stable GPU UUID sets, target/other-GPU monotonic counters,
the embedded global L1 read counters, and pre/post statistics level are checked,
but a hostile reset plus carefully interleaved traffic is outside the claim.
Disabled/stopped/ambiguous proof is reported as unavailable/error, never as a
successful direct read. NVIDIA's exact counter semantics for this call have not
been qualified on a live host, so this
is a static implementation candidate, not a GDS performance or execution
qualification.

The receipt reports zero cugeo-raster H2D, D2H, D2D, and conversion bytes. The
caller destination is explicitly registered for direct DMA; any registration
failure aborts before submission rather than permitting cuFile's pinned-buffer
staging behavior. Foreign cuFile host/device memory remains `None`, never a
fabricated zero. Because
`cuFileRead` is synchronous, every successful call reports one explicit
host-blocking device-completion wait.
Failures proven during eligibility and preflight checks precede submission and
leave the destination unchanged. Once `cuFileRead` is submitted, any returned
error means the caller-owned destination may be partially or completely
modified and no success receipt is valid. This includes I/O or short-read
errors and failures in the post-read statistics snapshot, statistics level,
or route delta or routing-configuration proof. The caller must discard or
reinitialize that destination before reuse. A failure to prove buffer
deregistration or restoration of the caller's prior CUDA context is terminal:
the process aborts rather than returning an untracked registration or control
under the wrong context.

Unsupported cases include strips, compressed tiles, planar-separate data,
partial edge tiles, multi-tile windows, band selection/reordering, endian
conversion, WhiteIsZero/palette/YCbCr or other transformed photometrics,
non-packed output, unaligned file/device ranges, asynchronous streams, remote
objects, and automatic backend selection. nvCOMP is not part of this path.
The call does not accept a CUDA stream or insert ordering against prior work.
Python therefore preserves and inspects CUDA Array Interface stream metadata
and accepts only an absent or `None` producer stream; the caller must quiesce
all access before publishing that state. A producer stream of `0` raises
`ValueError`, as on every CUDA Array Interface input. The native C ABI has the same
caller-quiescence precondition. Success means the synchronous read itself has
completed before return.

## Build and installed-wheel contract

There is no GDS Python extra or KvikIO dependency. The native feature requires
the CUDA toolkit's `cufile.h` and external `libcufile.so` from the same
`CUDA_HOME`; that toolkit installation is the exact dependency boundary and
is intentionally not silently installed or bundled by pip. Build the feature
wheel with the statically checked candidate versions (CUDA SDK 13.1.1 and
`libcufile.so.1.16.1`), in the environment that holds the checkout-built
cugeo-proj of the [README](../README.md#requirements-and-installation), from
`cugeo-raster/`:

```console
# From NVIDIA's configured Debian/Ubuntu CUDA repository:
sudo apt-get install \
  cuda-toolkit-13-1=13.1.1-1 \
  libcufile-13-1=1.16.1.26-1 \
  libcufile-dev-13-1=1.16.1.26-1
uv run ../tools/proj_install.py check .venv/bin/python
CUDA_HOME=/usr/local/cuda-13.1 CUGEO_RASTER_BUILD_GDS=1 \
  uv build --python .venv/bin/python --wheel --no-build-isolation --out-dir dist
uv pip install --python .venv/bin/python --no-deps --no-index dist/cugeo_raster-0.1.0-*.whl
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Install and test that exact wheel outside the source tree. The default wheel
contains the Python API but its native entry point fails closed as unsupported;
only a feature wheel contains and links the adapter. The receipt records the
actual cuFile driver major/minor version used at runtime.
Other CUDA/cuFile versions are not covered by this candidate's static and
installed-wheel evidence.

## Live qualification

Use a local filesystem configured for GPUDirect Storage with
`allow_compat_mode=false`, `force_compat_mode=false`, no preferred io_uring
route, and `profile.cufile_stats=3`. The chosen TIFF tile offset and byte count must be
4096-byte aligned. The caller's CuPy allocation is aligned by the tool. With
the NVIDIA `nvidia-fs` driver loaded, use an absolute cuFile configuration path
whose `properties.allow_compat_mode` value is `false` and whose `profile`
section contains `"cufile_stats": 3`:

```console
export CUFILE_ENV_PATH_JSON=/absolute/path/to/cufile-direct-only.json
test -r /proc/driver/nvidia-fs/stats
```

Place the file on the GDS-backed mount and verify that the selected entries in
its `TileOffsets` and `TileByteCounts` arrays are both divisible by 4096. The
file must also satisfy the exact subset above; ordinary `gdal_translate
-co TILED=YES` output does not by itself guarantee aligned tile offsets. With
the feature wheel installed in a clean environment, run exactly:

```console
python3 tools/qualify-tiff-gds.py \
  /gds-mount/aligned-tiled.tif TILE_X TILE_Y --samples 20
```

The tool requires CuPy and GDAL only for allocation and an external correctness
oracle; neither is a runtime fallback. It validates the cold read and every
measured warm read against GDAL. Missing CuPy/GDAL, an unsupported filesystem,
or a rejected driver configuration is `unavailable`; an output mismatch is
`failed`; an unexpected execution problem is `error`. Only a `qualified-local-cell`
packet is live evidence, and it is not a portable GDS or performance claim.
No qualified-local-cell packet has been recorded.
