<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Batched nvCOMP Deflate TIFF reads

`cugeo.raster.io.nvcomp.DeflateTiffReader` decodes many tiled Deflate TIFF windows
into caller-owned CUDA arrays in one GPU batch. The windows can come from many
files. Every compressed tile is verified before any destination byte is
written.

The ordinary dataset API exposes the same profile through
`read_many(..., backend="nvcomp")`, CUDA `out=`, and `submit_many()`.
Allocating device batches have shape `(requests, 1, rows, columns)` and retain the channel axis. Windows in an ordinary
device batch must have one uniform shape. Set `device_scratch_bytes` on
`read_many()` or `submit_many()` to cap retained device scratch.
`memory_budget_bytes` on `read_many()` applies to batches with explicit
NumPy outputs.

## Install

This surface needs a native library built with the `nvcomp` Cargo feature. A
build without it raises `UnsupportedError`.

The feature compiles against the nvCOMP 6 headers, but `libcugeo_raster.so` does
not link nvCOMP. The first `DeflateTiffReader` loads `libnvcomp.so.6`. If
nvCOMP cannot be loaded, reader creation raises `UnsupportedError` and the
rest of cugeo-raster keeps working.

For Python, build the wheel with the feature in the environment that holds the
checkout-built cugeo-proj of the [README](../README.md#requirements-and-installation),
and install `nvidia-libnvcomp-cu13`, the package of the `nvcomp` extra, from which
cugeo-raster loads nvCOMP. From `cugeo-raster/`:

```console
uv pip install --python .venv/bin/python nvidia-libnvcomp-cu13==6.0.0.12
uv run ../tools/proj_install.py check .venv/bin/python
CUGEO_RASTER_BUILD_NVCOMP=1 uv build --python .venv/bin/python --wheel --no-build-isolation --out-dir dist
uv pip install --python .venv/bin/python --no-deps --no-index dist/cugeo_raster-0.1.0-*.whl
```

Rust, C, and C++ builds do not need pip. Point `NVCOMP_ROOT` at an nvCOMP 6
installation that has `include/nvcomp/deflate.h`, such as the NVIDIA tarball,
the `nvcomp` apt packages, or the pip package directory:

```console
NVCOMP_ROOT=/opt/nvcomp cargo build --release --features nvcomp
```

At run time the normal dynamic loader search finds `libnvcomp.so.6`, for
example through `LD_LIBRARY_PATH` or `ldconfig`. Set `CUGEO_RASTER_NVCOMP_LIBRARY`
to load a specific file instead. Python does not preload the pip package when
that variable is set.

nvCOMP 6.0.0.12 is the runtime dependency.

## Supported images

A request is accepted when its image has all of these properties:

- little-endian classic TIFF or BigTIFF;
- a tiled base or overview image;
- one unsigned 16-bit sample per pixel, BlackIsZero, and no extra samples;
- Deflate compression (TIFF code 8 or 32946);
- predictor 1 or 2;
- orientation 1;
- no sparse tiles.

A request whose image does not match fails the whole call before any
destination is written. GDAL and Rasterio are never used as a fallback.

The [raw UInt8 RGB Deflate fixture set](../tests/data/nvcomp_rgb/README.md)
contains independent GDAL oracles for another profile. Its presence does not
enable or qualify UInt8 RGB reads on this reader.

## Read windows

```python
import cupy as cp
from cugeo.raster.lowlevel import RasterSource
from cugeo.raster.io.nvcomp import DeflateTiffReader, DeflateTiffRequest

stream = cp.cuda.Stream(non_blocking=True)
sources = [RasterSource(path) for path in paths]
with stream, DeflateTiffReader(stream=stream, host_threads=8) as reader:
    outputs = [cp.empty((512, 512), dtype=cp.uint16) for _ in sources]
    requests = [
        DeflateTiffRequest(source, (1024, 2048, 512, 512), out)
        for source, out in zip(sources, outputs)
    ]
    with reader.submit_many_into(requests) as pending:
        receipt = pending.complete()
```

Each destination must be a writable 2-D CUDA array with the window's height and
width and a native UInt8, UInt16, Int16, Int32, Float32 or Float64 dtype.
Positive sample-aligned strides are allowed. UInt16 decode storage is converted
directly into each destination using the
[read conversion rules](array-contract.md#types-and-numerical-rules).
Destinations in one call must not
overlap. Create the arrays and call `submit_many_into` inside `with stream:` so
that their CUDA Array Interface stream matches the reader's stream.

The optional `image_index` field of `DeflateTiffRequest` selects an overview.
It defaults to `0`, the base image.

## Submit without waiting

`submit_many_into` finishes compressed file reads and enqueues device work.
It returns a `DeflateTiffPending` owner. Submit up to two batches with disjoint
outputs, then call `complete()` and `close()` on each:

```python
first = reader.submit_many_into(first_requests)
try:
    second = reader.submit_many_into(second_requests)
    try:
        first_receipt = first.complete()
        second_receipt = second.complete()
    finally:
        second.close()
finally:
    first.close()
```

`query()` reports device completion without waiting. `complete()` returns a
receipt or raises `DeflateTiffIntegrityError`; repeated completion returns the
same receipt. `close()` drains work and returns the resource bank for reuse.
Close remains required after completion. Closing the reader or source does
not cancel pending work. Each pending owner retains its output and stream
owners until close succeeds. An early close waits without reporting per-request
integrity results; call `complete()` when those results are needed.

The two banks use the reader's explicit stream. Reading and preparing the
second batch can overlap the first batch's GPU work; GPU batches remain
ordered on that stream. A third pending submission fails before file reads
or output mutation. Caller outputs must be disjoint from other in-flight
outputs; aliasing is not checked.

## Iterate over chips

```python
import cugeo.raster

with cugeo.raster.open("B02.tif") as dataset:
    chips = dataset.iter_chips(256, batch_size=128, decode_tiles=128)
    try:
        for batch in chips:
            consume(batch.data)
    finally:
        chips.close()
```

[`examples/geotiff_chip_batches.py`](../examples/geotiff_chip_batches.py)
provides a runnable version with a `consume()` function for your GPU
preprocessing or model. With CuPy and an nvCOMP-enabled cugeo-raster installation:

```console
python examples/geotiff_chip_batches.py B02.tif --max-batches 1
python examples/geotiff_chip_batches.py B02.tif --torch --max-batches 1
```

The optional `--torch` mode requires PyTorch. It converts UInt16 chips to
float32 on the GPU and shares that allocation through DLPack; it does not
normalize values or copy pixels to the host. `--max-batches` closes the
iterator on early exit, draining prefetched work.

`decode_tiles` bounds the unique native tiles in a decode wave.
`batch_size` bounds the chips yielded to the consumer. Windows sharing a tile
stay in the same wave when memory permits, including inward-overlapping edge
chips. A connected group that exceeds the tile budget is rejected. The iterator prefetches the
next wave and covers the source without padding or duplicate windows.

Each yielded array is a view of its wave's CuPy output. Its owner keeps that
entire output allocation alive, and subsequent iteration never overwrites
retained pixels. Several yielded batches share the wave's receipt; its counts
and timings describe the complete wave, not each view. Close the iterator
when stopping early to drain prefetched work.

`memory_budget_bytes` defaults to 1 GiB and must be a positive integer that fits
uint64 and size_t. It bounds the complete iterator-retained output backings
plus native tracked/requested device storage across both banks. The iterator
reserves output capacity O and gives the native reader the remaining cap
N = B - O. Native admission alone sizes compressed upload, maps, decoded tiles
and codec scratch, including cached capacities and growth.

The first, middle and last suspended slices retain and charge their entire
wave output. Output uses a separate `cudaMalloc` allocation per wave, released
with `cudaFree` after its last reference; these calls may block or synchronize
the device. Caller-only yielded outputs are excluded only after every iterator
reference is gone. Their pixels remain valid after advance and iterator or
source close. Compressed host bytes and pinned storage are excluded; pinned
staging has a separate default 512 MiB cap. This is not a physical CUDA,
driver, allocator-cache or opaque foreign-memory bound.

Before allocating output, the iterator retires incompatible idle native state.
A native code-8 resource refusal can reduce ordered output candidates or
prefetch; after draining, the iterator can retire cached maxima and retry.
A positive budget that cannot fit one chip and its minimum native schedule
raises resource-limit code 8. IO, corruption and context failures propagate
without resource retries. There is no CPU fallback.

Iterator wave receipts add `iterator_budget_bytes` (B),
`iterator_output_capacity_bytes` (O), `iterator_native_capacity_bytes` (N),
`iterator_output_retained_bytes` (full backings retained at delivery), and
`iterator_output_peak_bytes` (observed output-request high-water). Direct
batch receipts leave them unset. Native `device_capacity_bytes` remains its
aggregate completion snapshot, and bank facts keep their existing meanings.
TIFF exposes no native lifetime peak; separate peaks must not be summed into a
simultaneous total. These defaults are not tuned from measurements.

## What a call does

```text
files --pread, host threads--> pinned staging --one copy--> GPU
  GPU: nvCOMP batched inflate -> verify every tile -> undo predictor
       -> copy windows into caller arrays (verified requests only)
  GPU --small copy--> per-request status on the host
```

1. cugeo-raster finds the tiles that each window touches. A tile shared by
   several windows of the same `RasterSource` is decoded once.
2. Host threads read the compressed tiles into pinned staging and check each
   zlib header: method, window size, header checksum, and no preset
   dictionary.
3. One host-to-device copy uploads the tiles and descriptors.
4. One nvCOMP batched Deflate call decompresses every tile.
5. A GPU kernel rejects any tile whose nvCOMP status is not success, whose
   decompressed size differs from the tile size, or whose Adler-32 checksum
   differs from the zlib trailer.
6. The predictor is undone. Only requests whose tiles all passed are copied
   into their destinations.
7. `complete()` waits for the device and reads the status of each request.

Keep the pending batch open until you observe completion. Use its context
manager or call `close()` in a `finally` block to release it on success or
failure. The reader's CUDA context is made current for the operation and
restored afterward.

## Failures

`pending.complete()` raises `DeflateTiffIntegrityError` when at least one request
fails verification. `error.receipt.results` holds one `DeflateTiffResult` per
request, in request order:

| `status` | Meaning |
| --- | --- |
| `COMPLETED` | Every tile passed; the destination holds the window. |
| `ZLIB_HEADER_INVALID` | A tile's zlib header is invalid or uses a preset dictionary. |
| `STREAM_TOO_SHORT` | A tile has fewer bytes than a zlib header and trailer. |
| `DECOMPRESS_FAILED` | nvCOMP reported a failure; `nvcomp_status` holds its code. |
| `SIZE_MISMATCH` | nvCOMP produced a different number of bytes than the tile holds. |
| `CHECKSUM_MISMATCH` | The Adler-32 of the output differs from the zlib trailer. |

A failed request leaves its destination unchanged. `first_failed_tile` is the
row-major tile index in the image. Other requests in the call are unaffected
unless they share the failed tile.

These errors fail the whole call before any destination is written:
unsupported images, out-of-bounds windows, wrong destination shape or unsupported dtype,
destination bounds, file read errors, and exceeded memory caps.

A CUDA or nvCOMP launch error after submission also fails the whole call. The
call waits for the stream before it returns, but destination contents are then
unspecified.

## Memory, copies, and timing

- The reader keeps pinned staging and device scratch between calls. By
  default it grows them with `cudaHostAlloc` and `cudaMalloc`. Pass
  `device_resource` and `pinned_resource`, each a
  [memory resource](memory-resources.md) of the matching residency bound to
  the reader's context, to allocate that memory on the reader's stream instead;
  the device resource must guarantee 256-byte alignment and the pinned one
  64-byte. Each resource supplies every allocation of its residency in both
  banks. The reader keeps the resource until the reader and its last pending
  batch are closed, and its frees have completed when they are. A call that
  a resource cannot hold fails with `CugeoRasterError` whose `code` is `8`
  (`CUGEO_RASTER_RESOURCE_LIMIT`) before it reads or writes anything.
  Submission does not wait for device work with either allocator. Growing or
  freeing a bank synchronizes the whole device when it frees default
  allocations, and the reader's stream when it frees resource allocations.
  Warm submissions reuse its buffers.
- `max_pinned_bytes` and `max_device_bytes` cap that retained memory. A call
  that would exceed a cap fails before it reads or writes anything.
  The caps include both banks, even when one has pending work.
- Device scratch holds the compressed tiles and every decompressed tile. Its
  size is roughly the compressed bytes plus the full decompressed size of each
  touched tile.
- The receipt reports bytes read from files, host-to-device and
  device-to-host bytes, decompressed and output bytes, retained capacities,
  and host-read, host-prepare, device, and total times.
  Capacities are aggregate snapshots frozen when completion is first observed.
  `bank_index`, `bank_reused`, `device_allocation_calls`, and
  `pinned_allocation_calls` identify the selected bank and its cumulative
  successful allocation counts. Repeated warm use should keep those counts
  unchanged. `device_resource` and `pinned_resource` hold each resource's
  ledger when completion was first observed, or `None` without one.
  Completion wall time includes time until the caller first observes
  completion.

## Performance limits

nvCOMP's CUDA Deflate backend decompresses each tile serially. One call
therefore takes roughly as long as the slowest tile, even for a single small
window. On an RTX 6000 Ada, a 1024 x 1024 UInt16 tile takes more than 100 ms.
Throughput comes from batching hundreds of tiles per call. See the
[Element 84 measurements](characterization.md) for measured workloads.

## Sanitizer status

Compute Sanitizer memcheck reports no errors on the focused nvCOMP 6.0.0.12
GPU tests. Historical racecheck and initcheck runs with nvCOMP 5.3 reported
shared-memory hazards and uninitialized global reads inside its
`inflate_kernel`, including on valid input; cugeo-raster's own kernels were
clean under all three tools in those runs. Racecheck and initcheck have not
been run with nvCOMP 6.0.0.12. The size and Adler-32 checks reject any output
that differs from the compressed stream.

## C and Rust interfaces

The C ABI is `cugeo_raster_deflate_tiff_reader_create_v1`,
`cugeo_raster_deflate_tiff_reader_read_many_v1`, and
`cugeo_raster_deflate_tiff_reader_release_v1` in `cugeo/raster/raster.h`. The C read call
returns success when the batch ran, and reports verification failures in the
per-request result array. Rust exposes `cugeo_raster::DeflateTiffReader`.
Asynchronous calls use `cugeo_raster_deflate_tiff_reader_submit_many_v1` and
`cugeo_raster_deflate_tiff_batch_query_v1`, `complete_v1`, and `close_v1`. C close
takes a pointer to the pending handle and clears it only after successful
cleanup. Rust exposes `DeflateTiffPending`; its unsafe submission contract
requires destination and stream ownership through successful close.

## Test commands

```console
CUGEO_RASTER_RUN_NVCOMP_GPU=1 tools/test-gpu.sh --skip-nvimagecodec
python3 benchmarks/benchmark_nvcomp_deflate_tiff.py B02.tif --workload full
CUGEO_RASTER_LIBRARY=target/release/libcugeo_raster.so PYTHONPATH=. \
  python3 benchmarks/benchmark_geotiff_chips.py B02.tif --output /tmp/chips.json
```

The chip benchmark checks all emitted pixels against Rasterio before timing,
sweeps tile-wave sizes, and omits performance results when another process
shares the GPU. Validation copies are outside the timing boundary.
