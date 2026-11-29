<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepared-input controls and profiling

These on-demand controls consume independently prepared geometry and reference
outputs. Use the [split callable pipeline](README.md) to compute fresh physical
nodes from raw L1B resources. GDAL and Rasterio belong to the reference
environments; they are not required by that runtime.

## Full native bands

`full.py` runs complete bands from a prepared comparison packet. The packet's
`DESTINATIONS.json` supplies the authoritative full affine grids, source paths,
source hashes, and native image shapes. Its `reference-outputs` directory supplies
the retained reference grids and both engines' independently prepared TIFF outputs.
The source TIFF/JP2 values and geometry belong to the packet, not this runner.
`--inverse cuda` selects the local CUDA inverse; `--inverse cpu` selects the
certified host implementation explicitly. CUDA is the full-band runner's default.
There is no automatic CPU inverse fallback.

Use the [isolated build](README.md#reproduce-the-native-builds) with `cuda,nvjpeg2k`,
Rust 1.85.1, an existing nvJPEG2000 0.12 installation, and production CUDA flags.
Set `NVJPEG2K_ROOT`, `CUGEO_PROJ_LIBRARY`, private Cargo/uv cache directories,
and `CUGEO_GPU_RUN` to the installed resources before building.

Set `TEST_BINARY` to `$CUGEO_CUDA_TEST_BINARY` from the build environment, `COMPARISON_PACKET` to the
prepared input directory, and `OUTPUT` to a private output directory. Run:

```bash
uv run --offline --no-sync --project cugeo-raster python "$CUGEO_GPU_RUN" \
  --timeout 1800 -- python cugeo-raster/experiments/native_ortho/full.py \
  --root "$COMPARISON_PACKET" --output "$OUTPUT" --binary "$TEST_BINARY"
```

For qualified expanded geometry, also supply
`--preparation-manifest "$COMPARISON_PACKET/EXTENDED-READY.json"`. This selects
each descriptor's qualified reference grid and the matching independent reference
outputs, while retaining the authoritative destination manifest. Use a fresh
output directory for every execution. `--compare-only` validates retained outputs.

`--case` and `--bands` select diagnostic subsets. Each full band writes both
Float32 TIFFs, pixel statuses, stage records, and a tiled comparison of every
output pixel against both references. Diagnostic mode adds source maps and
focused actual GPU queries; CPU diagnostics also retain certified source errors. The TIFF roundtrip checks dtype, nodata, CRS,
geotransform, dimensions, and pixels. Missing outputs and unmatched requests
fail. A subset does not establish completeness of the ten-granule workload.
`focus_full.py OUTPUT_BAND_DIRECTORY` checks CPU diagnostics against the independent
Fraction/quadratic-field model and an input-derived DN bound. CUDA diagnostics use
`qualify_cuda.py focused --band-output OUTPUT_BAND_DIRECTORY --output REPORT`.

The original grid registration convention is retained. A packet whose geometry
and recorded outer domain leave part of the physical source uncovered cannot
qualify a full-image comparison by omitting the missing pixels. Such a packet
needs a geometry/preparation decision before benchmark eligibility.

Native mode uses cuGeo's JP2 parser and nvJPEG2000 decoder, an exact CUDA UInt16
to Float32 conversion, CUDA projection, the selected inverse, and CUDA sampling.
GDAL decodes an external verification array and writes/compares TIFFs; it performs
no runtime inverse or sampling for cuGeo. Physical geometry is the retained
reference grid; a combined workflow measurement must include its preparation
separately. Timing or profiling a diagnostic subset cannot qualify a full-granule
benchmark.

## Local CUDA inverse

Build both local DSOs and the optimized Rust control driver through admission, using
private Cargo/uv directories, the pinned Rust toolchain, an existing CUDA-enabled
cugeo-proj DSO and nvJPEG2000 SDK. The CUDA toolkit needs its NVTX3 headers.
Select the architecture for the actual device; compute capability 8.9 uses:

```bash
uv run --offline --no-sync --project cugeo-raster python "$CUGEO_GPU_RUN" \
  --timeout 900 -- python cugeo-raster/experiments/native_ortho/build_cuda.py \
  --output "$LOCAL_BUILD" --gpu-run "$CUGEO_GPU_RUN" --arch 89
source "$LOCAL_BUILD/run.env"
```

The builder reads the production CUDA flags, snapshots the source, and records
compiler, source, binary, helper and projector identities in `BUILD.json`.
It creates no installed API, feature or dependency. `--kernel-library` accepts
an immutable kernel artifact whose producer provenance must be retained.

The Rust adapter derives each cell from the existing closed `Cells` domain and
conservative `Bounds`, uploads that small metadata once per band, and retains
all buffers on an explicit nonblocking stream. Destination coordinates flow
through CUDA projection, in-place CUDA inverse, GPU status normalization, and
both existing `SourcePixelMap` samplers. The explicit host-output route downloads
one completed chunk for file output; device residency is described below. Normal CUDA execution has no query download or source-map
upload. Decoder finalization retains its existing completion boundary.

Raw inverse status is 0 unique, 1 absent, 3 upstream coordinate failure,
4 ambiguous, or 5 unresolved. Ambiguity and uncertainty are counted separately
on the GPU and become sampler status 3. The sampler applies half-open source
coverage after inverse multiplicity. Image sampling applies the shared
mapped-pixel nodata gate, excludes other invalid nonzero-weight neighbors,
and normalizes surviving weights. Fill, validity and Float32 conversion
follow the raster pixel contract.

The local kernel uses guarded FP64 handling, CUDA double-double refinement and
small exact predicates for difficult boundaries. Its qualification is finite
analytic and authentic-image agreement; it does not return the CPU solver's
algebraic certificate or a universal source-error enclosure. Unsupported
numerical decisions remain visible as unresolved. The production CPU inverse
and its retained refinement budget are unchanged.

`CUGEO_FULL_DIAGNOSTICS=1` retains full source maps, raw inverse statuses and
focused actual projected queries for independent checks. It also performs
diagnostic device-to-host copies. CUDA diagnostics supply no fabricated
source-error certificate. `CUGEO_FULL_DIAGNOSTICS=0` omits these large artifacts.
The per-band record reports diagnostic bytes, raw inverse populations, CUDA
event stage times, known driver allocations, and unknown foreign allocation
facts explicitly. The known allocation figure excludes the transient UInt16
decode plane and opaque codec/projector storage.

`qualify_cuda.py` owns independent decoded-input analytic, focused-query and
full-image acceptance. `measure_cuda.py` requires complete full-image and
analytic qualification, exclusive quiet admission, fresh outputs and an
explicit CPU or CUDA mode. It validates every output after timing. Its optional
Nsight capture is separate from unprofiled timing. `profile_check.py` requires
actual inverse, projection, decode and both sampler kernels in every band's
process, plus corresponding NVTX stages and copies. Device-resident profiles
also require zero DtoH during processing and complete post-processing exports.

## Device-resident results

Pass `--output-residency device` to `full.py` for complete destination planes
on the GPU. The explicit `host` route retains bounded per-tile export.
Device residency requires CUDA inversion and sufficient memory for the full
coordinate, output, status and validity planes; it has no automatic host route.
Checked extents and available device memory guard known allocations. Decoder
and projector allocations are additional opaque storage and may exhaust memory.

The private Rust `DeviceResult` retains both full Float32 output planes, byte
statuses and packed LSB-first validity, borrowing the live context and explicit
stream. It drains that stream before releasing its buffers. A downstream GPU
summary consumes all three planes after completion; full export follows while
the owner remains live. This is a local native consumer interface, not a public
Python object or an installed ABI.

Projection runs once for the full band. Inverse and sampling tiles queue on
the same nonblocking stream. Their leases remain live through final completion;
a GPU merge preserves validity across unaligned tile boundaries and tail bits.
The decoder retains its existing finalization wait. There are no per-tile
host waits or output downloads in this route.

`measure_cuda.py --mode cuda` selects device residency by default. Its primary
`native_processing_seconds` is the native driver's direct entry-to-completion
clock: metadata/setup, native JP2 parse/decode/cast, projection, inverse,
sampling and the final stream wait. Full outputs remain on the device at that
boundary. Process launch and Rust test dispatch precede the internal timer.
Full output exports, GPU aggregate downloads, source verification, NPY spooling,
TIFF encoding and all external comparisons follow it. Every measured invocation
still exports and validates every pixel after timing. Physical-model preparation
remains external and excluded. The receipt separately records invocation wall
time, host export/validation time and CUDA event stages.

Pass `--output-residency host` to measure the bounded export route explicitly;
its primary interval remains process wall time including NPY spooling. These
boundaries differ and their ratios are not a matched performance comparison.
The separate `benchmark.py` reference harness explicitly uses host output.

## Persistent native sessions

`session.py` prepares an ordered JSON job list and NPY numeric metadata, then
launches `native_ortho_session` once. All jobs and repetitions run in that native
process with one retained CUDA context, nonblocking stream and explicit
JPEG2000 pool. Supply the same root/preparation manifest and isolated binary as
`full.py`; select `--case` and `--bands` for a diagnostic subset. With no subset,
the session processes all 130 full native-resolution bands in one invocation.

Use `--epochs 4 --warmups 1` for an excluded first batch followed by three warm
repetitions. Every epoch decodes every full original compressed image, generates
each job's destination grid, projects it, solves its inverse and samples both
filters. Decoded results are never cached across epochs. Immutable compressed
snapshots, native per-image bindings, cells, plans, full result/source buffers
and shared decode/map/validity workspace remain allocated. Each job uses its own
source dimensions, registration, geotransform and geometry.

The shared codec retains its native handle, decode state and scratch resource
owners across source changes. Its existing slot rebind reparses a changed
codestream and retains the required decoder completion/rebind waits. Projection
workspace reuse finalizes the preceding projection lease. There are no per-tile
host waits. Sampler execution handles stay live through batch completion.

Both full output planes, statuses and packed validity for every job remain on
the GPU until batch completion and a downstream GPU consumer. Each epoch then
exports every complete result to its own directory before the next measured
epoch. NPY export, aggregate reads, optional `--verify-source` decoded-source
export, TIFF writing and independent comparisons occur outside processing.
All selected jobs and epochs must pass both references; empty selections fail.

The native receipt separates session setup, direct entry-to-first-completion,
and per-epoch processing clocks. Warm intervals exclude setup/read/parse and
allocation already retained by the session; they include decode and slot
rebind, per-job grid/projection/inverse/sampling and final stream completion.
Physical geometry preparation and OS process/test dispatch remain
outside these native clocks. Warm-session times and fresh-per-band times have
different boundaries and must not be divided into an unqualified speedup.

`--profile --audit-library PATH` runs the same persistent workload under Nsight
and a local SDK-call interposer. The interposer is only for profiling, not
unprofiled timing. `session_profile.py` requires one actual CUDA PID/context,
all epoch/job kernels, one retained SDK handle/decode state, a real full decode
call per job/epoch, zero DtoH inside processing, and complete exports afterward.
Source changes may create new parser objects; those counts are reported.

The pool uses the library's explicit default resource capacities and one serial
lane. Known full-batch outputs, source planes, models and shared workspace are
checked against available memory with that codec capacity before allocation.
Opaque SDK/module storage is additional; resource errors terminate the session.
This private session mode creates no installed API or production dependency.
