---
name: cugeo-raster-accelerated-io
description: Implement, debug, review, or benchmark cugeo-raster GPU raster I/O, codec, and storage paths. Use for external GDAL oracle comparisons, direct nvTIFF, nvImageCodec, nvJPEG/nvJPEG2000/nvCOMP, TIFF/COG ROI or overview decode, device encode, KvikIO/cuFile/GDS, and file-to-device backend diagnostics.
---

# cugeo-raster Accelerated I/O

Keep storage, container parsing, codec execution, metadata, and raster compute
as separate observable layers. Read `docs/architecture.md`, the relevant
adapter under `kernels/io/`, its Rust wrapper, C ABI, Python binding, and the
fixture metadata before changing the path.

## Current stack and roles

- GDAL is test/benchmark tooling only. It must not be a Cargo feature, linked
  library dependency, runtime backend, fallback, Python API dependency, or
  shipped artifact. Oracle programs link it directly and allowlist GTiff.
- Direct nvTIFF 0.9 is the currently GPU-qualified TIFF decode path. It decodes
  the first IFD unchanged into packed interleaved caller-owned device memory;
  full and ROI UInt16 C3 output match GDAL on the RTX 6000 Ada. Scalar and
  prepared reads also accept tiled BlackIsZero UInt16 C1 Deflate/predictor 2.
  Deflate corruption may return success with undefined pixels; use the
  verified nvCOMP reader when compressed tile integrity must be checked.
- nvImageCodec 0.9 remains an optional unified adapter. On the current RTX 6000
  Ada lane, the exact nvTIFF-extension path completes with one framework worker
  after the future's host-side scheduling is joined before recording the
  caller-stream event; scalar, eight-ROI, and 64-request 128/512-square
  correctness probes pass. Two framework workers still stall under a hard
  timeout. Keep multi-ROI private and scheduler promotion stopped unless a new
  exact matrix proves the relevant ownership/concurrency contract. Do not hide
  a timeout or unsupported extension with fallback.
- nvJPEG, nvJPEG2000, and nvCOMP are codec engines/components, not GeoTIFF or
  metadata layers.
- KvikIO/cuFile/GDS are storage transports, not decoders. Do not claim GDS from
  a device-resident decode destination.

Verify installed versions and upstream API behavior when the task depends on
them; NVIDIA codec packages evolve independently.

## Adapter shape

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

For a direct foreign codec:

1. keep API-specific handles and cleanup in a minimal C++ adapter under
   `kernels/io/`;
2. validate path, window, TIFF image information, sample type, bands, pitch,
   packed restrictions, and extent before submission;
3. enqueue on the caller's explicit non-default stream;
4. record a completion event and return an opaque execution handle;
5. make query/wait/release safe, including APIs that require stream completion
   after a failed decode;
6. wrap it in Rust for error translation and lifetime ownership;
7. expose versioned C ABI functions and a thin CUDA Array Interface Python
   method without copying;
8. gate build/link/runtime dependencies behind a focused Cargo/Python feature.

No C++ exception or Rust panic may cross the ABI. Avoid global codec instances
until thread/context/workspace concurrency has a tested ownership design.

## Metadata and output policy

An accelerated pixel decoder does not replace a native metadata layer. Report
which owned layer supplied transform, CRS, area/point convention, nodata, mask,
scale/offset, color interpretation, and overviews. GDAL may validate those
results from outside the product but may not supply them at runtime. Do not
reorder GIS bands as RGB or apply color/radiometric conversion implicitly.
Pixel-only TIFF encode must not be described as GeoTIFF output unless grid
metadata is actually attached and reopened independently.

Backend diagnostics report the codec or backend path actually used.

## Qualification matrix

Expand only the lanes relevant to the claim, but name missing lanes:

- full image, ROI/window, native codec tile/strip, overview/resolution;
- tiled and striped TIFF; regular TIFF and BigTIFF;
- one/multiple bands, contiguous/separate planar configuration, native band
  meaning versus RGB conversion;
- UInt8, UInt16, Float32 and any explicitly supported sample format/endian;
- none, LZW, Deflate, ZSTD, JPEG, JPEG2000/HTJ2K as applicable;
- masks, alpha, nodata, scale/offset, GeoTIFF transform/CRS, and COG layout;
- corrupt/truncated input, unsupported compression, missing optional codec,
  out-of-bounds ROI, insufficient pitch/extent, and write/finalization failure;
- non-default stream, query/wait/release, concurrent decoder/workspace use,
  repeated decode, and context mismatch;
- exact decoded-pixel or reopened-output agreement with GDAL/libtiff or another
  independent reference.

Treat the vendored 1001-square UInt16 C3 fixture as one real lane, not the
whole format matrix.

## Performance evidence

Instrument the full path:

```text
open/read -> parse -> compressed staging/transfer -> decode -> conversion
-> caller device buffer -> optional sampling -> encode/write/finalize
```

Report cold and warm behavior, allocation and transfer counts/bytes, peak host
and device memory, and throughput based on both compressed input and decoded
output where useful. Compare direct nvTIFF, nvImageCodec, and GDAL only over
common semantics and identical cache state. Apply
`$cugeo-raster-performance-baselining` before making adoption decisions.

## Verification

```console
cargo check --locked --no-default-features --features nvtiff
cargo test --locked --all-features --lib --tests --examples --no-run
tools/test-gpu.sh --compile-only
tools/test-gpu.sh --skip-nvimagecodec
```

Do not use all-target runtime testing for an all-feature static matrix: this
repository has harness-free benchmark targets that execute when invoked that
way. Run every nvImageCodec scheduler configuration with an external timeout;
a passing one-worker run does not waive a multi-worker timeout. GPU runtime is
hidden in the normal sandbox; use approved host execution and record the actual
GPU/driver/toolkit/library matrix. Update `THIRD_PARTY_NOTICES.md` and packaging
extras for adopted libraries. Keep investigations and bring-up notes as notes on the
tracker issue, in the [terse style](../../../../docs/site/agent-workflow.md#terse-tracker-text).
