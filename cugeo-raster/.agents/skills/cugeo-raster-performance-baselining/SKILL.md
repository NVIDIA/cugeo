---
name: cugeo-raster-performance-baselining
description: Create, validate, reuse, or compare cugeo-raster CPU/GPU performance baselines. Use for benchmarks, before/after optimization evidence, codec or kernel shootouts, throughput/regression claims, generated raster scales, and comparisons with GDAL, NPP, cuTile, cuda-oxide, nvTIFF, or nvImageCodec.
---

# cugeo-raster Performance Baselining

Treat a baseline as versioned evidence. Rerun the changed implementation; reuse
an unchanged comparator only after verifying its identity and correctness.

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

## Identity packet

Record every applicable field:

- cugeo-raster revision/worktree state and Cargo lock hash;
- operation, parameters, feature set, and compiled CUDA SMs;
- fixture path, provenance, byte hash, dimensions, dtype, bands, interleave,
  block/strip geometry, compression, overviews, masks, nodata, and CRS;
- generated-fixture recipe and seed when applicable;
- host/CPU, GPU model and UUID, driver, advertised CUDA compatibility, toolkit,
  Rust, Python, GDAL, cugeo-proj, NPP, cuTile, cuda-oxide, nvTIFF, nvImageCodec,
  and codec-extension versions used by the measured path;
- warmup, repetitions, statistic, timeout, power/clock state if controlled,
  cache policy, stream count, tile size, and memory budget;
- exact timing boundary and whether synchronization, allocation, transfer,
  parse, decode, conversion, metadata, and file finalization are included.

Do not compare wall times from different hosts or GPU configurations as a
speedup unless that difference is itself the subject of the comparison.

## Correctness before timing

For every workload, store or report independent reference hashes for pixels,
validity, and status, or a named numerical tolerance where exact equality is
not contractual. Reject timing from a run that falls back, uses a different
ROI/overview/layout, changes the output, or fails capacity.

The vendored Sentinel-derived TIFF is useful for real-format correctness. The
ignored `benchmarks/data/generated/` corpus covers repeatable 2048, 4096, 8192,
and 10980-square UInt16 C3 tiled/uncompressed scale tests. Do not project those
results onto compressed, masked, overview, remote COG, or write workloads.

## Boundaries to report separately

- external-oracle GDAL native read or write (never a cugeo-raster runtime path);
- storage-to-host compressed bytes;
- parser and decoder initialization;
- decode to caller device memory;
- layout conversion;
- affine or reprojected sampling;
- device-to-host export;
- encode plus sink finalization;
- complete user-visible pipeline.

Use host monotonic time for end-to-end/file work and CUDA events on the same
caller stream for device-only stages. Exclude a documented warmup from steady-
state statistics, but report cold/JIT initialization separately for cuTile or
other compiled-on-first-use paths. Prefer median plus spread and sample count;
do not report the best run alone as representative.

## Comparator reuse

Reuse an old comparator only when its fixture hash, output fingerprint,
environment/toolchain, feature/backend, timing boundary, and run protocol
match. Refresh it once when identity is absent or changed. Never describe a
cached comparator as newly measured.

Compare only common supported contract subsets. For example, an NPP packed C3
identity result does not represent masked/strided cugeo-raster performance, and a
direct nvTIFF decode result does not include GeoTIFF metadata handling unless
that work is explicitly inside the boundary.

## Memory and transfer evidence

Report planned live bytes and measured peak host/device memory separately.
Include allocation count/type, H2D/D2H bytes, codec staging, scratch reuse, and
capacity failures. Device residency alone is not proof of zero-copy, GPUDirect
Storage, or a GPU-only file path.

## Existing commands

```console
python3 benchmarks/benchmark_native.py PATH
tools/test-gpu.sh --skip-nvimagecodec
experiments/cutile/run_runtime.sh
experiments/rust-simt/run.sh --run
```

The GPU scripts above are correctness/bring-up rails, not complete performance
benchmarks. Add explicit timing instrumentation or a focused benchmark rather
than interpreting their wall time. Run GPU work through approved host
execution when the sandbox hides the device.

Keep temporary results under `/tmp`; record planning and bring-up evidence as
notes on the tracker issue, in the [terse style](../../../../docs/site/agent-workflow.md#terse-tracker-text). Create a tracked benchmark artifact only when the user
explicitly wants a stable public baseline.

## Reporting

State whether each baseline was measured or reused, list identity and
correctness status, give per-stage and end-to-end measurements, and call out
fallbacks, synchronization, conversion, transfer, allocation, and unsupported
lanes. Aggregate results only after every included workload passes.
