<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host layout-copy benchmark

`benchmarks/benchmark_layout_copy.py` produces reproducible, machine-readable
evidence for cugeo-raster's explicit host BIP-to-BSQ and BSQ-to-BIP operation. It
is a focused layout-conversion benchmark, not an end-to-end raster-I/O or GPU
benchmark.

## Contract measured

The default run uses packed UInt16 C3 NumPy arrays generated from a recorded
seed. Both physical layouts expose `(bands, height, width)` arrays. BIP
uses an interleaved backing and BSQ uses contiguous CHW storage. Each
direction preserves logical samples and native dtype bits. The default
caller-owned-output lane allocates `out` before timing and passes its strides
to `cugeo.raster.lowlevel.copy_layout`; the operation does not allocate, transfer, or fall
back to another backend.

Before any timing is accepted, the harness compares the result exactly with
an independently materialized NumPy transpose. It also validates the receipt:
the requested packed source/destination layouts, host residency and backend,
selected path, logical/output/conversion/copy bytes, allocation counters, zero
host/device transfer counters, and nonnegative native execution time. It
checks the output again after the timed repetitions and records physical and
logical SHA-256 fingerprints.

The receipt's `copy_bytes` counts logical payload bytes written, including a
layout conversion. `conversion_bytes` is the same logical byte count for BIP
to BSQ and BSQ to BIP; it is zero only for a layout-equivalent direct copy.
For caller-owned `out`, `allocation_count` and `allocated_bytes` are zero. In allocate mode, the harness creates the selected output packing inside
the timed call. Receipts count operation-owned temporaries and report zero
allocations in both modes.

Two timing boundaries are retained separately:

- caller-visible monotonic time includes the Python call, binding work, and
  synchronous native execution;
- `execution_time_ns` from each receipt covers the native payload copy loop
  after descriptor validation and excludes validation, Python allocation, and
  binding work.

The generated source, caller destination, and independent correctness oracle
are created outside the default timed boundary. Process `ru_maxrss` is
included only as a cumulative whole-process high-water corroboration; it is
not presented as an operation-local allocator measurement.
The JSON separately reports planned live Python payload bytes: three payloads
for the reuse lane, and four during a repeated allocate-mode call because the
prior result remains live until the new call returns.

The advanced `PreparedLayoutCopy` lane adds an immutable schema snapshot and a
persistent worker owner. `--prepared-workers 1` measures its explicit serial
route; `2`, `4`, or `8` requires that exact total participant count, including
the synchronous caller. Worker creation, retained owner/control allocation,
and teardown remain outside timing. Every prepared call still performs its
complete schema/extent preflight inside caller-visible timing. Its
receipt records the actual route, workers, exact requested retained high-water,
and zero execution allocations. The reported retained bytes include the opaque
owner, exact requested `Vec` capacities, and requested worker stacks. Portable
Rust cannot measure allocator size classes, allocator metadata, OS thread
control blocks/guard pages, or committed stack pages, and the receipt says so.

## Running

Build the exact native artifact to be measured, then run from the repository
root. Keep machine-local results under `/tmp`:

```console
cargo build --release
PYTHONPATH=. CUGEO_RASTER_LIBRARY=target/release/libcugeo_raster.so \
  python3 benchmarks/benchmark_layout_copy.py \
  --direction both --height 4096 --width 4096 --bands 3 \
  --dtype uint16 --warmup 2 --iterations 11 \
  --allocation-mode reuse --cargo-features none \
  > /tmp/cugeo-raster-layout-copy.json
```

Use `--direction bip-to-bsq` or `--direction bsq-to-bip` for one direction.
The supported benchmark dtypes are `uint8`, `uint16`, and `float32`.
Positive band counts are accepted. With `--bands 1`, both presentations
collapse to the same single-band packed layout, so the receipt must identify
the unchanged direct-copy path and zero conversion bytes.
`--allocation-mode allocate` allocates the requested output packing in the
harness and includes that allocation in caller-visible timing; do not compare that lane
with the default caller-owned-output lane as if their timing boundaries match.
All dimensions, dtype, seed, warmups, repetitions, allocation policy, raw
samples, medians, receipts, hashes, toolchains, native-library hash, Cargo lock
hash, revision, and dirty source-state hash are written to one JSON document.
Replace `none` with the exact comma-separated feature set used for the native
build; the library artifact does not embed enough information to infer it.

To compare prepared scaling, keep the same affinity and run the same workload
with `--prepared-workers 1`, `2`, `4`, and `8`. For example:

```console
taskset -c 0,2,4,6,8,10,12,14 env PYTHONPATH=. \
  CUGEO_RASTER_LIBRARY=target/release/libcugeo_raster.so \
  python3 benchmarks/benchmark_layout_copy.py \
  --direction both --height 2048 --width 2048 --bands 3 \
  --dtype uint16 --warmup 5 --iterations 31 \
  --allocation-mode reuse --prepared-workers 4 --cargo-features none \
  > /tmp/cugeo-raster-layout-copy-prepared-w4.json
```

`examples/prepared_layout_probe.rs` is the compact broad-matrix companion. It
checks all outputs before and after timing, then reports 1/2/4/8 participants,
both directions, UInt8/UInt16/Float32, C3/C4/C5/C8, and 2048/4096 square
workloads as CSV. Run its release binary under the same fixed affinity. Its
one-worker rows are the frozen serial implementation reached through an
explicit prepared-serial plan.

For host-to-host comparisons, pinning CPU affinity and controlling frequency,
power, and NUMA placement outside the harness is recommended. Record those
controls alongside the JSON artifact. Never combine results from different
hosts, native-library hashes, source-state hashes, shapes, dtypes, allocation
modes, or timing boundaries into a speedup claim.

## Qualification boundary

A successful run means only that the measured packed host BIP/BSQ workload
matched its independent oracle and produced internally consistent receipts.
The harness defines no release threshold and has no reusable historical
comparator. Its `measured-correct` status is therefore descriptive evidence,
not a performance pass.

It does not qualify pitched or general positive-stride views, BIL, identity
copy, arbitrary band counts, host-pinned allocations,
CUDA, transfer paths, file reads, codecs, planner routing, or complete
pipelines. Those require their own correctness matrix and matching timing and
memory boundaries. The operation's API and test suite may support a broader
host contract than this benchmark lane; benchmark evidence must not be
projected onto unmeasured cases.

Prepared conversion measurements are conversion-only. They do not measure
planar file I/O or an end-to-end workflow.
