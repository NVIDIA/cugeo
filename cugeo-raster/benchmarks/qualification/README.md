<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Orthorectification and compositing qualification

This harness exercises cugeo-raster as a library. Its generated workflows are
acceptance drivers for reusable orthorectification and temporal-reducer APIs;
they are not application APIs or recommended end-user pipelines.

Run all host workloads from the repository root:

```console
CARGO_TARGET_DIR=/tmp/cugeo-raster-qualification-target \
  cargo run --release \
  --locked --manifest-path benchmarks/qualification/Cargo.toml \
  --bin cugeo-raster-qualification -- \
  --backend host --workload all --width 256 --height 256 \
  --bands 3 --scenes 8 --warmup 1 --iterations 5
```

The command prints one JSON document. It records revision and dirty-worktree
identity, toolchain and GPU probes, exact reducer semantics, generated-fixture
identity, separate cold and warmed timings, stage boundaries, independent
reference validation, output/validity/status/provenance hashes, receipts, and
caller-visible live-byte accounting. Orthorectification measures geometry and
sampling separately. Compositing reports each reducer separately and never
aggregates unlike reducer contracts.

The compositing input is regenerated into one reusable candidate-tile buffer.
No scene cube is allocated. `library_compute_total` excludes deterministic
fixture regeneration; `driver_total` includes it. Orthorectification fixture
generation and immutable plan creation are reported outside its execution
boundary. Host times use `std::time::Instant`. Process peak RSS is a
whole-process Linux high-water mark, not a workload-local allocation counter.

Individual workload names are:

- `orthorectify`
- `composite-first-valid`
- `composite-mean`
- `composite-exact-quantile`

The GPU lane is intentionally capability-only until the public CUDA APIs for
both operations are qualified. Running with `--backend gpu` emits an
`unsupported` JSON receipt, includes `nvidia-smi` and toolkit probes when
available, exits with status 3, and does not execute the host path as a silent
fallback. It must not be used as GPU performance evidence.

Results are ephemeral by default. Redirect them to `/tmp`; do not commit
machine-local results.

This first harness revision uses generated caller-resident tiles only. It does
not exercise file I/O in those four workloads, so their compute measurements
remain directly comparable to earlier runs.

The real Landsat last-valid workload is a separate binary with its own timing
and semantic identity:

```console
CARGO_TARGET_DIR=/tmp/cugeo-raster-qualification-real-target \
  cargo run --release --locked --no-default-features \
  --manifest-path benchmarks/qualification/Cargo.toml \
  --bin real_temporal -- --warmup 1 --iterations 5
```

It verifies every retained source and oracle against `SHA256SUMS`, maps the
three ordered red/NIR/explicit-QA scenes through the sealed native TIFF file
pipeline, and rejects any output that differs from the committed last-valid
imagery, validity, status, count, or ordinal oracle. Scene ID and timestamp are
checked against the selected ordinal's immutable fixture identity. Cold
and warmed complete wall time includes ROI planning/read, affine mapping, QA
evaluation, accumulation, finalization, and tile stitching. Receipts provide
the internal stage durations and selected/decoded byte totals. The reported
active-payload peak is the pipeline's admitted payload boundary; full stitched
caller outputs and the separately reported whole-process RSS high-water mark
are outside it. This binary neither links nor invokes GDAL and has no runtime
fallback or scene cube.
