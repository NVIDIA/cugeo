<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Measure prepared Sen2Cor tables

Use these on-demand commands to measure one explicit table with retained reuse
and bounded nonretained execution. Supply an external Sen2Cor resource and its
manifest SHA-256, a CUDA raster library, CuPy, and Nsight Systems. Select the
raster Python environment as described in the [library README](../../README.md).
Run from the repository root and set `CUGEO_RASTER_LIBRARY` to the selected DSO.

```sh
export PYTHONPATH="$PWD/cugeo-raster"
experiment=cugeo-raster/experiments/surface_reflectance_pipeline
mkdir -p scratch/prepared-table-measurement
cugeo-geometry/tools/gpu_run --exclusive --timeout 120 -- \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-memory-usage=true \
  --output=scratch/prepared-table-measurement/upload \
  uv run --project cugeo-raster python "$experiment/profile_prepared_tables.py" \
  --lut "$LUT" --sha256 "$LUT_SHA256" --band B04 --resolution 10 \
  --spacecraft S2B --output scratch/prepared-table-measurement/profile.json
nsys export --type=sqlite --output=scratch/prepared-table-measurement/upload.sqlite \
  scratch/prepared-table-measurement/upload.nsys-rep
uv run --project cugeo-raster python "$experiment/summarize_prepared_trace.py" \
  --trace scratch/prepared-table-measurement/upload.sqlite \
  --profile scratch/prepared-table-measurement/profile.json \
  --output scratch/prepared-table-measurement/transfers.json
```

The profile validates all six fields against direct interpolation of the original
XDR rows, including endpoints, height extension/clamping and invalid coordinates.
It records CUDA import/context initialization, library loading and one bootstrap
preparation/sample separately. Each mode then records its first table use, three
warmups and thirty steady uses. File caches and GPU clocks are uncontrolled.
Table-cold means the owner's first preparation after bootstrap.

Source read/hash timers cover registration. Lookup and sampling host intervals
include validation and blocking completion. Sampling CUDA-event intervals also
include host submission gaps. Native preparation includes parsing, byte staging,
upload and completion. The trace reports actual H2D bytes, GPU copy intervals
and memcpy API intervals independently. Run without `nsys` for host timing;
profiling adds overhead. Pass `--allocation pool` to observe a caller-owned
pool's live and reserved bytes; the default uses raw CUDA table allocations.
The profile reports payload high water and close state separately from allocator
reservations. These measurements cover one table and its sample coordinates.

Measure the production CPU decoder separately with an exact-source release
`cugeo_raster` rlib and its matching dependency directory. Record their hashes,
source identity, toolchain and release flags before interpreting the result.

```sh
rustc +1.85.1 --edition=2021 -C opt-level=3 -C codegen-units=16 \
  -C debuginfo=0 -C overflow-checks=off \
  --extern cugeo_raster="$RASTER_RLIB" -L dependency="$RASTER_DEPS" \
  "$experiment/benchmark_sen2cor_decode.rs" -o "$DECODER_BENCH"
"$DECODER_BENCH" "$LUT" 3 10 30 100 20
```

The arguments select spectral index B04, 10 m layout, thirty batches of one
hundred decodes and twenty warmups. Input capture and full-output fingerprints
are outside timing. Decode, allocation, destruction and a two-value output
check are inside it. No decoder time is inferred by subtracting other timers.

For cleanup and fatal-error qualification, run `check_prepared_table_failures.py
--output DIRECTORY` through the same exclusive admission. It checks omitted
normal close, capture-induced drain/preparation failures, and real sticky CUDA
quarantine in bounded child processes. Fatal children must abort; core dumps
are disabled. The test deliberately invalidates capture and triggers an illegal
access, so run it separately from ordinary clean sanitizer profiles.
Capture and sticky-sample cases establish Python retention and finalization
behavior. They do not establish the native decoder's temporary host-buffer
lifetime during uncertain DMA completion.
