<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Buffer fresh-process performance protocol

This protocol measures two-argument `ST_Buffer` through `cugeo-geometry-query` on complete
SpatialBench v0.1.0 building polygons and trip pickup points. The parent cases
are `nv-fn-buffer-building-parent` and `nv-fn-buffer-trip-parent`; each returns
one GPU-reduced row after reading every row in its input table. Each `-rows`
companion selects keys 1–3 and repeats key 1, then compares the complete
output geometry, payload and NULL behavior for those four rows with an
independent engine. This bounds row-level materialization; it does not check
every parent geometry individually. Use SF1 and SF10 for correctness and
SF10/SF100 for timing when the complete input tables exist. Record each case
and scale that cannot run.

`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1` emits `stage=end_to_end` with raw `elapsed_ms`.
The sample tool reports it as `e2e_ms`. This interval starts in
`execute_query_configured` and ends after query execution and host result/schema
handling; it excludes process startup/exit and final CLI TSV writing. Other
profile stages stay in each sample record. Record external product-default wall
time with `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE` unset as a separate series. Record measurements
of one in-process Python SQL call from registered Parquet sources to a
materialized host result as a third series.

## Prepare and check

Build the matching isolated native image and Rust binary before any timing.
The [native build recipe](../../backends/cudf/README.md) owns the native
prefix. Check `flock -n -s "${CUGEO_GPU_LOCK_DIR:-/var/tmp/cugeo-gpu-locks}/window.0" true`
before a heavy build. The reference run requires a pinned
`SEDONA_SPATIALBENCH` uv project with a working DuckDB spatial extension;
a missing reference does not establish correctness. Then run in `cugeo-geometry/`:

```bash
cargo build --release --locked -p cugeo-geometry-execution --features cudf-request --bin cugeo-geometry-query
export SX="$PWD/target/release/cugeo-geometry-query"
export NATIVE="$PWD/build/native/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so"
export SF1_DATA=/absolute/path/to/complete/spatialbench-data/v0.1.0
export SF10_DATA=/absolute/path/to/complete/spatialbench-data/v0.1.0
export SF100_DATA=/absolute/path/to/complete/spatialbench-data/v0.1.0
export SEDONA_SPATIALBENCH=/absolute/path/to/pinned/sedona-spatialbench
export DATA="$SF10_DATA"
export CUGEO_GEOMETRY_CUDF_LIBRARY="$NATIVE"
export CUGEO_GEOMETRY_QUERY="$SX"
export CHECK=/absolute/attempt/correctness
CASES=(nv-fn-buffer-building-parent nv-fn-buffer-building-rows
       nv-fn-buffer-trip-parent nv-fn-buffer-trip-rows)
SPATIALBENCH_DATA="$SF1_DATA" uv run --group test --python 3.12 python tools/spatialbench_generalization/run.py run --scale sf1 --out "$CHECK" --cases "${CASES[@]}"
SPATIALBENCH_DATA="$SF10_DATA" uv run --group test --python 3.12 python tools/spatialbench_generalization/run.py run --scale sf10 --out "$CHECK" --cases "${CASES[@]}"
uv run --group test --python 3.12 python tools/spatialbench_generalization/run.py report --out "$CHECK" --scale sf1 sf10 --cases "${CASES[@]}"
awk -F '\t' 'NR>1 && $1 ~ /^nv-fn-buffer-(building|trip)-(parent|rows)$/ {n++; if ($6 !~ /^ok-(fast|slow)$/) bad=1} END {exit !(n==8 && !bad)}' "$CHECK/results.tsv"
```

Each GPU query above runs through `tools/gpu_run` inside the case runner.
The case runner uses DuckDB spatial first for the independent answer; check
an engine disagreement against the stored PostgreSQL/PostGIS answers.
Retain the complete case run and failure records. A refused or failed parent,
missing input, wrong row, absent reference or incomplete scale blocks timing.

## Capture

Set `ATTEMPT` to a fresh absolute directory. Make an identity file per case,
scale and build with `buffer_performance.py identity` before the window. The
file hashes the executable, native library and build identity, SQL, tool
sources and every Parquet input. Record the source commit/tree, GPU, driver,
RAPIDS versions, CUDA toolchain, host and exact commands in the attempt receipt.

```bash
uv run --group benchmark --python 3.12 python tools/buffer_performance.py identity --case nv-fn-buffer-building-parent --scale sf10 --data "$DATA" --sx "$SX" --native "$NATIVE" --out "$ATTEMPT/building-identity.json"
tools/gpu_run --exclusive -- "$ATTEMPT/scripts/capture.sh"
```

Inside that script, check the quiet-before machine state and sample host load
and build processes as in the [benchmarking skill](../../.agents/skills/cugeo-geometry-benchmarking/SKILL.md#window).
For each parent, run two baseline rounds; a later comparison interleaves
anchor and candidate rounds ABAB. Each round uses one warmup and five fresh
process samples. Supply each build's own `SX`, `NATIVE` and identity file:

```bash
tools/gpu_run --exclusive --quiet -- uv run --no-sync --frozen --group benchmark --python 3.12 python tools/buffer_performance.py sample --case nv-fn-buffer-building-parent --scale sf10 --data "$DATA" --sx "$SX" --native "$NATIVE" --identity "$ATTEMPT/building-identity.json" --out "$ATTEMPT/building-round-1"
tools/gpu_run --exclusive --quiet -- uv run --no-sync --frozen --group benchmark --python 3.12 python tools/buffer_performance.py sample --case nv-fn-buffer-building-parent --scale sf10 --data "$DATA" --sx "$SX" --native "$NATIVE" --identity "$ATTEMPT/building-identity.json" --out "$ATTEMPT/building-round-2"
uv run --group benchmark --python 3.12 python tools/buffer_performance.py summarize --case nv-fn-buffer-building-parent --scale sf10 --data "$DATA" --sx "$SX" --native "$NATIVE" --identity "$ATTEMPT/building-identity.json" --rounds "$ATTEMPT/building-round-1/round.json" "$ATTEMPT/building-round-2/round.json" --out "$ATTEMPT/building-summary.json"
```

Repeat for the trip parent, and with `DATA="$SF100_DATA" --scale sf100` when
the complete SF100 parent input is qualified. Keep invalid attempts and their
raw stderr/TSV; they are never timing samples. A successful process needs
exactly one finite, nonnegative `end_to_end` interval. The summary requires
two distinct round files and distinct raw stderr/TSV files for all timed
samples. A standard round has one warmup and five samples; `--repeat 20`
selects one warmup and twenty samples for a prescribed rerun. Failed queries,
changed identities and incomplete rounds fail the summary.

For a real candidate, use the benchmarking skill's [Protocol](../../.agents/skills/cugeo-geometry-benchmarking/SKILL.md#protocol),
[Thresholds](../../.agents/skills/cugeo-geometry-benchmarking/SKILL.md#thresholds)
and [Regressions](../../.agents/skills/cugeo-geometry-benchmarking/SKILL.md#regressions).
Where no moving baseline exists, apply its no-baseline rule and record that
absence. A baseline-only series has no candidate delta or regression verdict.

When that protocol calls for a rerun, set `CASE` and `SCALE`, and set `DATA`,
`ATTEMPT`, `ANCHOR_REPO`, `CANDIDATE_REPO`, each build's `SX` and `NATIVE` to
absolute paths. The repository paths name distinct source checkouts; each
build needs its own prepared `cugeo-geometry` uv environment. Before the quiet
window, create each identity with the matching checkout's sampler:

```bash
ANCHOR_IDENTITY="$ATTEMPT/anchor-identity.json"
CANDIDATE_IDENTITY="$ATTEMPT/candidate-identity.json"
(cd "$ANCHOR_REPO/cugeo-geometry" &&
  uv run --no-sync --frozen --group benchmark --python 3.12 python tools/buffer_performance.py identity \
    --case "$CASE" --scale "$SCALE" --data "$DATA" --sx "$ANCHOR_SX" --native "$ANCHOR_NATIVE" --out "$ANCHOR_IDENTITY")
(cd "$CANDIDATE_REPO/cugeo-geometry" &&
  uv run --no-sync --frozen --group benchmark --python 3.12 python tools/buffer_performance.py identity \
    --case "$CASE" --scale "$SCALE" --data "$DATA" --sx "$CANDIDATE_SX" --native "$CANDIDATE_NATIVE" --out "$CANDIDATE_IDENTITY")
```

Inside the new exclusive attempt's quiet-window script, run the same case in
ABAB order. Each subshell selects that build's library working directory and
tool source while keeping input, binary, native and output paths absolute:

```bash
rerun_round() {
  local build=$1 round=$2 repo=$3 sx=$4 native=$5 identity=$6
  (cd "$repo/cugeo-geometry" &&
    tools/gpu_run --exclusive --quiet -- uv run --no-sync --frozen --group benchmark --python 3.12 python tools/buffer_performance.py sample \
      --repeat 20 --case "$CASE" --scale "$SCALE" --data "$DATA" --sx "$sx" --native "$native" \
      --identity "$identity" --out "$ATTEMPT/$build-round-$round")
}
rerun_round anchor 1 "$ANCHOR_REPO" "$ANCHOR_SX" "$ANCHOR_NATIVE" "$ANCHOR_IDENTITY"
rerun_round candidate 1 "$CANDIDATE_REPO" "$CANDIDATE_SX" "$CANDIDATE_NATIVE" "$CANDIDATE_IDENTITY"
rerun_round anchor 2 "$ANCHOR_REPO" "$ANCHOR_SX" "$ANCHOR_NATIVE" "$ANCHOR_IDENTITY"
rerun_round candidate 2 "$CANDIDATE_REPO" "$CANDIDATE_SX" "$CANDIDATE_NATIVE" "$CANDIDATE_IDENTITY"
```

Summarize each build from its matching checkout with `--repeat 20` and its own
two round files:

```bash
summarize_build() {
  local build=$1 repo=$2 sx=$3 native=$4 identity=$5
  (cd "$repo/cugeo-geometry" &&
    uv run --no-sync --frozen --group benchmark --python 3.12 python tools/buffer_performance.py summarize \
      --repeat 20 --case "$CASE" --scale "$SCALE" --data "$DATA" --sx "$sx" --native "$native" \
      --identity "$identity" --rounds "$ATTEMPT/$build-round-1/round.json" "$ATTEMPT/$build-round-2/round.json" \
      --out "$ATTEMPT/$build-summary.json")
}
summarize_build anchor "$ANCHOR_REPO" "$ANCHOR_SX" "$ANCHOR_NATIVE" "$ANCHOR_IDENTITY"
summarize_build candidate "$CANDIDATE_REPO" "$CANDIDATE_SX" "$CANDIDATE_NATIVE" "$CANDIDATE_IDENTITY"
```

Apply the skill's verdict rule to both summaries; an unresolved rerun remains
a rerun for maintainer disposition. Record skips by scale and configuration,
including RTX4000 versus GB300 and x86 versus aarch64.
