---
name: cugeo-geometry-benchmarking
description: How to benchmark cuGeo end to end on SpatialBench SF1, SF10 and SF100, for correctness and performance - tools, inputs, quiet-window protocol, thresholds, regression rules, retained attempts and reports. Load before any SpatialBench timing claim, regression check or re-baseline.
---

# cuGeo geometry benchmarking

A benchmark run answers two questions about one build: does every SpatialBench
query return the reference answer, and is any query slower than the baselines
allow. The baselines are in
[cugeo-geometry/docs/implementation/benchmark-baselines.md](../../../docs/implementation/benchmark-baselines.md);
the thresholds are in [Thresholds](#thresholds) below.
Retained attempts follow
[retained-evidence rules](../../../tools/AGENTS.md#retained-evidence).
Measurement claims follow "Measuring" in
[cugeo-geometry-gpu-engineering](../cugeo-geometry-gpu-engineering/SKILL.md#measuring), and a
regression becomes an issue through
[cugeo-issue-writing](../../../../.agents/skills/cugeo-issue-writing/SKILL.md).

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

## Tools

| Tool | Use it for | Scope it times |
| --- | --- | --- |
| `cugeo-geometry/tools/spatialbench_generalization/run.py bench` ([Cold benchmark](../../../tools/AGENTS.md#cold-benchmark)) | Timing claims and regression checks on SpatialBench Q1-Q12 | One fresh `sx-query` process per query and run, caches dropped, `wall_ms` |
| `run.py run`, `ref` and `compare` ([cugeo-geometry/tools/AGENTS.md](../../../tools/AGENTS.md#merge-gate)) | The generalization case corpus: correctness and admission per case. The merge gate runs it at SF1; run it by hand to diagnose one case, or at SF10 and SF100 | Correctness only; its timings are diagnostic |
| `sx-query` fresh process ([cugeo-geometry/crates/execution/README.md](../../../crates/execution/README.md#run-sql-from-local-files)) | Only where a protocol names it, such as the [Buffer protocol](../../../docs/implementation/buffer-performance-protocol.md) | One process per run, `e2e_ms` from `SCUDF_QUERY_PROFILE=1` |

Numbers from different tools are different scopes and never compare with each
other.

## Inputs

The external inputs live outside the repository. Name them by these variables.

| Variable | Holds | Default |
| --- | --- | --- |
| `SEDONA_SPATIALBENCH` | A [sedona-spatialbench](https://github.com/apache/sedona-spatialbench) checkout | None; `run.py` exits naming the variable when a command needs the checkout and it is unset |
| `SPATIALBENCH_DATA` | SpatialBench v0.1.0 Parquet, laid out `sf{scale}/{table}/*.parquet` (tables `trip`, `zone`, `customer`, `building`) | `$SEDONA_SPATIALBENCH/spatialbench-data/v0.1.0`; `run.py` exits naming `SPATIALBENCH_DATA` when neither variable is set |
| `CUGEO_GPU_LOCK_DIR` | The `cugeo-geometry/tools/gpu_run` lock directory that holds the window ([Window](#window)); it must exist | `/var/tmp/cugeo-gpu-locks`, shared by every user of the machine |

Record the content digest of the Parquet inputs with every attempt, and
compare only runs with the same digest.

The reference answers come from the upstream SpatialBench answer sets:
`$SEDONA_SPATIALBENCH/benchmark/answers/sf1` (SedonaDB 0.4.0) and
`.../sf10` (SedonaDB 0.3.0). SedonaDB 0.4.0 cannot compute Q5 above SF1
([apache/sedona-db#1077](https://github.com/apache/sedona-db/issues/1077)).
Before calling an SF10 mismatch a cuGeo defect, cross-check it with DuckDB
through the upstream runner, `benchmark/run_benchmark.py --engines duckdb
--queries q<n> --scale-factor 10 --data-dir <sf10 dir> --result-dir <dir>`;
DuckDB cannot compute Q12 at scale. A mismatch the cross-check reproduces is a
cuGeo defect. One that only the SedonaDB 0.3.0 answer shows is an answer-set
defect; report it upstream, not against cuGeo.

## The build under test

- **Source.** A clean commit: the main tip for a sweep, the commit under test
  for a bisect step. `run.py bench --commit` refuses a checkout that is not
  that commit or is dirty.
- **Native library.** Build with `cugeo-geometry/tools/build_native.sh`, and
  pass its binaries with `--bin-dir`. Use the prefix's `env/lib` and installed
  spatial-cuda libraries together with its `libspatial_cudf.so`, so the
  dynamic loader selects the matching libcudf, RMM, CUDA and OpenSSL closure.
  Keep ambient library paths out of the run.
- **RAPIDS stack.** Record libcudf, RMM and CCCL versions, nvcc, the
  architecture and `strict_temporary_routing` from
  `spatial-cudf-build-identity.json` in the spatial-cudf build tree.
  `build_native.sh` builds against stock libcudf 26.10
  ([cugeo-geometry/backends/cudf/README.md](../../../backends/cudf/README.md#build-from-a-fresh-clone)).
  Builds on different stacks are not like with like.
- **Host.** Pass `--host`, `--build-type`, `--cuda-architectures` and `--cxx`
  as the build used them, and `--power` and `--cache-drop` as
  [Cold benchmark](../../../tools/AGENTS.md#cold-benchmark) describes.

## Window

CPU and IO contention moves host-heavy queries (Q1, Q6 and Q7 at SF100) as
much as GPU contention moves the rest, so time only on a quiet machine.

- **Take the window.** `run.py bench` runs each query under
  `cugeo-geometry/tools/gpu_run --exclusive --quiet`. The window starts once
  the GPU is idle and holds `window.0` in the lock directory until the run
  ends, so no other `gpu_run` job starts meanwhile. When another process takes
  the GPU, the guard ends the run with exit 86, and the run is kept as
  `invalid` and left out of the summary. Before heavy builds (CMake, Ninja,
  cargo, nvcc) on a shared machine, run
  `flock -n -s <lock directory>/window.0 true`, which fails while a window is
  held; wait and retry.
- **Wait for quiet**, then record the machine state in the attempt:
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`,
  `nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm --format=csv,noheader`,
  `cat /proc/loadavg`, `nproc` and
  `pgrep -af 'nvcc|cicc|ptxas|cc1plus|rustc|cargo|ninja|maturin|cmake --build'`.
  Every value must meet the quiet-before row of [Thresholds](#thresholds).

A run is invalid, and is discarded and rerun, when the guard ends it, a build
or foreign GPU process appears, the quiet-before check failed, or the input
digest, reference answers, build or flags differ from the plan. An invalid
run's output stays in the attempt, marked invalid.

## Protocol

1. **Correctness.** Fill the reference cache with `run.py ref` at the scale,
   then run the corpus with `run.py run` and `compare`. Every case must pass
   before timing; a mismatch stops the scale (cross-check it, then file it).
2. **Timing, interleaved.** Time the anchor build and the candidate ABAB with
   `run.py bench --rounds 3 --refs <cache> --scale sf<n>`, each into its own
   `--out` directory of the attempt, `timing-1-anchor`, `timing-1-candidate`,
   `timing-2-anchor`, `timing-2-candidate`. The anchor build is the anchor
   commit of the baseline record, rebuilt on the candidate's RAPIDS stack.
   Without an anchor build, time the candidate alone and say that anchor
   deltas use recorded numbers.
3. **Medians.** Per query and build, the median of both rounds' samples, from
   `run.py bench-report`. Check the spread and round-agreement rows of
   [Thresholds](#thresholds); rerun a failing query as its own ABAB with
   `--cases`.
4. **Deltas.**
   - Δanchor = candidate median / in-window anchor median - 1. It is always
     taken against the anchor, never through the moving baseline. Without an
     in-window anchor it uses the recorded anchor number and is marked "raw".
   - Δmoving = (candidate / in-window anchor) / (moving baseline's recorded
     ratio to its in-window anchor) - 1. When either side has no in-window
     anchor, compare raw medians and mark the delta "raw".
   - Compare the in-window anchor median with the recorded anchor number as
     a sanity check only.
5. **Verdict** per query, from [Thresholds](#thresholds). A `rerun` verdict
   repeats the query's ABAB with more rounds; when the delta is still within
   noise, the verdict stays `rerun` and goes to the user. It never becomes
   `pass`.

## Thresholds

| Row | Rule | Outcome |
| --- | --- | --- |
| Bar | Δanchor ≤ +10% and Δmoving ≤ +10%, per query, scale and scope | Over either, beyond noise: `regression` |
| Drift | +5% < Δanchor ≤ +10%, beyond noise | `drift`: a warning; the run passes but cannot update the moving baseline |
| Noise | \|Δ\| ≤ the larger spread of the two series compared | A Δ over the bar or in the drift band within noise: `rerun`, never `pass`. A Δanchor ≤ +5% within noise: `pass` |
| Sample spread | (max - min) / median ≤ 3%, or max - min ≤ 2 ms | Over: `rerun`; do not judge the query |
| Round agreement | The two rounds' medians of one build differ by ≤ 3%, or ≤ 2 ms | Over: the window drifted; `rerun` |
| Recorded anchor | In-window anchor median within ±10% of its recorded number | Outside: the machine or stack differs; report it and judge on in-window numbers |
| Quiet before | No foreign GPU compute process; GPU utilization ≤ 5%; 1-minute load ≤ 0.1 × `nproc`; no build process | Not met: wait |
| Quiet during | No foreign GPU compute process (1 s samples); no build process (5 s samples) | Seen: the run is invalid |

## Regressions

- **Like with like.** Compare only the same GPU model, driver, RAPIDS stack,
  input digest, reference answers, scope and protocol. A delta across any of
  these is reported as a different configuration, not as a regression.
- **No baseline.** Where the record has no moving baseline for a scale or
  scope, say so; the run is judged on correctness and Δanchor alone, and
  becomes the first moving baseline under the rules in
  [Re-baselining](#re-baselining).
- **Bisect.** List the first-parent commits on main between the moving
  baseline's commit and the candidate. For each, build it and its first
  parent, and time only the regressed query (`--cases`) ABAB against the
  anchor in one window. The commit is a culprit when its verdict is
  `regression` and its parent's, timed in the same window, is `pass`; a
  `rerun` verdict on the parent clears nothing. When the range may hold
  several regressions, time the commits before a culprit the same way, and
  each culprit found gets its own issue.
- **File it.** One issue per regressed query and culprit, through
  [cugeo-issue-writing](../../../../.agents/skills/cugeo-issue-writing/SKILL.md):
  `type::perf`, the Evidence naming the culprit and parent commits, GPU,
  driver, stack, scale, scope, protocol, both medians and spreads, and the
  attempt.

## Attempts

Each sweep, bisect or re-baseline is one immutable attempt
([retained-evidence rules](../../../tools/AGENTS.md#retained-evidence)),
created under `build/` of the main checkout so it survives worktree removal:

```
build/spatialbench-<purpose>/attempt-<N>/        purpose: sweep-<YYYY-MM-DD>, bisect-q<n>-<YYYY-MM-DD>, ...
  receipt.md  receipt.json  SHA256SUMS
  identity/     commits and trees, build identities, artifact hashes, machine.txt
  machine/      quiet-before checks, during-run samples, the text of `window.0`
  scripts/      the exact scripts and environment the runs used
  sf<scale>/correctness/
  sf<scale>/timing-<round>-<anchor|candidate>/
```

The receipt holds: purpose and checkpoint reason (a nonrepeatable
measurement); each build's commit, tree, native library SHA-256 and stack;
GPU, driver, host CPU and memory; input digest and reference answers; every
command with its window and exit status; invalid runs and why; the result
tables; and nonclaims. An attempt is never edited after its first run starts;
a correction is a new attempt or an appended supplement.

## Re-baselining

- **Moving baseline.** A scale updates its moving-baseline rows only when
  every query matches its answer and has verdict `pass`. A `regression` is
  fixed first. A `rerun` is resolved by a measurement that gives a verdict.
  A `drift` is resolved by a fix that brings Δanchor to +5% or less, or by
  the user's explicit acceptance, noted in the row. The update is a change
  that cites the attempt and its summary's SHA-256.
- **Anchor.** Changes only by the user's explicit decision. The change adds a
  row to the anchor history with the reason, and keeps the old anchor's
  numbers there.

## Report

Per scale and scope, one table, then what was not run:

| Query | Answer | Median ms | Spread | Δmoving | Δanchor | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | pass | 2562.0 | 0.9% | +1.2% | +6.0% | drift |

Verdict is one of `pass`, `drift`, `regression`, `rerun`, `not run`, `not
measured` or `unchecked`, with the reason for every verdict but `pass`. Then:
the window and its machine state, the builds and stack, invalid runs, every
query, scale or scope not run, and what the run does not establish (other
GPUs, warm cache, SF1000).
