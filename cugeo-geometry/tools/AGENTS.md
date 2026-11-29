# tools

`tools/` owns geometry's checks, test runners, reference helpers, fixture and
oracle generators, evidence writers and SpatialBench case table. These tools
check, generate or record component behavior; they do not own product behavior.
Tests of the tools live in `tests/qualification/`, and those that
read the documentation as input in `tests/documentation/`; shared corpora
and the reference pin live in `tests/fixtures/`.

[Where things go](../docs/implementation/where-things-go.md#tools) maps tools
to their owners and [tests](../docs/implementation/where-things-go.md#tests)
to their locations. Shared cuGeo tools live in
[the repository's tools directory](../../tools/AGENTS.md). Run checks using
[Run development checks](../docs/implementation/development-checks.md).
Paths and commands below are relative to `cugeo-geometry/` unless stated otherwise.

## Kinds of tool

A tool's module docstring states whether it is a check, runner, generator,
evidence writer or hardware probe, what it owns, and its inputs, outputs and
failure behavior. Read it before running or changing the tool. Extend an
existing shared helper or generator rather than copying its logic.

A hardware probe prints a measurement of the machine to stdout and records
nothing. Run one alone, under `tools/gpu_run --exclusive`, as its docstring
says.

On a shared GPU, run GPU commands through `tools/gpu_run`; the test runners
call it themselves. Its docstring describes slot admission, train priority,
exclusive runs and refusals. The lock directory coordinates users, clones and
worktrees; do not delete or recreate it while jobs run.

### Shared infrastructure

The [stored-oracle rule](../../AGENTS.md#correctness) holds: the reference PostgreSQL and PostGIS
answers are stored files that `tools/oracle_manifest.py` checks
([Stored oracle values](#stored-oracle-values)); the pin
`tests/fixtures/reference-environment.json` names the environment that produced them. Do not add Docker,
PostgreSQL-client, driver or socket access to a tool or test.
`tests/qualification/test_no_reference_access.py` fails a Python file under `tools`, `tests`,
`backends` or `crates` that runs Docker or a PostgreSQL executable, imports a PostgreSQL driver or names
port 5432 beside `socket`, and a shell script of the library that names Docker or a PostgreSQL client, runs
the `postgres` server as a command or names a path that ends in `/postgres`; review covers the forms its
docstring says it cannot see.

For parameterized spatial-sql normalization, the stored answers come from pinned PostgreSQL prepared
with declared parameter types under `plan_cache_mode=force_generic_plan`. Parameters are not planning
constants; parameter-free immutable expressions fold even in arms a parameter condition may leave
unselected. Compilation reads declarations and types; values arrive at execution.

## Generators and fixtures

A generator is the sole writer of its outputs and names them in its docstring.
Change generated files by changing the generator and rerunning it. A generated
fixture manifest lists the whole corpus: define `manifest_sets()` from the
corpus alone and use `tools/manifest_cases.py` in its check. Live tests run
every listed case without a pinned count.

### Stored oracle values

A reference fixture's stored output is its authority. The reference ran outside the repository
and stored its answers beside the SQL and inputs that produced them. A generator's `check` reads
files only and needs no reference. `tools/oracle_manifest.py` owns the manifest model and its
check. The manifest records:

- the identity of the reference that ran. An image capture's build is the pinned digest on
  x86-64 or `RECORDED_BUILD` (`tools/oracle_manifest.py`), the tag of the
  aarch64 image that earlier captures record. An edit to the pin fails every
  capture of the old digest. The two builds can
  differ in the last bits of a floating-point answer, as ST_Transform does, so a
  capture on the other build is a new capture, not a reproduction. A native
  capture instead records `reference.kind = native`, exact `server_version`,
  `postgis`, `geos`, `proj`, `build` and `initdb` fields, and an `artifacts`
  map of portable package/runtime filenames to SHA-256 digests. PostgreSQL
  and PostGIS releases must match `tests/fixtures/reference-environment.json`.
  Native GEOS/PROJ versions identify that separate build; native identities
  contain no image or data-directory fields;
- the sha256 of each stored SQL, input and answer file and of each input read
  from outside the fixture;
- the sha256 of the capture SQL, the text sent for the stored answers, which the
  generator renders without the reference.

No digest covers the other manifest fields. Where a generator renders a field, its `check`
compares the manifest's with the rendering; a field no generator renders, as in a manifest whose
generator is gone, is protected by review.

Nothing records the tooling that writes a fixture. Recapture a case only when its
SQL, its inputs or the pinned reference change. An edit to a generator or shared
helper that renders the same SQL and inputs needs no recapture, and its check
still passes. An edit that changes a case's SQL or inputs, or the capture SQL,
fails the check until the case is captured again. A pre-commit fixture check is selected by its
generator, which renders its SQL and inputs, its stored files, the outside inputs it records and the
pin (`tests/fixtures/reference-environment.json`), which fixes the accepted builds. Shared helpers and
other tooling never select it.

`uv run tools/oracle_manifest.py verify` checks the stored-oracle manifests
with no generator, network, Docker or reference. A manifest is a tracked JSON
file holding any provenance or digest key (`reference`, `reference_pin`,
`gdal`, `authorship`, `generator`, `sha256`, `input_sha256`,
`capture_sha256`), except the non-oracles its `NOT_ORACLES` names with a
reason; a JSON file another manifest records in its `sha256` is that
manifest's data, not a manifest. `verify` checks each manifest's provenance:
`generator` and the identity of the reference engine. `generator` is a tracked file or,
for a capture whose tool is not in the repository, a declaration that begins `not in the
repository: ` and names the tool and why it is gone;
`verify` fails any other `generator`. A manifest without
`authorship` has inputs written by cuGeo; it records `authorship` only when its
inputs come from outside, naming the dataset or corpus. A PostGIS reference records its
versions, image digest, build and initdb settings, which `check_identity` compares with the pin,
or the native identity above; a GDAL reference records its version, driver and
the sha256 of its build's files; a GEOS reference run through shapely records
the shapely and GEOS versions and the sha256 of their library files. It also checks the sha256 of each file the
manifest records, which must be tracked and not a symbolic link, and that the
manifest records every file of its fixture directory but the README.md files it
lists in `documentation`. A fixture derived from other stored files, not from a
reference, declares `derived_from` with their sha256 instead of `reference`. A
fixture written by hand, with no generator and no reference, declares `hand_built`, a
string naming its oracle, instead of both; it cannot combine with a generator or a
reference, and `verify` fails a manifest with no generator that lacks the
declaration. A
full run also reads the manifests of `--base REV` (default: the merge base of
HEAD and origin/main) and fails a manifest that is gone while a file it sealed
is still tracked; a stored oracle that never had a manifest is outside its
reach. A merge-tier test runs `verify` on the tracked tree, with the base the
gate sets in `CUGEO_CI_BASE`. The docstring of `verify` defines each failure.
With file arguments, `verify` checks only the manifests those files touch. The
pre-commit check `oracle-manifests` passes it the staged paths, so a commit is
checked against the manifests it stages and those whose files it stages.

The spatial-cuda `postgis-*` binary fixtures under `backends/cuda/tests/{classification,proximity,fragments}`
are pinned historical fixtures: the pinned reference's stored answers, each with a JSON receipt that
`oracle_manifest.py verify` checks. `tests/classification/frozen-captures.json` pins their hashes for the
native readers.

`tools/geometry_unary_union_fixture.py generate|check` writes and checks
`backends/cuda/tests/geometry/fixtures/unary-union-cases.hpp` from
the retained scalar-union fixtures through their strict loader.

`tools/abi_mirrors.py` writes the C ABI mirrors, layout probes, pins and
status-class renderings into the build tree: the Cargo build scripts call it
through `tools/abi_build.rs` and the CMake builds through a custom command,
and each reruns it when an input its depfile names changes. No output is
checked in. `engine_layers.py --write-doc` generates the engine architecture
document's include edges.

## Retained evidence

Use mutable build and target directories for focused development checks.
Create an append-only attempt when a capability milestone closes, a contract
is frozen for external use, a material failure is resolved, an exact candidate
needs independent review, or an expensive or nonrepeatable observation needs
preservation. Retain failures and partial output; correct an attempt with a new
attempt or an append-only supplement.

Record commands and exit statuses, logs, source and dependency identities,
failures and artifacts needed to inspect or replay the claim. Build objects and
scratch trees are caches unless the receipt gives a reason to retain them.
Reference immutable artifacts by path and SHA-256 when possible. Check
references before removing an existing attempt.

## Pre-commit hook

The repository's `.githooks/pre-commit` and `.githooks/pre-merge-commit` run
the check-only `tools/pre_commit.py` driver on a snapshot of the Git index,
after the [SPDX header fix](../../tools/AGENTS.md#spdx-headers) of the staged files.
Install the hooks as described in
[Run development checks](../docs/implementation/development-checks.md#install-the-hook).
[Where things go](../docs/implementation/where-things-go.md#githooks) maps
their files.
Apart from the header fix, the hook does not regenerate or stage files, and an
unstaged change does not affect its checks. The header fix skips a merge in
progress. The hook is optional, so the merge gate remains the guarantee.

Each module of `tools/pre_commit_checks/` declares one check and the paths
that select it, and the driver discovers them. Add a check as its own module,
named for the check, and put its selection test in its tool's test file; a
check needs no GPU, CUDA toolkit or build tree. The driver's docstring gives
selection and exit behavior.

## Agent-facing indexes

Committed indexes are generated from their sources in the change that moves
those sources. Run matrix commands from `cugeo-geometry/` with its pinned Rust
toolchain; the SQL generator needs the parser toolchain in the
[spatial-sql README](../crates/sql/README.md).

| Index | Regenerate | Fails when stale |
| --- | --- | --- |
| `crates/plan/tests/fixtures/spatial-plan-support.json` | `cargo run --locked -p cugeo-geometry-plan --example explain -- matrix > crates/plan/tests/fixtures/spatial-plan-support.json` | `crates/plan/tests/plan/artifacts.rs` |
| `crates/sql/tests/fixtures/spatial-sql-support.json` | `cargo run --locked -p cugeo-geometry-sql --features reference --example sql_frontend -- matrix > crates/sql/tests/fixtures/spatial-sql-support.json` | `crates/sql/tests/frontend/acceptance.rs` |
| Include edges of the engine in `backends/cuda/architecture.md` | `uv run python tools/engine_layers.py --write-doc` | `engine_layers.py`, `test_engine_layers.py` |

Hand-written ownership and layer maps record decisions and are checked against
the tree.

## Test tiers

`tools/tiers.py` defines `merge`, `nightly` and `on-demand`. Tests default to
`merge`. A test declares a later tier in its own source: a ctest
`tier:nightly` or `tier:on-demand` label, Python's `@tiers.tier`, or a
`tier:<tier>` clause in a live test's ignore reason
(`#[ignore = "live: needs VAR; tier:nightly; ..."]`). Cargo tests are
merge-tier; move a test too slow for every merge to the live runner. Use the
shared test-writing skill and its geometry extension when changing tests.

The 60 s merge-tier budget is the
[geometry test-writing skill's](../.agents/skills/cugeo-geometry-test-writing/SKILL.md)
rule. `test_membership.py check` reads each entry's `time`
from the suite's JUnit file in a merge run and reports; it never fails on time.
It prints `SLOW <suite>: <test>: <seconds> s` for every entry over 60 s and
`OVER <suite>: <test>: <seconds> s` for every entry over 90 s, the flag line,
that lacks `budget:exempt`. Time never fails the check: run-to-run variance
on one host exceeds 1.5x, so a time limit would fail sound changes. An entry is exempt from the `OVER` line only through the ctest
label `budget:exempt` on its own registration, with its reason in a comment
beside it; `SLOW` still lists it. The check fails on a JUnit file that is
missing, unreadable, lists no test or gives a test no duration. Shorten or
split a slow entry, or move it to `tier:nightly`, before exempting it.

The same limit holds per test method of every Python unittest suite
(`python-api`, `python-workflows`, `python-qualification` and the others), by
the `seconds` column of the suite's `<suite>.tests.tsv`, the test's
startTest-to-stopTest time. `check` prints the same `SLOW` and `OVER` lines
for it. A test is exempt from `OVER` only through `@tier("merge",
budget_exempt="<reason>")` on the test or its class; `SLOW` still lists it.

Every change runs the `merge` tier. The `nightly` and `on-demand` tiers run
outside it, on hardware that has their inputs. A change that needs a run on
aarch64, sm_110 or sm_121 hardware asks for one in its result note.
`python-qualification` has no nightly tier, and `test_membership.py check`
refuses a test of it at that tier.

Optional-service checks print `SKIP <reason>` and exit 77 when the selected
service is unavailable. A missing reference selection is an error, not a skip.
The merge gate reports skips and fails when a required suite skips. See the
individual check and `tools/run_all_suites.sh` for their contracts.

## Merge gate

`tools/run_all_suites.sh` runs and grades the required suites. Its header
describes prerequisites, suite selection, admission, logs and failure
behavior; `--list-suites` lists suites. The gate checks that prebuilt trees
belong to this checkout and are current, refuses exported regeneration
switches, and passes only when every required suite records PASS. Reusing
`--log-dir` removes its earlier suite results and associated logs.

The gate includes SF1 SpatialBench grading and the forced-generic comparison
where the default route selected a fused implementation. See the
[case table](spatialbench_generalization/cases/README.md) for its oracles and
comparison rules. The shared tools guide describes
[gate scope](../../tools/AGENTS.md#gate-scope).

### Test membership

`tools/test_membership.py` owns the gate's per-test check. The tests a suite
must run are the tests its build lists: the ctest tree, the cargo test
binaries, the live runner's listing and the Python suites' sources, each at
the tier its own source declares. `check` fails when a listed test of the
run's tier did not run, when a run names a test its listing lacks, and when a
suite's listing is empty or unreadable. No file lists the tests: adding,
renaming, re-tiering or deleting a test changes only the test. The gate's log
names each test the base commit listed that the head does not (`REMOVED`), for
review. Its docstring describes `preflight`, `check` and the waiver tables.

`tests/membership/` holds only exceptions, each with a reason: one file per
declared skip, `skips/<suite>/<test>.txt`, so a change that declares a
skip adds a file instead of a row beside other changes' rows, then
`unrun.tsv` and `negative-controls.tsv`. `check` also fails a declared skip that
no test of its suite's listing matches.
Host-dependent ctest entries remain registered and report `SKIP <reason>`
with exit 77 when their required host tool or input is absent.

### Upstream names

`tools/upstream_names.py` checks every tracked file in the repository,
including other libraries, outside stored oracle data (`.json`, `.tsv`,
`.inc`, `.bin`, and every file a stored-oracle manifest records in its
`sha256`), for names of the reference engines' internal classes,
methods, C functions and library files. Text states the behaviour the code
matches; it names no upstream internal. The checker's `ALLOWED` list holds
the only exceptions: quoted reference error messages and their prefixes, the
library file names the CI image check looks for, and the reference symbols a
detector rejects. An entry is a string, not
a file, so a name beside it still fails, and a qualification test requires each
entry to occur in the tree. A tracked file is exempt only through a data
suffix or a manifest's `sha256` record. cuGeo's own identifiers are outside the pattern.
The test-membership preflight and the main CPU checks run it. Missing or
unreadable tracked content fails the check, and so does a tree with no text
file to scan or with no readable manifest.

## Mutation runs

`tools/mutate_diff.py` is an opt-in check outside the gate. Its docstring
describes prerequisites, supported mutations, reporting and exit statuses.
Commit first: it refuses a dirty target file. Report survivors with the reason
they survived and keep the report and wall time in the result note.

## SpatialBench case table

The [case table README](spatialbench_generalization/cases/README.md) defines
case inputs, admission, comparison and pin regeneration. Record current
admission behavior and review the generated differential pin when adding or
changing a case.

`spatialbench_generalization/run.py` reads `SEDONA_SPATIALBENCH` for the
sedona-spatialbench checkout and its reference environment. It reads
`SPATIALBENCH_DATA` for the SpatialBench v0.1.0 Parquet root; when unset,
it uses `$SEDONA_SPATIALBENCH/spatialbench-data/v0.1.0` if the checkout is
set. A command that needs an unset input exits naming the variable.

## Build and run a commit

`tools/build_and_run.sh` builds the commit of a clean checkout and runs one
tier's suites on it, for a caller outside the merge gate such as the nightly:

```bash
tools/build_and_run.sh [--tier merge|nightly|on-demand] [--arch SM] [--sanitizer PATH] \
  [--tier2-refs DIR] --log-dir DIR <build-dir> <sf1-dir>
```

Run it from a checkout of the commit, for example a
`git worktree add --detach <dir> <sha>`; relative paths in its arguments are
the caller's. It refuses, with exit 2 before anything runs, bad usage and a
checkout whose `git status` fails or shows changes. It writes the commit to
`DIR/commit`, then runs `uv sync --all-groups --locked` and
`tools/build_native.sh --prefix <build-dir> --tests` with the steps the suites
read, logging both to `DIR/build.log`. It builds cugeo-velox only when
`CUGEO_VELOX_RAPIDS` names a patched cuDF (with `CUGEO_VELOX_CLONE`,
`CUGEO_VELOX_DEPS` and `CUGEO_VELOX_DOWNLOADS` as its caches), and otherwise
leaves `ctest-cugeo-velox` out with `--leave-out`. A failed build prints
`FAIL build rc=<rc> log=DIR/build.log` and exits 1. Then
`tools/run_all_suites.sh --tier <tier> --log-dir DIR --ordinary-admission`
runs the suites on `<build-dir>` and `<sf1-dir>`: its summary goes to stdout,
its logs, JUnit reports and `timeline.tsv` to `DIR`, and its exit status is
the command's. As in the merge gate, the build and the suites run without
`CUDACXX`, `CUDAHOSTCXX` and `CMAKE_PREFIX_PATH`, and the suites read
`SEDONA_SPATIALBENCH`. `--tier` defaults to `merge`; `--arch` and
`--sanitizer` go to `build_native.sh`, `--tier2-refs` to `run_all_suites.sh`.

## Results history

`tools/results_history.py` ingests gate results into the Parquet
history at `$CUGEO_RESULTS_HISTORY` or `--root`;
`tools/results_history_query.py` queries it. Both use the `history`
dependency group. Their docstrings describe supported inputs and refusals.

## Cold benchmark

`spatialbench_generalization/run.py bench` times SpatialBench's canonical
queries `q1` to `q12` at the scales it is given, on a build of the commit
(`SX_QUERY` and `SPATIAL_CUDF_LIBRARY`, or `--bin-dir`); its docstring gives
its options. It runs on a dedicated host, outside the merge gate. First,
`run.py bench` waits until the host is quiet: no
GPU compute process, GPU utilization at most 5%, at most 0.75 CPUs' worth of
CPU time busy over a 5-second sample of `/proc/stat`, and no build process.
The load average is not used: it counts threads in uninterruptible sleep,
which use no CPU, and an idle Jetson keeps several kernel workers there. It
then times `--rounds N` rounds (default three, the canonical benchmark) of the twelve queries at each scale. A run
of fewer rounds or of a partial selection records that it is not canonical, and its summary's median and range are
over the runs it has.

Each run is a fresh `sx-query` process with `SCUDF_QUERY_PROFILE` unset and
fresh, empty `CUDA_CACHE_PATH` and `LIBCUDF_KERNEL_CACHE_PATH` directories, so
no JIT-compiled kernel survives between runs. The cache-drop command
and the run share one `tools/gpu_run --exclusive --quiet` window, capped above
the scale's timeout. The window starts once the GPU is idle. When another
process takes the GPU, the window's guard ends the run with exit 86, and the
run is kept as `invalid` and left out of the summary.

The published figure is `wall_ms`: the time of the `sx-query` process from
its start to its exit, measured inside its host-memory scope. Starting that
scope costs tens of milliseconds, which the record keeps apart as
`scope_ms`.

Two options describe the host:

- `--cache-drop`: the cache-drop command, whose last word is the installed
  helper, for example `sudo -n /usr/local/sbin/<helper>`. The helper, run as
  root through a sudo rule, syncs, drops the page cache, dentries and inodes
  (`echo 3 > /proc/sys/vm/drop_caches`), compacts memory and prints
  `/proc/buddyinfo`. The manifest records its SHA-256 and operations.
- `--power`: the expected power setup as a JSON object, naming only fields the host
  can measure. On Jetson those are `power_mode`, the `nvpmodel` mode, and
  `jetson_clocks`. On other hosts they are any of `power_limit`,
  `application_graphics_clock` and `application_memory_clock`, as
  `nvidia-smi` prints them. A field `nvidia-smi` reports as `N/A`,
  `Not Supported` or a bracketed message such as `[N/A]` cannot be measured,
  so naming it refuses.

`run.py bench` refuses to time, writes `DIR/REFUSED` and no summary, and
prints `REFUSE <check>: <reason>` when:

- `tree`: the checkout is not the clean commit;
- `power`: a configured power field cannot be measured, or differs from
  `--power`;
- `gpu`: a process holds the GPU when the suite starts, or the preflight's
  guarded cache drop does not get an idle GPU within its 20-minute window;
- `cache-drop`: the cache-drop command or its helper fails;
- `config`: either option is missing, or `--power` names a field the host
  does not report;
- `diskstats`: `/proc/diskstats` has no reads of the data's block device;
- `manifest`: the manifest lacks a field;
- `quiet`: after the preflight, the host is not quiet within
  30 minutes, or its GPU utilization, `/proc/stat` or build processes cannot
  be read.

The manifest records the commit, the build's versions and artifact
identities, the host, the GPU, the SHA-256 of every Parquet file read, the
timeouts, the environment, the guard, the cache-drop helper and the JIT cache
policy. Per run, it records the run's start, guard verdict, the argv it
launched (`gpu_run`, the cache drop and the engine) with the variables added
to its environment, and the JIT cache bytes it compiled. It also records the
temperatures before and after the run. Memory is recorded right after the cache drop and after the
run: MemAvailable, MemFree and the page cache, which shows the cache drop took
effect.

After a scale's timed rounds, one more cold run per query sets
`SCUDF_QUERY_PROFILE=1` to show where the time goes. `run.py`'s
`PROFILE_SPANS` maps every profile stage the engine emits to a bucket: the
Parquet read path, WKB decode, the operator less its input advance, input
advance (which overlaps the read and decode of streamed chunks) and other.
A stage it does not name refuses the report. The data device's bytes read,
from `/proc/diskstats`, are recorded beside it.

`run.py compare` grades every run at SF1 to SF100 against the tier-2
reference cache, and `run.py bench-report --out DIR [--reproduce CMD]` writes
the summary: for each query, the median and range of `wall_ms` over its
correct runs, beside the profiled run's `e2e_ms` and attribution. SF1000 runs
are timing-only. A wrong, crashed, timed-out, rejected, invalid or uncompared
run stays in the results and is left out of the summary. The report's records
name their files relative to `DIR`, so it regrades after the run's other logs
are gone. Its README gives `CMD` and the steps that reproduce the run by hand:
the host configuration from `DIR/host.json` when present, the pinned versions,
and one bash script that builds the commit with `tools/build_native.sh` and
the merge gate's `sx-query` build, then runs the recorded `run.py bench`
command.
