#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Test runner: run every test suite of one tier and print one PASS, FAIL or SKIP line per suite.
#
#   tools/run_all_suites.sh [--tier merge|nightly|on-demand] [--suites S,...] [--leave-out S,...]
#                           [--log-dir DIR] [--tier2-refs DIR] [--ctest-cost-data DIR] [--ctest-regex RE]
#                           [--ordinary-admission] <build-dir> <sf1-dir>
#   tools/run_all_suites.sh --list-suites | --list-host-suites
#
# <build-dir> and <sf1-dir> need not exist; an empty one exits 2. A suite that
# reads a prebuilt tree needs <build-dir> to hold the built cugeo-geometry-cuda-build, cugeo-geometry-cuda-sdk
# (installed), cugeo-geometry-cudf-build and cugeo-geometry-cudf-interop-build trees (see the dev
# build instructions; tools/build_native.sh --tests interop builds the last
# against the stock env), and cugeo-geometry-velox/ from tools/build_native.sh --prefix
# <build-dir> --velox-rapids <patched-cudf>/rapids velox.
# --tier (default merge) selects the tests of that tier and the tiers before it
# (tools/tiers.py); it is exported to every suite as CUGEO_TEST_TIER and picks
# the ctest labels.
#
# First, rust-toolchain (tools/rust_toolchain.py) checks that the compiler cargo
# invokes, cargo, clippy and rustfmt are the release rust-toolchain.toml pins,
# and test-membership-preflight (tools/test_membership.py preflight) checks the
# membership tables and that each prebuilt tree is this checkout's and up to
# date (ninja -n); when either fails the gate stops before any other suite.
# python-qualification and descriptor-ctest run under uv run --group native-build, so the cmake, ctest
# and ninja they find on PATH are the pyproject.toml native-build group's. descriptor-ctest's tree uses
# CMake's default generator, whose build tool (make, for Unix Makefiles) still comes from PATH; each
# configure unsets the tree's cached CMAKE_MAKE_PROGRAM, so a reused tree resolves it again.
# Then four lanes run at once:
#   CPU:   cargo, Python suites, the descriptor-validation ctest and tier-2
#          references; release test and driver builds run immediately after the
#          native-parity prebuild;
#   Raster: the raster-host suite alone: it builds into its own target
#          directories under <build-dir>, runs the Python on PATH and keeps its
#          cugeo-proj uv environment in <build-dir>/proj-host, so it shares
#          with the CPU lane only the cargo package cache, which cargo locks;
#   GPU 1: Raster and PROJ merge GPU delegates, then the SDK ctests (ctest -j CTEST_JOBS, default 4), then the
#          cudf-interop ctests but those labeled whole-gpu, then the
#          cugeo-geometry-velox ctests (with the extracted host libraries of
#          cugeo-geometry-velox/deps on LD_LIBRARY_PATH);
#   GPU 2: the cugeo-geometry-cudf ctests (-j CTEST_JOBS, default 8), then the live
#          tests, the python-api and python-workflows suites (under <build-dir>/env/bin/python, the
#          interpreter of the native env, in the uv environment
#          <build-dir>/python-api-venv; python-api first builds the cugeo-geometry and cugeo-proj wheels
#          into <build-dir>/python-api-wheels, which CUGEO_TEST_WHEEL_DIR names to its tests, and
#          builds the release cugeo-geometry-query, which CUGEO_GEOMETRY_QUERY names to them; tier2 reuses that build), the
#          cugeo-geometry-query release build (once per gate run) and tier-2 SpatialBench run at SF1 (data: the <sf1-dir>
#          parent) and its forced-generic route where that run selected a fused
#          implementation.
# A ctest suite runs the tests of its tree that the tier and its Suite.select
# label options (tools/membership/tables.py) pick: ctest-cugeo-geometry-cudf-interop leaves out
# the tests labeled whole-gpu, which ctest-cugeo-geometry-cudf-interop-whole-gpu selects.
# Once every lane has ended, the whole-device phase runs each whole-device suite
# (Suite.whole_device; ctest-cugeo-geometry-cudf-interop-whole-gpu), one test at a time, under
# tools/gpu_run --all, which holds every slot of the device, so nothing else that
# gpu_run admits uses it meanwhile. Such a suite fails when the tier holds no test
# of it (ctest --no-tests=error) and when its JUnit report shows a test that did
# not execute and pass, a skip included; test-membership also fails such a skip
# and a test its tree lists that did not run.
# Release executors wait for PASS from every selected release build-only check;
# a failed check or a producer that ends without a result fails the executor.
# Unselected build checks add no dependency. Other suites run in parallel.
# When all lanes end, tier 2 is graded (run.py compare, then report --gate
# --differential); report runs even without references or when compare fails,
# so crashes, hangs, missing runs and admission changes still fail. Then
# test-membership (tools/test_membership.py check) fails a test a suite's build
# lists for the tier that did not run, and a skip without a declared skip.
# A ctest test without its own TIMEOUT gets 1200 s, and a test that times out
# is retried once, serially, after the suite's parallel phase has ended
# (tools/ctest_timeout_retry.py); no other failure is retried. A TIMEOUT line
# names every retried test, even when its retry passed. A SANITIZER ATTACH RETRY line likewise names every test whose
# sanitizer run failed to attach to the device and was repeated
# (backends/cuda/cmake/run_compute_sanitizer.sh), with a copy of the
# tree's LastTest.log. Each ctest-* suite copies its tree's available
# LastTest.log unchanged, whether it passed or failed; a missing raw log is
# disclosed. A tree with no selected tests fails.
# --ctest-regex RE runs only the tests of the selected tier that RE (ctest -R)
# matches in each ctest-* suite; such a suite that it matches no test of fails.
# --list-suites prints the suites the gate requires, one per line, and exits.
# --list-host-suites prints the host suites, one per line, and exits: the suites
# whose commands run no CUDA program and need no GPU.
# --suites runs only the named suites of that list, in their lanes, and requires exactly them; the
# prebuilt trees of the suites it leaves out are not read, and test-membership-preflight and
# test-membership get each membership suite outside the selection as test_membership.py --leave-out;
# when that leaves out a suite --leave-out does not, test-membership also gets --scoped, which skips its
# unrun-file rule.
# A name the list does not hold exits 2.
# CUGEO_CI_PROJ_PREFIX restricts an explicit ON run to CUDA Transform and the
# installed Python Transform case through the existing suites and membership.
# Other suites and a caller-provided ctest regex are refused in this mode.
# --leave-out names membership suites (tools/membership/tables.py) that this host does not run: they are not
# required, and test-membership-preflight and test-membership get each as test_membership.py --leave-out.
# A name the list does not hold, or that --suites also names, exits 2.
# A selection that holds a suite other than a host suite runs its checks before
# the lanes and its lanes under tools/gpu_run --slots K --priority train on
# device 0, with K = min(2, N) for the device's N slots, one slot per GPU lane:
# it waits for K slots, ahead of normal jobs that arrive after it, and holds them
# until its lanes end; other GPU jobs run beside it in the remaining slots, an
# --exclusive one is refused while it runs, and the gpu_run calls of its tools
# run inside its hold. It releases them before the whole-device phase, which
# then waits as a train of N slots (gpu_run --all --priority train): another
# gate's lanes keep their slots until they end, and the phase never waits on a
# slot it holds itself. --ordinary-admission takes one slot at ordinary priority
# instead (gpu_run's one-slot job), for a run that is no gate and must not go
# ahead of one; its whole-device phase is gpu_run --all at ordinary priority,
# which on a device of more than one slot gpu_run refuses (exit 75, so the suite
# fails) while a train holds a slot. A caller that already holds the admission
# keeps it, and the phase escalates inside it as gpu_run's Nesting describes.
# Once admitted, the runner prints a "GPU admission:" line naming which.
# A gpu_run setup error, such as a missing $CUGEO_GPU_LOCK_DIR, exits 2 before any suite,
# as does such a selection with CUDA_VISIBLE_DEVICES set and empty, after a
# "REFUSE gpu-admission (missing capability)" line naming its GPU suites.
# A selection of host suites only takes no GPU admission: its suites run with
# every CUGEO_GPU_* variable unset and CUDA_VISIBLE_DEVICES set and empty.
# An exported regenerate switch (SPATIAL_CASES_WRITE_*, SPATIAL_CASES_*_DUMP)
# exits 2 with a "REFUSE regenerate-switch" line naming it, before any suite.
# --tier2-refs: the tier-2 reference cache (default <build-dir>/tier2-refs),
# keyed by reference SQL, engine order and reference environment pin.
# --ctest-cost-data: carries each ctest tree's CTestCostData.txt in DIR, so a
# new tree starts its long tests first; the file is copied in before and out
# after each ctest run.
# All unavailable-service suites exit 77 after a "SKIP <reason>" line and are
# reported SKIP. Tier 2 needs the sedona-spatialbench environment. Exit 77 without that line is FAIL, as is tier 2 with
# SEDONA_SPATIALBENCH unset (exit 1 naming it); a set checkout without its
# .venv is the SKIP. Every suite is required at every tier, so a SKIP fails
# the gate.
# Exit status is 0 only when every expected suite recorded PASS; a FAIL, a SKIP,
# a suite with no result or a lane that exits nonzero gives 1. The last line
# counts pass, skip and fail. Logs go to --log-dir (default
# <build-dir>/all-suites/<utc>); a reused log directory loses its earlier
# results and tier-2 runs. timeline.tsv records each suite's start, end and
# result on the gate clock, which starts with the runner, in whole seconds. The start and PASS
# duration include prerequisite waits. Each dependent suite's log records "EXECUTOR START at N s: selected release builds ready"
# immediately before invoking its command, including when no selected build needs waiting.
# Subtract N from the suite's timeline end for its execution-only duration in whole seconds.
set -u
usage() { sed -n '4,7p' "$0" >&2; exit 2; }
arguments=("$@") caller_dir=$PWD script=$(realpath "$0")
root=$(cd "$(dirname "$0")/.." && pwd)

# Every suite the gate records, in lane order; a suite missing from its status
# directory when the lanes end is FAIL.
expected=(rust-toolchain test-membership-preflight build-native-parity cargo-fmt cargo-clippy cargo-test cargo-build-no-default raster-host
  python-qualification python-documentation
  python-stage-oracle descriptor-ctest build-live-tests
  tier2-references ctest-cugeo-geometry-cuda ctest-cugeo-geometry-cudf-interop ctest-cugeo-geometry-velox
  ctest-cugeo-geometry-cudf
  live-tests python-api python-workflows tier2-run tier2-generic ctest-cugeo-geometry-cudf-interop-whole-gpu tier2
  proj-gpu raster-gpu test-membership)
# The host suites. A suite joins this list only when no command it runs creates a CUDA context or
# needs a GPU, even where one is visible; a read-only nvidia-smi query for recorded metadata, which
# succeeds or is tolerated without CUDA devices, is no GPU work. Every other suite needs GPU admission.
host_suites=(rust-toolchain cargo-fmt cargo-clippy python-qualification python-documentation python-stage-oracle
  descriptor-ctest raster-host build-native-parity cargo-build-no-default build-live-tests)
release_builds=(build-live-tests)

case ${1:-} in
  --list-suites | --list-host-suites)
    [ $# -eq 1 ] || usage
    if [ "$1" = --list-suites ]; then printf '%s\n' "${expected[@]}"; else printf '%s\n' "${host_suites[@]}"; fi
    exit 0 ;;
esac
# Regenerate switches: environment variables that make a test write its pin or
# a dump file instead of comparing; that test then fails. Nothing in the gate
# sets them, so an exported one comes from the caller, and the gate refuses
# early with its name instead of running suites that would rewrite pins.
regenerate_switch() {
  case $1 in
    SPATIAL_CASES_WRITE_* | SPATIAL_CASES_*_DUMP) return 0 ;;
  esac
  return 1
}
switches=()
for name in $(compgen -e); do
  ! regenerate_switch "$name" || switches+=("$name")
done
if [ ${#switches[@]} -gt 0 ]; then
  echo "REFUSE regenerate-switch: ${switches[*]} set; unset it to run the gate (tools/AGENTS.md#merge-gate)" >&2
  exit 2
fi
tier=merge logs="" tier2_refs="" cost_data="" only="" left_out="" ctest_regex=() ordinary_admission=""
while [ $# -gt 0 ]; do
  case $1 in
    --tier) tier=${2:?}; shift 2 ;;
    --suites) only=${2:?}; shift 2 ;;
    --leave-out) left_out=${2:?}; shift 2 ;;
    --log-dir) logs=${2:?}; shift 2 ;;
    --tier2-refs) tier2_refs=${2:?}; shift 2 ;;
    --ctest-cost-data) cost_data=${2:?}; shift 2 ;;
    --ctest-regex) ctest_regex=(-R "${2:?}"); shift 2 ;;
    --ordinary-admission) ordinary_admission=1; shift ;;
    --) shift; break ;;
    -*) usage ;;
    *) break ;;
  esac
done
[ $# -eq 2 ] || usage
# A run that takes its own GPU admission runs in two phases (header): this process waits for the lanes' admission
# and runs the lanes phase as its child under it, which CUGEO_GATE_LANES (the log directory) and CUGEO_GATE_CLOCK
# (the epoch second of the gate clock's zero) mark; then it runs the rest itself. phase is admit in such a parent,
# lanes in its child, and empty in a run whose caller holds the admission or that needs none, which runs both.
lanes_of=${CUGEO_GATE_LANES:-} phase=""
if [ -n "$lanes_of" ]; then
  phase=lanes logs=$lanes_of SECONDS=$((EPOCHSECONDS - ${CUGEO_GATE_CLOCK:?}))
fi
unset CUGEO_GATE_LANES CUGEO_GATE_CLOCK
listed() { local name=$1; shift; printf '%s\n' "$@" | grep -qx -- "$name"; }
leave=()
scope=()
if [ -n "$left_out" ]; then
  IFS=, read -ra dropped <<<"$left_out"
  for name in "${dropped[@]}"; do
    listed "$name" "${expected[@]}" || { echo "run_all_suites.sh: --leave-out: '$name' is not a gate suite" >&2; exit 2; }
    [[ ",$only," != *",$name,"* ]] || { echo "run_all_suites.sh: '$name' is in both --suites and --leave-out" >&2; exit 2; }
    leave+=(--leave-out "$name")
  done
  kept=()
  for name in "${expected[@]}"; do
    listed "$name" "${dropped[@]}" || kept+=("$name")
  done
  expected=("${kept[@]}")
fi
if [ -n "$only" ]; then
  IFS=, read -ra chosen <<<"$only"
  for name in "${chosen[@]}"; do
    listed "$name" "${expected[@]}" || { echo "run_all_suites.sh: --suites: '$name' is not a gate suite" >&2; exit 2; }
  done
  scoped=()
  for name in "${expected[@]}"; do
    ! listed "$name" "${chosen[@]}" || scoped+=("$name")
  done
  expected=("${scoped[@]}")
  members=$(uv run --project "$root" --no-sync python -c 'import sys; sys.path.insert(0, sys.argv[1]); from membership.tables import suites
print("\n".join(suites()))' "$root/tools") || exit 2
  for name in $members; do
    listed "$name" "${expected[@]}" "${leave[@]}" || { leave+=(--leave-out "$name"); scope=(--scoped); }
  done
fi
if [ -n "${CUGEO_CI_PROJ_PREFIX:-}" ]; then
  for name in "${expected[@]}"; do
    case $name in
      rust-toolchain|test-membership-preflight|ctest-cugeo-geometry-cudf|python-api|test-membership) ;;
      *) echo "run_all_suites.sh: Transform qualification forbids suite $name" >&2; exit 2 ;;
    esac
  done
fi
# resolve <argument>: its absolute path, which need not exist; exit 2 when it has none.
resolve() {
  local path
  path=$(realpath -m -- "$1") && [ -n "$path" ] || { echo "run_all_suites.sh: cannot resolve path '$1'" >&2; exit 2; }
  printf '%s\n' "$path"
}
build=$(resolve "$1") || exit 2
sf1=$(resolve "$2") || exit 2
ctest_labels=$(uv run --project "$root" --no-sync python "$root/tools/tiers.py" ctest-regex "$tier") || exit 2
# Each ctest suite's tree, whether it is whole-device, and the ctest options that select its tests of the tier
# that --ctest-regex matches (membership.tables: Suite.tree, Suite.whole_device and ctest_selection), tab-separated.
ctest_suites=$(uv run --project "$root" --no-sync python -c 'import sys; sys.path.insert(0, sys.argv[1])
from membership.tables import ctest_selection, suites
for suite in suites().values():
    if suite.kind == "ctest":
        print(*(suite.name, suite.tree, int(suite.whole_device), *ctest_selection(suite, *sys.argv[2:])), sep="\t")' \
  "$root/tools" "$tier" "${ctest_regex[@]:1}") || exit 2
declare -A selection=() tree_of=()
whole_device_suites=()
while IFS=$'\t' read -r name tree whole options; do
  selection[$name]=$options tree_of[$name]=$tree
  [ "$whole" = 0 ] || whole_device_suites+=("$name")
done <<<"$ctest_suites"
logs=$(realpath -m "${logs:-$build/all-suites/$(date -u +%Y%m%dT%H%M%SZ)}")
tier2_refs=$(realpath -m "${tier2_refs:-$build/tier2-refs}")
gpu_suites=()
for name in "${expected[@]}"; do
  listed "$name" "${host_suites[@]}" || gpu_suites+=("$name")
done
if [ ${#gpu_suites[@]} -eq 0 ]; then
  for name in $(compgen -e); do
    [[ $name != CUGEO_GPU_* ]] || unset "$name"
  done
  export CUDA_VISIBLE_DEVICES=
  echo "host suites only: no GPU admission; CUDA_VISIBLE_DEVICES is empty"
else
  if [ -n "${CUDA_VISIBLE_DEVICES+set}" ] && [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "REFUSE gpu-admission (missing capability): ${gpu_suites[*]} need a GPU; CUDA_VISIBLE_DEVICES is empty" >&2
    exit 2
  fi
  if [ -n "$ordinary_admission" ]; then
    gpu_lanes=1 admission=() whole_device=(--all) admitted="one slot, ordinary priority"
  else
    gpu_lanes=$("$root/tools/gpu_run" --slot-count) || exit 2
    [ "$gpu_lanes" -le 2 ] || gpu_lanes=2
    admission=(--slots "$gpu_lanes" --priority train) whole_device=(--all --priority train)
    admitted="$gpu_lanes slots, train priority"
  fi
  "$root/tools/gpu_run" --held --slots "$gpu_lanes"
  case $? in
    0) echo "GPU admission: $admitted" ;;
    1) [ -z "$lanes_of" ] || { echo "run_all_suites.sh: the lanes phase runs only inside its admission" >&2; exit 2; }
       phase=admit ;;
    *) exit 2 ;;
  esac
fi
[ -z "$cost_data" ] || { cost_data=$(realpath -m "$cost_data"); mkdir -p "$cost_data"; }
cd "$root" || exit 2
run_py=tools/spatialbench_generalization/run.py
membership=tools/test_membership.py
# Every engine or independent-model run has a host-memory cap of $SBR_MEM_MAX without swap
# (tools/memory_cap.py).
export SBR_MEM_MAX=${SBR_MEM_MAX:-48G}
tier2_out=$logs/tier2
# Per-test records left by an earlier run in a reused directory would let a
# suite that writes none pass test-membership; live_tests.py refuses an
# existing log directory.
if [ "$phase" != lanes ]; then
  rm -rf "$logs/status" "$tier2_out" "$logs/python-api-cargo.jsonl" "$logs/tier2-cargo.jsonl" "$logs"/*.junit.xml "$logs"/*.LastTest.log "$logs"/*.tests.tsv "$logs/live"
  mkdir -p "$logs/status" "$tier2_out"
  echo "tier $tier; ctest labels $ctest_labels; logs $logs"
  printf 'suite\tlane\tstart_s\tend_s\tresult\n' >"$logs/timeline.tsv"
fi
geometry_query_built=
export CUGEO_TEST_TIER=$tier
export BINDGEN_EXTRA_CLANG_ARGS=${BINDGEN_EXTRA_CLANG_ARGS:-"-I$(gcc -print-file-name=include)"}

# record <name> <lane> <start> <result> <line>: prints the suite's line and
# keeps its result in status/<name>.
record() {
  echo "$5"
  echo "$4" >"$logs/status/$1"
  printf '%s\t%s\t%d\t%d\t%s\n' "$1" "$2" "$3" "$SECONDS" "$4" >>"$logs/timeline.tsv"
}

# run_suite <lane> <name> <command...>: 0 is PASS, 77 after a "SKIP <reason>"
# line is SKIP, anything else FAIL.
run_suite() {
  local lane=$1 name=$2; shift 2
  listed "$name" "${expected[@]}" || return 0
  local start=$SECONDS rc reason
  "$@" >"$logs/$name.log" 2>&1
  rc=$?
  reason=$(grep -m1 '^SKIP ' "$logs/$name.log" | cut -c6-)
  case $rc in
    0) record "$name" "$lane" "$start" PASS "PASS $name ($((SECONDS - start)) s)" ;;
    77) if [ -n "$reason" ]; then
          record "$name" "$lane" "$start" SKIP "SKIP $name: $reason log=$logs/$name.log"
        else
          record "$name" "$lane" "$start" FAIL "FAIL $name rc=77 without a SKIP line log=$logs/$name.log"
        fi ;;
    *) record "$name" "$lane" "$start" FAIL "FAIL $name rc=$rc log=$logs/$name.log" ;;
  esac
}

# capped <command...>: runs a suite whose runs are capped at $SBR_MEM_MAX. Inside a CI image step (CUGEO_CI_STEP
# names its container) the suite runs in its own sibling container capped at $SBR_MEM_MAX, which holds the cap of each
# of its runs in turn and inherits this runner's GPU admission (tools/ci_image_run.py sibling); elsewhere it runs here
# and gives each run a systemd scope.
capped() {
  if [ -n "${CUGEO_CI_STEP:-}" ]; then
    python3 "$root/../tools/ci_image_run.py" sibling --memory "$SBR_MEM_MAX" --gpu-run "$root/tools/gpu_run" -- "$@"
  else
    "$@"
  fi
}

# executed <junit> <command...>: runs the command and, when it passes, fails unless the ctest JUnit report lists a
# test and shows that every test it lists executed and passed: ctest passes a run whose tests all skipped.
executed() {
  local junit=$1
  shift
  "$@" || return
  uv run --project "$root" --no-sync python -c 'import sys; sys.path.insert(0, sys.argv[1])
from pathlib import Path
from membership.records import ctest_record
seen = ctest_record(Path(sys.argv[2]))
missed = [f"{name} ({test.detail})" for name, test in sorted(seen.items()) if not test.passed]
for line in missed:
    print(f"FAIL {line}: did not execute and pass; a whole-device suite skips none")
if not seen:
    print(f"FAIL {sys.argv[2]} lists no test")
sys.exit(1 if missed or not seen else 0)' "$root/tools" "$junit"
}

# The bytes of a passing test's output that a ctest JUnit report keeps (ctest's default is 1024):
# gate-logs/<suite>.junit.xml is the one place a passing test's timings and diagnostics survive.
junit_output_bytes=16777216

qualified_ctest() {
  local record=$1
  shift
  rm -f "$record"
  uv run --no-sync python "$root/tools/membership/qualification.py" "$build" "$record" || return 1
  "$@"
}

# ctest_suite <lane> <name> <tree> <jobs>: the suite's tests that its selection picks out of the tree, in the one
# phase Suite.whole_device names: a whole-device suite runs only in the whole-device phase, under tools/gpu_run
# --all, and every test it selects must execute and pass (executed); any other suite only in its lane.
ctest_suite() {
  local lane=$1 name=$2 tree=$3 jobs=$4 options admission=()
  listed "$name" "${expected[@]}" || return 0
  local qualification=()
  if [ -n "${CUGEO_CI_PROJ_PREFIX:-}" ] && [ "$name" = ctest-cugeo-geometry-cudf ]; then
    qualification=(qualified_ctest "$logs/$name.identity.json")
  fi
  if listed "$name" "${whole_device_suites[@]}"; then
    [ "$lane" = whole-device ] || return 0
  else
    [ "$lane" != whole-device ] || return 0
  fi
  IFS=$'\t' read -ra options <<<"${selection[$name]:?}"
  [ "$lane" != whole-device ] ||
    admission=(executed "$logs/$name.junit.xml" "$root/tools/gpu_run" "${whole_device[@]}" --)
  local cost=$tree/Testing/Temporary/CTestCostData.txt carried=$cost_data/$name.CTestCostData.txt
  local last=$tree/Testing/Temporary/LastTest.log
  rm -f "$last"
  if [ -n "$cost_data" ] && [ -f "$carried" ]; then
    mkdir -p "$(dirname "$cost")" && cp "$carried" "$cost"
  fi
  run_suite "$lane" "$name" "${qualification[@]}" "${admission[@]}" uv run --project "$root" --no-sync python \
    "$root/tools/ctest_timeout_retry.py" "$logs/$name.junit.xml" -- \
    ctest --test-dir "$tree" --output-on-failure -j "$jobs" --timeout 1200 \
    --test-output-size-passed "$junit_output_bytes" --no-tests=error "${options[@]}"
  if [ -f "$last" ]; then
    cp "$last" "$logs/$name.LastTest.log"
  else
    echo "RAW LOG UNAVAILABLE $name: $last"
  fi
  [ -z "$cost_data" ] || [ ! -f "$cost" ] || cp "$cost" "$carried"
  # A serial retry after the parallel phase passes the suite; name the tests so a hang that
  # recurs only sometimes stays visible.
  local retried
  retried=$(sed -nE 's/.*Test +#[0-9]+: ([^ ]+) .*\*\*\*Timeout.*/\1/p' "$logs/$name.log" | sort -u | tr '\n' ' ')
  [ -z "$retried" ] || echo "TIMEOUT $name (retried once): ${retried% } log=$logs/$name.log"
  # Likewise a sanitizer run that failed to attach to the device and was repeated
  # (run_compute_sanitizer.sh); ctest's LastTest.log holds the retry line.
  retried=$(awk '/^[0-9]+\/[0-9]+ Test: /{test=$3} /^SANITIZER ATTACH RETRY:/{print test}' "$last" 2>/dev/null |
    sort -u | tr '\n' ' ')
  if [ -n "$retried" ]; then
    echo "SANITIZER ATTACH RETRY $name (retried once): ${retried% } log=$logs/$name.LastTest.log"
  fi
}

descriptor_ctest() {
  local tree=$build/cugeo-geometry-cudf-descriptor
  local native=(uv run --group native-build)
  "${native[@]}" cmake -S backends/cudf -B "$tree" -DCUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY=ON \
    -DCUGEO_GEOMETRY_CUDF_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release -U CMAKE_MAKE_PROGRAM \
    -DPython3_EXECUTABLE="$(uv run python -c 'import sys; print(sys.executable)')" &&
    "${native[@]}" cmake --build "$tree" &&
    "${native[@]}" ctest --test-dir "$tree" --output-on-failure --test-output-size-passed "$junit_output_bytes" \
      --no-tests=error -L "$ctest_labels" --output-junit "$logs/descriptor-ctest.junit.xml"
}

cpu_lane() {
  # cugeo-geometry-cudf's ctests run this test binary through cargo; build it first so
  # they find it built instead of waiting on the build-directory lock.
  run_suite cpu build-native-parity timeout 1800 cargo test -p cugeo-geometry-execution --features cudf-request \
    --test cugeo_geometry_cudf_native_parity --locked --no-run
  run_suite cpu build-live-tests timeout 3600 uv run python tools/live_tests.py --build-only
  run_suite cpu cargo-fmt cargo fmt --all --check
  # The crate clippy.toml files are the configuration: CLIPPY_CONF_DIR would replace them, and caller
  # rustflags (RUSTFLAGS, a cargo config) could allow what they deny. Set, CARGO_ENCODED_RUSTFLAGS
  # overrides every other rustflags source.
  run_suite cpu cargo-clippy env -u CLIPPY_CONF_DIR CARGO_ENCODED_RUSTFLAGS= \
    cargo clippy --workspace --all-targets --locked -- -D warnings
  # cugeo-geometry-execution's postgis feature adds its server-free session tests.
  run_suite cpu cargo-test timeout 3600 cargo test --workspace --all-targets --locked --no-fail-fast \
    --features cugeo-geometry-execution/postgis --message-format=json-render-diagnostics
  # Every test of the default-feature build also runs in cargo-test; only the
  # build without default features adds coverage.
  run_suite cpu cargo-build-no-default timeout 3600 cargo test -p cugeo-geometry-execution --no-default-features --locked \
    --no-run
  run_suite cpu python-qualification timeout 3600 uv run --group test --group mutation --group native-build \
    python "$membership" unittest python-qualification "$logs"
  run_suite cpu python-documentation timeout 1800 uv run --group test \
    python "$membership" unittest python-documentation "$logs"
  run_suite cpu python-stage-oracle timeout 600 uv run python "$membership" unittest python-stage-oracle "$logs"
  run_suite cpu descriptor-ctest descriptor_ctest
  run_suite cpu tier2-references capped env SPATIALBENCH_DATA="$(dirname "$sf1")" timeout 9000 \
    uv run --no-project python "$run_py" ref --scale sf1 --out "$tier2_out" --refs "$tier2_refs" --ref-timeout 3600
}

raster_lane() {
  run_suite raster raster-host timeout 7200 bash "$root/tools/raster_host_suite.sh" "$build" "$logs"
}

gpu1_lane() {
  run_suite gpu1 raster-gpu timeout 7200 bash "$root/../cugeo-raster/tools/test-merge-gpu.sh" "$build" "$logs"
  run_suite gpu1 proj-gpu timeout 7200 bash "$root/../cugeo-proj/tools/test-merge-gpu.sh" "$build" "$logs"
  ctest_suite gpu1 ctest-cugeo-geometry-cuda "$build/cugeo-geometry-cuda-build" "${CTEST_JOBS:-4}"
  ctest_suite gpu1 ctest-cugeo-geometry-cudf-interop "$build/cugeo-geometry-cudf-interop-build" "${CTEST_JOBS:-4}"
  # The executables' run path names their direct libraries only; libglog loads
  # libgflags from the extracted prefix through this path.
  LD_LIBRARY_PATH="$build/cugeo-geometry-velox/deps/usr/lib/$(gcc -dumpmachine)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ctest_suite gpu1 ctest-cugeo-geometry-velox "$build/cugeo-geometry-velox/adapter-build" "${CTEST_JOBS:-4}"
}

# whole_device_phase: the selected whole-device suites, whose tests need the device to themselves
# (backends/cudf-interop/README.md, "Sanitizer checks"), one test at a time once every lane has ended.
whole_device_phase() {
  local name
  for name in "${whole_device_suites[@]}"; do
    ctest_suite whole-device "$name" "$build/${tree_of[$name]}" 1
  done
}

# Both release builds share Rust dependencies with every release executor.
# The parent records a failed build when its CPU lane ends without a result.
after_release_builds() {
  local name result
  for name in "${release_builds[@]}"; do
    listed "$name" "${expected[@]}" || continue
    if [ ! -s "$logs/status/$name" ]; then
      echo "waiting for selected release build $name"
    fi
    while [ ! -s "$logs/status/$name" ]; do
      sleep 0.1
    done
    result=$(cat "$logs/status/$name")
    if [ "$result" != PASS ]; then
      echo "FAIL prerequisite $name: $result"
      return 1
    fi
  done
  printf 'EXECUTOR START at %d s: selected release builds ready\n' "$SECONDS"
  "$@"
}

# python_api_wheels <dir> <limit s>: the cugeo-geometry and cugeo-proj wheels of this checkout in <dir>, built into
# CARGO_TARGET_DIR (else the checkout's target/) so a warm target directory makes the build incremental; prints the
# build's seconds.
python_api_wheels() {
  local wheels=$1 limit=$2 project started=$SECONDS
  rm -rf "$wheels"
  for project in "$root" "$root/../cugeo-proj"; do
    env UV_PYTHON="$build/env/bin/python" CARGO_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-$root/target}")" \
      timeout "$limit" uv build --wheel --out-dir "$wheels" "$project" || return 1
  done
  echo "python-api wheels built in $((SECONDS - started)) s into $wheels"
}

# python_suite <suite> <limit s>: the unittest suite, killed after <limit> seconds. python-api's tests get the
# directory of its wheels in CUGEO_TEST_WHEEL_DIR and the release cugeo-geometry-query their CLI tests run in CUGEO_GEOMETRY_QUERY; no
# other suite sees them.
python_suite() {
  local suite=$1 limit=$2 proj_mode wheels="" query=""
  proj_mode=$(sed -n 's/^CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=//p' "$build/cugeo-geometry-cudf-build/CMakeCache.txt")
  case $proj_mode in ON|OFF) ;; *) echo "$suite: missing cugeo-proj build configuration" >&2; return 1 ;; esac
  if [ "$suite" = python-api ]; then
    wheels=$build/python-api-wheels
    python_api_wheels "$wheels" "$limit" || return 1
    geometry_query_build python-api || return 1
    query=$geometry_query
  fi
  if [ -n "${CUGEO_CI_PROJ_PREFIX:-}" ]; then
    [ "$proj_mode" = ON ] || { echo "$suite: explicit qualification requires an ON native build" >&2; return 1; }
    env -u UV_NO_SYNC CUGEO_RUN_GPU_TESTS=1 CUGEO_TEST_CUGEO_PROJ=ON ${wheels:+"CUGEO_TEST_WHEEL_DIR=$wheels"} \
      ${query:+"CUGEO_GEOMETRY_QUERY=$query"} UV_PYTHON="$build/env/bin/python" \
      CUGEO_GEOMETRY_CUDF_LIBRARY="$build/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so" \
      timeout "$limit" uv run --isolated --locked --no-default-groups --group dev \
      python "$membership" unittest "$suite" "$logs"
    return
  fi
  # The env's libcurl needs the env's OpenSSL; a system interpreter's ssl module would map the system's first.
  env CUGEO_RUN_GPU_TESTS=1 CUGEO_TEST_CUGEO_PROJ="$proj_mode" ${wheels:+"CUGEO_TEST_WHEEL_DIR=$wheels"} \
    ${query:+"CUGEO_GEOMETRY_QUERY=$query"} UV_PYTHON="$build/env/bin/python" UV_PROJECT_ENVIRONMENT="$build/python-api-venv" \
    CUGEO_GEOMETRY_CUDF_LIBRARY="$build/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so" \
    CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO="$build/cugeo-geometry-cudf-build/cugeo_geometry_cudf_test_support.so" \
    timeout "$limit" uv run --group test python "$membership" unittest "$suite" "$logs"
}

gpu2_lane() {
  ctest_suite gpu2 ctest-cugeo-geometry-cudf "$build/cugeo-geometry-cudf-build" "${CTEST_JOBS:-8}"
  run_suite gpu2 live-tests after_release_builds capped timeout 14400 uv run python tools/live_tests.py \
    --build-dir "$build" --sf1 "$sf1" --log-dir "$logs/live" --refs "$tier2_refs" --memory-max "$SBR_MEM_MAX"
  run_suite gpu2 python-api python_suite python-api 1800
  run_suite gpu2 python-workflows python_suite python-workflows 1200
  run_suite gpu2 tier2-run after_release_builds tier2_run
  run_suite gpu2 tier2-generic after_release_builds tier2_run --route generic
}

# geometry_query_build <suite>: builds the release cugeo-geometry-query once per gate run and sets geometry_query to its path. python-api and
# tier2 run in one lane, so whichever runs first builds it and the other reuses it; it must run in the lane's shell,
# not a command substitution. A failed build fails every later caller without a second build. The Cargo log is
# $logs/<suite>-cargo.jsonl, named for the suite that builds: the groups of a split gate run each write their own
# log, and the merge of their logs refuses a name two groups wrote.
geometry_query_build() {
  if [ -z "${geometry_query_built:-}" ]; then
    geometry_query_built=failed
    local started=$SECONDS log=$logs/$1-cargo.jsonl
    cargo build --release --locked -p cugeo-geometry-execution --features cudf-request,postgis --bin cugeo-geometry-query \
      --message-format=json-render-diagnostics >"$log" || return 1
    geometry_query=$(uv run python tools/cargo_artifacts.py executable "$log" cugeo-geometry-query bin) || return 1
    geometry_query_built=passed
    echo "cugeo-geometry-query built in $((SECONDS - started)) s: $geometry_query"
  fi
  [ "$geometry_query_built" = passed ]
}

tier2_run() {
  geometry_query_build tier2 || return 1
  capped env SPATIALBENCH_DATA="$(dirname "$sf1")" CUGEO_GEOMETRY_QUERY="$geometry_query" \
    CUGEO_GEOMETRY_CUDF_LIBRARY="$build/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so" \
    timeout 14400 uv run --no-project python "$run_py" run "$@" --scale sf1 --out "$tier2_out" \
    --refs "$tier2_refs" --no-ref
}

tier2_grade() {
  local rc=0
  capped env SPATIALBENCH_DATA="$(dirname "$sf1")" uv run --no-project python "$run_py" compare --scale sf1 --out "$tier2_out" \
    --refs "$tier2_refs" || rc=1
  capped env SPATIALBENCH_DATA="$(dirname "$sf1")" uv run --no-project python "$run_py" report --out "$tier2_out" \
    --scale sf1 --gate --differential || rc=1
  return "$rc"
}

# stopped_before_lanes: whether rust-toolchain or test-membership-preflight, when selected, failed; sets passed and
# stopped.
stopped_before_lanes() {
  local name
  stopped=() passed=0
  for name in rust-toolchain test-membership-preflight; do
    listed "$name" "${expected[@]}" || continue
    if [ "$(cat "$logs/status/$name")" = PASS ]; then
      passed=$((passed + 1))
    else
      stopped+=("$name")
    fi
  done
  [ ${#stopped[@]} -gt 0 ]
}

if [ "$phase" = admit ]; then
  (cd "$caller_dir" && CUGEO_GATE_LANES=$logs CUGEO_GATE_CLOCK=$((EPOCHSECONDS - SECONDS)) \
    exec "$root/tools/gpu_run" "${admission[@]}" -- bash "$script" "${arguments[@]}")
  failed=$?
  case $failed in
    0 | 1) ;;
    *) exit "$failed" ;;
  esac
  ! stopped_before_lanes || exit 1
else
  run_suite pre rust-toolchain uv run --project "$root" --no-sync python tools/rust_toolchain.py
  run_suite pre test-membership-preflight uv run python "$membership" preflight "${leave[@]}" "$build"
  if stopped_before_lanes; then
    echo "gate: stopped before the lanes: ${stopped[*]} failed"
    echo "logs: $logs"
    echo "gate: pass=$passed skip=0 fail=${#stopped[@]} lanes=not-started"
    exit 1
  fi
  cpu_lane &
  cpu=$!
  raster_lane &
  raster=$!
  gpu1_lane &
  gpu1=$!
  gpu2_lane &
  gpu2=$!
  failed=0
  for lane in cpu raster gpu1 gpu2; do
    wait "${!lane}"
    rc=$?
    [ "$rc" -eq 0 ] || { echo "FAIL lane $lane exited rc=$rc"; failed=1; }
    if [ "$lane" = cpu ]; then
      for name in "${release_builds[@]}"; do
        listed "$name" "${expected[@]}" || continue
        if [ ! -s "$logs/status/$name" ]; then
          record "$name" cpu "$SECONDS" FAIL "FAIL $name: no result (CPU lane exited rc=$rc)"
        fi
      done
    fi
  done
  [ "$phase" != lanes ] || exit "$failed"
fi
whole_device_phase
rc=$?
[ "$rc" -eq 0 ] || { echo "FAIL phase whole-device exited rc=$rc"; failed=1; }
run_suite post tier2 tier2_grade
run_suite post test-membership uv run python "$membership" check --tier "$tier" "${scope[@]}" "${leave[@]}" "$build" "$logs"
echo "logs: $logs"
pass=0 skip=0 fail=0
for name in "${expected[@]}"; do
  case $(cat "$logs/status/$name" 2>/dev/null) in
    PASS) pass=$((pass + 1)) ;;
    SKIP) skip=$((skip + 1)); echo "FAIL gate: required suite $name skipped" ;;
    FAIL) fail=$((fail + 1)) ;;
    *) fail=$((fail + 1)); echo "FAIL $name: no result (its lane ended before it recorded one)" ;;
  esac
done
for path in "$logs"/status/*; do
  [ -e "$path" ] || continue
  name=$(basename "$path")
  listed "$name" "${expected[@]}" ||
    { fail=$((fail + 1)); echo "FAIL $name: recorded but not in the expected suite list"; }
done
echo "gate: pass=$pass skip=$skip fail=$fail lanes=$([ "$failed" -eq 0 ] && echo ok || echo failed)"
[ "$failed" -eq 0 ] && [ "$skip" -eq 0 ] && [ "$fail" -eq 0 ] || exit 1
