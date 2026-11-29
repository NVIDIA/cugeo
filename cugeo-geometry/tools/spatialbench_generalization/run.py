#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpatialBench generalization probe runner (diagnosis harness, stdlib only).

Each case lives in cases/<family>/<case_id>/ with query.sql, case.toml and an
optional ref.sql (reference-engine dialect override). The case.toml format, including the
[admission] ratchet and the [compare] oracle-comparison table, is documented in cases/README.md.

Commands (run with `uv run --no-project python tools/spatialbench_generalization/run.py ...`):
  list   [--cases GLOB ...]
  run    --scale sf1 --out DIR [--route default|generic] [--refs DIR] [--cases GLOB ...] [--timeout S]
         [--ref-timeout S] [--no-ref] [--rerun] [--tier T]
  ref    --scale sf1 --out DIR [--refs DIR] [--cases GLOB ...]   (references only, no GPU)
  compare --scale sf1 --out DIR [--refs DIR] [--cases GLOB ...]   (re-grade every finished run of both routes against the cached
         references)
  report --out DIR [--scale sf1 ...] [--cases GLOB ...] [--gate] [--differential [--update-pins]] [--tier T]
         -> DIR/results.tsv (one row per case per scale) and, with --differential, DIR/differential.tsv; with
         --gate, exit 1 when a case is wrong, crashed, hung, was not run, lacks the reference its case declares, or
         its admission differs from the recorded [admission] (a new or moved refusal, or a new admission); with
         --cases it grades the selected cases only and also exits 1 when, at a reported scale with a reference
         source (REFERENCE_SCALES), none was compared against a reference, and prints each case at any other
         scale as not compared; with --differential
         also when the forced-generic differential fails (see cases/README.md)
         report also prints a `WARN` line, which never changes the gate, for each finished run whose device peak
         exceeds HEADROOM_PERCENT of the device memory limit it ran under, and for each that took an out-of-memory
         retry (OOM_RETRY_STAGES), read from its cugeo-geometry-query profile
  differential --scale sf0.1 sf1 --out DIR [--refs DIR] [--cases GLOB ...] [--update-pins]   (run, then report
         --gate --differential, over the differential subjects only)

run: for each case, runs cugeo-geometry-query under tools/gpu_run (one slot of device 0), `timeout <S>` and a host-memory cap of MEM_MAX, 48G by default (tools/memory_cap.py), keeps stdout/stderr under
DIR/runs/<scale>/, computes (or loads cached) reference answers under REFS/<scale>/ (REFS = --refs, default
DIR/refs) through the sedona-spatialbench uv environment (SedonaDB first, DuckDB spatial as fallback / for ARRAY_AGG), compares with
verify_results.py semantics (columns by position; ints/strings/timestamps exact; floats rtol 1e-6
atol 1e-9; durations atol 1 ms; at a LIMIT cap, a different choice among rows tied on the ORDER BY keys is
tolerated once the reference query under a larger LIMIT shows our rows are tied rows; see BoundaryTie) and
writes DIR/runs/<scale>/<case>.meta.json. Existing run outputs are never overwritten: without
--rerun a finished case is skipped, with --rerun a new attempt suffix is used.
A run a signal killed is recorded with it: as an OOM kill of the cap only when its cgroup's memory.events count the
limit reached over the run, as an OOM kill from outside the cap when they count only an OOM kill, else with its cause
unknown. When no cap can hold a run (neither a container capped at MEM_MAX nor systemd-run, or a scope systemd-run
fails to create before the engine starts), run exits 70 naming the refusal class, the cause and the case, after
recording no further case.
run --route generic runs `--force-generic` with CUGEO_GEOMETRY_CUDF_STRATEGIES=default (every stage runs DEFAULT) into
DIR/generic/runs/<scale>/, graded the same way, for each differential subject whose latest default run under DIR
selected a fused implementation or a strategy other than DEFAULT and whose generic route's tier
(`[run] generic_tier`, tools/tiers.py) the run's tier (--tier, default $CUGEO_TEST_TIER) includes.
The default route passes a case's `[run] device_memory_limit` for the scale as `--device-memory-limit`, and its
`[run] device_reserve` (a SIZE or "limit") as `--device-reserve`, unless --sx-arg gives that option.

Environment: SEDONA_SPATIALBENCH, a sedona-spatialbench checkout with its uv environment (references, the SF100
oracle); SPATIALBENCH_DATA, the SpatialBench v0.1.0 Parquet root (default $SEDONA_SPATIALBENCH/spatialbench-data/v0.1.0).
A command that needs one exits nonzero naming it when it is unset; `list` needs neither.

bench --scale S... --out DIR --refs DIR --host NAME --commit SHA --cache-drop CMD --power JSON --timeout S=SECONDS...
       [--cases CASE...] [--route default|generic] [--rounds N] [--quiet-wait SECONDS] and the build's identity
       (--build-type, --cuda-architectures, --cxx, --nvcc, --package-record): the cold benchmark of the canonical
       queries q1 to q12 (cmd_bench), or of any case of the case table, on the default route or, with --route
       generic, with --force-generic (one route per DIR). Only the twelve canonical queries on the default route
       at all four scales and three rounds are the canonical benchmark; any other run records that it is not.
       Each timed and profiled run is a fresh cugeo-geometry-query process with fresh JIT cache directories, in a
       tools/gpu_run --exclusive --quiet window that runs the cache drop right before it; a run the quiet guard
       ends (exit 86) is kept as invalid. It refuses, writing DIR/REFUSED and no summary, unless before every run the
       checkout is the clean commit and each configured power field is measurable and as configured (check_run);
       unless, first, no process holds the GPU and the cache-drop helper is readable and its drop exits 0
       (preflight); unless its manifest matches MANIFEST_SCHEMA; unless the quiet-before condition holds before
       round 1 (quiet_before); and when /proc/diskstats has no reads of the data's device.
       Timed runs never set CUGEO_GEOMETRY_CUDF_QUERY_PROFILE; after a scale's rounds, one profiled run per query does.
bench-report --out DIR [--reproduce CMD]: results.tsv, attribution.tsv, summary.tsv and README.md of a bench run
       that `compare` graded (cmd_bench_report), reading its records relative to DIR; exits 1 when a run is wrong,
       crashed, hung, rejected, invalid, uncompared at a reference scale or missing, and BENCH_REFUSED for a run that
       refused, an incomplete manifest or a profile stage PROFILE_SPANS does not name.

Engine bootstrap: CUGEO_GEOMETRY_CUDF_LIBRARY from the environment, or --bin-dir DIR holding cugeo-geometry-query and
libcugeo_geometry_cudf.so. CUGEO_GEOMETRY_QUERY overrides the binary path.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import fnmatch
import functools
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
import memory_cap  # noqa: E402
import tiers  # noqa: E402
from spatialbench_generalization.profile import read_profile  # noqa: E402
from spatialbench_generalization import reference_defects as defects  # noqa: E402
CASES = HERE / "cases"
SEDONA = Path(os.environ["SEDONA_SPATIALBENCH"]) if os.environ.get("SEDONA_SPATIALBENCH") else None
DATA = Path(os.environ["SPATIALBENCH_DATA"]) if os.environ.get("SPATIALBENCH_DATA") else None
SEDONA_ENV = HERE / "sedona-env"  # the reference environment's declaration: uv.lock, pyproject.toml
DATASET = "v0.1.0"  # the SpatialBench dataset revision the reference cache assumes SPATIALBENCH_DATA holds
GPU_RUN = REPO / "tools/gpu_run"
# Every reference-engine and cugeo-geometry-query process runs in a host-memory cap without swap of MEM_MAX (48G unless
# SBR_MEM_MAX sets another), held by the container the process runs in or by a fresh systemd scope (tools/memory_cap.py
# owner); a run never raises the cap. A run a signal ended is named for the cap (oom@<MEM_MAX>) only when its cgroup
# counted an `oom` event over the run (the limit was reached), an OOM kill from outside the cap when it counted only
# `oom_kill`, and else its cause is unknown. A cap that cannot hold a run (none available, or a scope systemd cannot
# create) raises ScopeFailure: the grade stops with INFRASTRUCTURE_EXIT and records no further case.
MEM_MAX = os.environ.get("SBR_MEM_MAX", "48G")
CGROUP_ROOT = memory_cap.CGROUP_ROOT
PROC_CGROUP = memory_cap.PROC_CGROUP
OOM_SCORE_FILE = memory_cap.OOM_SCORE_FILE
KILL_AFTER = 30  # seconds `timeout` waits after its TERM before it kills the run
# A guarded run's command under `gpu_run --exclusive --quiet`: runs the cache drop (a JSON argv, at most
# CACHE_DROP_SECONDS), writes its status and output, and on success /proc/meminfo and /proc/diskstats read right
# after it, to `prepared` (atomically); exits GUARD_DROP_FAILED when the drop failed, else writes the CLOCK_MONOTONIC
# time to `started` and execs the run in its own process, so the run stays a descendant of gpu_run.
GUARDED_RUN = r"""
import json, os, subprocess, sys, time
prepared, started, drop, limit, proc, failed, *command = sys.argv[1:]
record = {"drop": json.loads(drop)}
try:
    done = subprocess.run(record["drop"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          timeout=float(limit))
    record |= {"status": done.returncode, "output": (done.stdout + done.stderr)[-4000:]}
except (OSError, subprocess.TimeoutExpired) as error:
    record |= {"status": None, "output": str(error)}
if record["status"] == 0:
    for name in ("meminfo", "diskstats"):
        with open(os.path.join(proc, name)) as stream:
            record[name] = stream.read()
with open(prepared + ".part", "w") as out:
    json.dump(record, out)
os.replace(prepared + ".part", prepared)
if record["status"] != 0:
    sys.exit(int(failed))
with open(started, "w") as out:
    out.write(repr(time.monotonic()))
os.execvp(command[0], command)
"""
GUARD_DROP_FAILED = 3  # GUARDED_RUN's status when the cache drop failed; `prepared` holds why
QUIET_EXIT = 86  # gpu_run's status when its quiet guard saw another GPU process and ended the run
CACHE_DROP_SECONDS = 600
QUIET_ALLOWANCE = 600  # seconds of a guarded window allowed for gpu_run's wait for an idle GPU
JIT_CACHES = ("CUDA_CACHE_PATH", "LIBCUDF_KERNEL_CACHE_PATH")  # each a fresh empty directory per guarded run


class Guard(NamedTuple):
    """How run_engine guards a run: the cache-drop argv run in the window right before it, and the directory whose
    `proc/` the window reads (ROOTFS)."""
    drop: list[str]
    rootfs: Path


def guard_cap(timeout: int) -> int:
    """The exclusive window's cap for a run limited to `timeout` seconds: at least the timeout plus the cache drop
    and kill grace, with QUIET_ALLOWANCE for gpu_run's wait for an idle GPU. A quiet wait longer than
    QUIET_ALLOWANCE can end the run as invalid."""
    return QUIET_ALLOWANCE + CACHE_DROP_SECONDS + timeout + KILL_AFTER


INFRASTRUCTURE_EXIT = 70  # run.py's exit status when the host failed, not a case
# Each reference-engine run spills into a fresh subdirectory of SBR_SPILL_DIR (the system temp directory when
# unset), capped at SBR_SPILL_MAX, and the subdirectory is removed when the engine exits.
SPILL_DIR = os.environ.get("SBR_SPILL_DIR")
SPILL_MAX = os.environ.get("SBR_SPILL_MAX", "200G")
RESOURCE_EXIT = 90  # REF_WORKER's exit status for duckdb.OutOfMemoryException
MESSAGE_CHARS = 120  # one stderr reason line is kept to this length in a reference failure's detail
SPILL_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
# Canonical Q1-Q12 (and same-as-parent rewrites of them) at SF100 use the retained independent oracle
# instead of a recompute.
SF100_ORACLE = "benchmark-results/sf100-independent-oracle-2026-08-17/oracle"  # under the sedona-spatialbench checkout
# TPM scale policy: CPU references only at SF1/SF10 (SF10 exercises multi-chunk paths); above that only the
# retained canonical oracle grades correctness, and SF100 is for timing and rejection classification.
REF_SCALES = ("sf0.1", "sf1", "sf10")
ORACLE_SCALE = "sf100"
# Every scale with a reference source; above them a run is timing-only and is never reported as compared.
REFERENCE_SCALES = (*REF_SCALES, ORACLE_SCALE)
SLOW_RATIO, FALLBACK_RATIO = 1.5, 5.0  # e2e vs parent canonical at the same scale: finding / likely fallback
HEADROOM_PERCENT = 90  # a case whose device peak exceeds this share of its device memory limit is warned about
OOM_RETRY_STAGES = ("reclaim_retry", "partition_fallback", "partner_stream_fallback")  # profile events: a rerun after
# the device ran out of memory
# Profile counters that increment only after a device memory refusal or capacity failure. A capacity retry also
# counts a non-memory CUGEO_GEOMETRY_CUDA_CAPACITY. Counters of planned work (`splits`, `spatial_join_classify_splits`, which cut
# to the device headroom or a page budget before any failure) are not retries and stay out.
OOM_RETRY_COUNTERS = (
    "refused_batches", "input_reclaims", "point_metric_capacity_retries", "knn_join_capacity_retries",
    "room_retries", "group_splits", "area_splits")
NOISE_SCALES = ("sf0.1", "sf1")  # ~400 ms fixed process cost dominates; ratios reported, not classified
TABLES = ("trip", "zone", "building", "customer", "driver", "vehicle")
RESULT_COLUMNS = (
    "case_id", "family", "parent", "class", "scale", "outcome", "layer", "e2e_ms", "wall_ms",
    "parent_e2e_ms", "parent_ratio", "runs", "rows", "ref_rows", "ref_engine", "ref_ms", "detail",
)
RTOL, ATOL, DURATION_ATOL = 1e-6, 1e-9, 1e-3


def spill_caps(text: str | None = None) -> dict[str, str]:
    """The spill cap `text` (default `SPILL_MAX`) as each reference engine's spelling, by engine name; exits naming
    SBR_SPILL_MAX unless it is a positive integer and one unit of K, M or G (powers of 1024) below 1 EiB, the one
    spelling both engines take as the same byte count; each accepts other spellings as other values (negative,
    zero, fractional, saturated)."""
    text = SPILL_MAX if text is None else text
    match = re.fullmatch(r"([1-9][0-9]*)([KMG])", text)
    if match is None or int(match[1]) * SPILL_UNITS[match[2]] >= 1 << 60:
        sys.exit(f"SBR_SPILL_MAX={text!r} is not a spill cap: use a positive integer and one unit of K, M or G "
                 "(powers of 1024) below 1 EiB, for example 200G")
    return {"duckdb": f"{match[1]}{match[2]}iB", "sedonadb": text}


def sedona() -> Path:
    """The sedona-spatialbench checkout, `$SEDONA_SPATIALBENCH`; exits when it is unset."""
    if SEDONA is None:
        sys.exit("SEDONA_SPATIALBENCH is not set: point it at a sedona-spatialbench checkout "
                 "(https://github.com/apache/sedona-spatialbench) with its uv environment")
    return SEDONA


def data_root() -> Path:
    """The SpatialBench `DATASET` Parquet root, `$SPATIALBENCH_DATA`, else
    `$SEDONA_SPATIALBENCH/spatialbench-data/<DATASET>`; exits when neither variable is set."""
    if DATA is not None:
        return DATA
    if SEDONA is None:
        sys.exit(f"SPATIALBENCH_DATA is not set: point it at the SpatialBench {DATASET} Parquet directory "
                 f"(sf{{scale}}/{{table}}/*.parquet), or set SEDONA_SPATIALBENCH to a checkout that holds "
                 f"spatialbench-data/{DATASET}")
    return SEDONA / "spatialbench-data" / DATASET


# ----------------------------------------------------------------------------- cases
def load_cases(patterns: list[str] | None) -> list[dict]:
    """Every case under CASES, or those whose id or family/id matches a glob of `patterns`; exits when none
    does, so no command grades an empty set."""
    cases = []
    for toml_path in sorted(CASES.glob("*/*/case.toml")):
        d = toml_path.parent
        meta = tomllib.loads(toml_path.read_text())
        cmp = meta.get("compare", {})
        order = {"ordered": True, "bag": False}[cmp["order"]] if "order" in cmp else meta.get("ordered")
        case = {
            "id": d.name, "family": d.parent.name, "dir": d, "sql": (d / "query.sql").read_text(),
            "parent": meta.get("parent", "none"), "class": meta.get("class", "?"),
            "expect": meta.get("expect", "reference"), "why": meta.get("why", ""),
            "ref_engine": cmp.get("oracle", meta.get("ref_engine")), "ordered": order,
            "ties": cmp.get("ties"), "tables": meta.get("tables"),
            "exact": cmp.get("values", "float") == "exact", "rtol": cmp.get("rtol", RTOL),
            "atol": cmp.get("atol", ATOL), "columns": cmp.get("columns"),
            "tie_columns": cmp.get("tie_columns"), "tie_atol": cmp.get("tie_atol", 0.0),
            "pg_types": cmp.get("pg_types"), "buffer": cmp.get("buffer"),
            "reference_defect": cmp.get("reference_defect"),
            "skip": meta.get("run", {}).get("skip", {}),
            "generic_tier": tiers.checked(meta.get("run", {}).get("generic_tier", "merge")),
            "generic_timeout": meta.get("run", {}).get("generic_timeout"),
            "device_memory_limit": meta.get("run", {}).get("device_memory_limit", {}),
            "device_reserve": meta.get("run", {}).get("device_reserve", {}),
            "admission": admission_label(meta.get("admission")),
        }
        if "reference_defect" in cmp:
            try:
                defects.relative(REPO.parent, cmp["reference_defect"])
            except defects.Invalid as error:
                sys.exit(f"{toml_path}: [compare] reference_defect: {error}")
        check_device_memory_limit(toml_path, case["device_memory_limit"])
        check_device_reserve(toml_path, case["device_reserve"])
        ref_sql = d / "ref.sql"
        case["ref_sql"] = ref_sql.read_text() if ref_sql.exists() else case["sql"]
        if case["ref_engine"] is None:  # SedonaDB is the fast spatial-join oracle; DuckDB has ARRAY_AGG collect
            case["ref_engine"] = "duckdb,sedonadb" if re.search(r"\bARRAY_AGG\b", case["ref_sql"], re.I) else "sedonadb,duckdb"
        if case["tables"] is None:
            found = {t for t in TABLES if re.search(rf"\b{t}\b", strip_comments(case["sql"]), re.I)}
            case["tables"] = {t: t for t in sorted(found)}
        if case["ordered"] is None:
            case["ordered"] = bool(re.search(r"\border\s+by\b", strip_comments(case["sql"]), re.I))
        if case["ties"] is None:
            case["ties"] = "final-row" if case["ordered"] and limit_cap(case["sql"]) else "none"
        buffer = case["buffer"]
        if buffer is not None and not (
                isinstance(buffer, dict) and sorted(buffer) == ["column", "distance", "input"]
                and isinstance(buffer["column"], str) and isinstance(buffer["input"], str)
                and buffer["column"] != buffer["input"]
                and type(buffer["distance"]) in (int, float) and math.isfinite(buffer["distance"])
                and case["ties"] == "none"):
            sys.exit(f"{toml_path}: [compare] buffer = {{ column, distance, input }} names the Buffer's WKB column, "
                     f"its finite distance and another column, the input geometry, under ties = \"none\"")
        timeout = case["generic_timeout"]
        if timeout is not None and (type(timeout) is not int or timeout <= 0):
            sys.exit(f"{toml_path}: [run] generic_timeout must be a positive number of seconds, not {timeout!r}")
        if case["ref_engine"] == "none" and (case["parent"] in MUST_FUSE or case["id"] in CANONICAL_FUSED):
            sys.exit(f"{toml_path}: a case that must select a fused implementation needs a reference oracle "
                     f"(oracle = \"none\"): its forced-generic route is graded against the reference")
        if patterns and not any(fnmatch.fnmatch(case["id"], p) or fnmatch.fnmatch(f"{case['family']}/{case['id']}", p)
                                for p in patterns):
            continue
        cases.append(case)
    ids = [c["id"] for c in cases]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"duplicate case ids: {sorted(dup)}")
    if not cases:
        sys.exit(f"no case under {CASES} matches {patterns}" if patterns else f"no case under {CASES}")
    return cases


SCALES = ("sf0.1", "sf1", "sf10", "sf100", "sf1000")
LIMIT_OPTION = "--device-memory-limit"
LIMIT_SIZE = re.compile(r"([1-9][0-9]*)([KMGT])(?:iB)?")  # cugeo-geometry-query's SIZE spelling
LIMIT_FLOOR = 1 << 30  # cugeo-geometry-query refuses a smaller limit


def check_device_memory_limit(toml_path: Path, limits) -> None:
    """Exits unless `limits`, a case's [run] device_memory_limit, maps scales to cugeo-geometry-query SIZE strings of at
    least 1 GiB."""
    if not isinstance(limits, dict):
        sys.exit(f"{toml_path}: [run] device_memory_limit must be a table of scale = \"SIZE\", not {limits!r}")
    for scale, size in limits.items():
        match = LIMIT_SIZE.fullmatch(size) if isinstance(size, str) else None
        if scale not in SCALES or match is None or int(match[1]) << (10 * " KMGT".index(match[2])) < LIMIT_FLOOR:
            sys.exit(f"{toml_path}: [run] device_memory_limit {scale} = {size!r} must name a scale of {SCALES} "
                     f"and a size of at least 1 GiB (K, M, G, T, KiB, MiB, GiB or TiB)")


RESERVE_OPTION = "--device-reserve"


def check_device_reserve(toml_path: Path, reserves) -> None:
    """Exits unless `reserves`, a case's [run] device_reserve, maps scales to cugeo-geometry-query SIZE strings or "limit"."""
    if not isinstance(reserves, dict):
        sys.exit(f"{toml_path}: [run] device_reserve must be a table of scale = \"SIZE\" or \"limit\", "
                 f"not {reserves!r}")
    for scale, size in reserves.items():
        if scale not in SCALES or not (size == "limit" or isinstance(size, str) and LIMIT_SIZE.fullmatch(size)):
            sys.exit(f"{toml_path}: [run] device_reserve {scale} = {size!r} must name a scale of {SCALES} "
                     f"and a nonzero size (K, M, G, T, KiB, MiB, GiB or TiB) or \"limit\"")


def with_case_option(option: str, value: str | None, sx_args: list[str]) -> list[str]:
    """`sx_args` plus `option value` when `value` is set; an `option` the caller passed itself wins."""
    if value is None or any(arg == option or arg.startswith(f"{option}=") for arg in sx_args):
        return sx_args
    return [*sx_args, option, value]


def with_case_options(case: dict, scale: str, sx_args: list[str]) -> list[str]:
    """`sx_args` plus the case's `--device-memory-limit` and `--device-reserve` at `scale`; an option the caller
    passed itself wins."""
    sx_args = with_case_option(LIMIT_OPTION, case["device_memory_limit"].get(scale), sx_args)
    return with_case_option(RESERVE_OPTION, case["device_reserve"].get(scale), sx_args)


def admission_label(admission: dict | None) -> str:
    """Recorded [admission] as the label observed_admission() produces ("" when unrecorded)."""
    if not admission:
        return ""
    return "admit" if admission["outcome"] == "admit" else f"reject@{admission['layer']}"


def strip_comments(sql: str) -> str:
    return re.sub(r"--[^\n]*", "", sql)


def limit_cap(sql: str) -> int | None:
    m = re.findall(r"\blimit\s+(\d+)\s*;?\s*$", strip_comments(sql).strip(), re.I)
    return int(m[-1]) if m else None


def with_limit(sql: str, n: int) -> str | None:
    """`sql` with its trailing LIMIT replaced by `n`, or None when it has no trailing LIMIT."""
    body = strip_comments(sql).strip()
    m = re.search(r"\blimit\s+\d+\s*;?\s*$", body, re.I)
    return None if m is None else f"{body[:m.start()]}LIMIT {n}\n"


def top_level_spans(sql: str, pattern: str) -> list[tuple[int, int]]:
    """Spans of `pattern` matches outside parentheses and quotes."""
    depth, quote, outside = 0, None, []
    for i, ch in enumerate(sql):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        outside.append(depth == 0 and quote is None and ch not in "'\"")
    return [m.span() for m in re.finditer(pattern, sql, re.I) if outside[m.start()]]


def split_top_level(text: str) -> list[str]:
    cuts = [s for s, _ in top_level_spans(text, ",")]
    return [p.strip() for p in (text[a + (a > 0):b] for a, b in zip([0] + cuts, cuts + [len(text)])) if p.strip()]


def normalized(expr: str) -> str:
    return re.sub(r"\s+", " ", expr).strip().lower()


SQL_WORDS = {"and", "or", "not", "is", "null", "true", "false", "end", "in", "like", "between", "then", "else",
             "when", "over", "filter", "within", "asc", "desc", "collate", "escape", "from"}


def order_by_keys(sql: str) -> list[int | None] | None:
    """Output column position of each key of the final top-level ORDER BY of a LIMIT-capped query.

    A key maps by ordinal, by output alias, by the text of a select-list expression, or (for a column
    reference) by the column it names; a key that maps to no output column is None (its value is not
    in the result, so a tie on it cannot be checked). None when the statement has no top-level ORDER BY
    followed by a trailing LIMIT."""
    body = strip_comments(sql).strip().rstrip(";")
    limits = top_level_spans(body, r"\blimit\s+\d+\s*$")
    orders = top_level_spans(body, r"\border\s+by\b")
    if not limits or not orders or orders[-1][0] > limits[-1][0]:
        return None
    selects = [s for s in top_level_spans(body, r"\bselect\b") if s[0] < orders[-1][0]]
    if not selects:
        return None
    # A set operation's output columns are named by its first branch, and its ORDER BY names only those.
    set_op = any(selects[0][0] < s < orders[-1][0]
                 for s, _ in top_level_spans(body, r"\b(union|intersect|except)\b"))
    sel_end = selects[0 if set_op else -1][1]
    froms = [s for s, _ in top_level_spans(body, r"\bfrom\b") if sel_end < s < orders[-1][0]]
    items = []  # (expression, output name) per select item; None when a star hides the positions
    for item in split_top_level(re.sub(r"^\s*(distinct|all)\b", "", body[sel_end:froms[0] if froms else orders[-1][0]],
                                       flags=re.I)):
        if item.endswith("*"):
            items = None
            break
        # An alias follows AS, or (without AS) a column reference or a parenthesized expression; "x IS NULL"
        # or "CASE ... END" end in a keyword, not an alias.
        m = re.fullmatch(r"(.*?)\s+as\s+(\"?[A-Za-z_]\w*\"?)", item, re.I | re.S)
        if m is None:
            m = re.fullmatch(r"([\w.\"]+|.*\))\s+(\"?[A-Za-z_]\w*\"?)", item, re.S)
            if m and (m.group(2).lower() in SQL_WORDS or item.lower().startswith("case")):
                m = None
        expr, alias = (m.group(1), m.group(2).strip('"')) if m else (item, None)
        name = alias or re.sub(r'^.*\.', "", expr).strip('"')
        items.append((normalized(expr), name.lower()))
    keys = []
    for key in split_top_level(body[orders[-1][1]:limits[-1][0]]):
        key = re.sub(r"\s+nulls\s+(first|last)\s*$", "", key, flags=re.I)
        key = normalized(re.sub(r"\s+(asc|desc)\s*$", "", key, flags=re.I))
        if re.fullmatch(r"\d+", key):
            keys.append(int(key) - 1 if items is None or 0 < int(key) <= len(items) else None)
            continue
        found = None
        if items is not None:
            by_alias = [i for i, (_, name) in enumerate(items) if name == key.strip('"')]
            by_expr = [i for i, (expr, _) in enumerate(items) if expr == key]
            def same_column(expr: str) -> bool:  # qualified on both sides: the qualifiers must agree too
                if not re.fullmatch(r'[\w."]+', key) or not re.fullmatch(r'[\w."]+', expr):
                    return False
                if "." in key and "." in expr:
                    return key.replace('"', "") == expr.replace('"', "")
                return re.sub(r'^.*\.', "", key).strip('"') == re.sub(r'^.*\.', "", expr).strip('"')
            by_column = [i for i, (expr, _) in enumerate(items) if same_column(expr)]
            for hits in ((by_alias,) if set_op else (by_alias, by_expr, by_column)):
                if len(hits) == 1:
                    found = hits[0]
                    break
        keys.append(found)
    return keys


# ----------------------------------------------------------------------------- engine
def engine_env(bin_dir: str | None, profile: bool = True) -> tuple[str, dict]:
    """cugeo-geometry-query's path and environment: this process's environment with the engine library and, with `profile`,
    CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1."""
    env = dict(os.environ)
    if bin_dir:
        b = Path(bin_dir).resolve()
        env["CUGEO_GEOMETRY_CUDF_LIBRARY"] = str(b / "libcugeo_geometry_cudf.so")
        env["LD_LIBRARY_PATH"] = f"{b}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        env.setdefault("CUGEO_GEOMETRY_QUERY", str(b / "cugeo-geometry-query"))
    if profile:
        env["CUGEO_GEOMETRY_CUDF_QUERY_PROFILE"] = "1"
    if not env.get("CUGEO_GEOMETRY_CUDF_LIBRARY"):
        sys.exit("CUGEO_GEOMETRY_CUDF_LIBRARY not set (use --bin-dir or export it)")
    sx = env.get("CUGEO_GEOMETRY_QUERY") or str(REPO / "target/release/cugeo-geometry-query")
    return sx, env


FAILURE_RECORD_FORMAT = 2
KIND_EXIT_STATUS = {"usage": 2, "input": 3, "bootstrap": 4, "query": 5, "output": 6}
# Each documented field and the types its value may take; a reader ignores other keys.
RECORD_FIELDS = {
    "query_error": (int,), "kind": (str,), "stage": (str, type(None)), "layer": (str, type(None)),
    "refusal_class": (str, type(None)), "native_status": (int, type(None)),
    "native_status_name": (str, type(None)), "sql_code": (str, type(None)),
    "sqlstate": (str, type(None)), "device_memory_exhausted": (bool,), "host_memory_exhausted": (bool,),
    "deciding_origin": (str, type(None)), "deciding_code": (str, type(None)),
    "deciding_subject": (dict, type(None)), "deciding_source": (dict, type(None)),
    "deciding_payload": (dict, type(None)), "message": (str,),
}


# The documented values of the record's enumerated fields (README "Run SQL from local files"); the
# refusal classes, native statuses and SQL codes come from status_classes().
STAGES = ("sql_compilation", "dataframe_compilation", "source_binding", "physical_lowering", "program_description", "context_creation",
          "program_compilation", "input_load", "input_admission", "execution", "host_export")
LAYERS = ("frontend", "planner", "native")
SQLSTATE = re.compile(r"[0-9A-Z]{5}")


@functools.cache
def status_classes() -> dict:
    """The refusal-class and status tables that the record's refusal class, SQLSTATE and exhaustion
    come from (crates/execution/contracts/refusal-classes.toml,
    backends/cudf/contracts/status-classes.toml), with the status values of the headers, as
    tools/abi_mirrors.py renders them."""
    import abi_mirrors
    return abi_mirrors.status_tables()


def refusal_classes() -> tuple[str, ...]:
    """Every refusal class, by its record name."""
    return tuple(status_classes()["refusal_classes"])


def cugeo_geometry_cudf_statuses() -> dict[str, int]:
    """Every cugeo-geometry-cudf status name and value."""
    return {name: row["value"] for name, row in status_classes()["cugeo_geometry_cudf_statuses"].items()}


def sql_codes() -> tuple[str, ...]:
    """Every SQL frontend `SqlCode` name."""
    return tuple(status_classes()["sql_codes"])


def refusal_sqlstate(refusal: str, resources_exhausted: bool = False) -> str:
    """The SQLSTATE of a refusal of class `refusal` that no SQL code or native status determines."""
    row = status_classes()["refusal_classes"][refusal]
    return row["exhausted_sqlstate"] if resources_exhausted and row["exhausted_sqlstate"] else row["sqlstate"]


def native_status_failure(name: str) -> tuple[str | None, str | None, bool, bool]:
    """The refusal class, SQLSTATE, device_memory_exhausted and host_memory_exhausted of a record with
    native status `name`."""
    row = status_classes()["cugeo_geometry_cudf_statuses"][name]
    refusal, exhausted = row["refusal"], row["exhausts_resources"]
    sqlstate = row["sqlstate"] or (refusal_sqlstate(refusal, exhausted) if refusal else None)
    return refusal, sqlstate, row["exhausts"] == "device", row["exhausts"] == "host"


def sql_code_failure(code: str) -> tuple[str | None, str | None]:
    """The refusal class and SQLSTATE of a record with SQL code `code`; None for a SQLSTATE the
    code's diagnostics span."""
    row = status_classes()["sql_codes"][code]
    refusal = row["refusal"]
    return refusal, row["sqlstate"] or (refusal_sqlstate(refusal) if refusal else None)


def failure_records(err: str) -> list[dict]:
    """The cugeo-geometry-query failure records (lines with the key `query_error`, schema in
    crates/execution/README.md#run-sql-from-local-files) in stderr text `err`, valid or not."""
    records = []
    for line in err.splitlines():
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:  # fail-open-ok: stderr interleaves text with JSON records; a non-JSON line holds no record
            continue
        if isinstance(record, dict) and "query_error" in record:
            records.append(record)
    return records


def coercion_payload_problem(payload, code):
    """Validate the bounded plan-owned policy payload without classifying its outcome."""
    if not isinstance(payload, dict) or set(payload) != {"mode", "reason", "index", "types", "construction"}:
        return "malformed coercion payload"
    if payload["mode"] not in ("CommonType", "Equality", "Ordering"):
        return "unknown coercion mode"
    reasons = {"UnadmittedType": ("Opaque",), "TypeMismatch": ("NoCommonType",),
               "Unsupported": ("NoCommonType", "Equality", "Ordering", "Construction"),
               "ContractViolation": ("Arity", "LiteralType", "Construction"), "ResourceLimit": ("Allocation",)}
    if payload["reason"] not in reasons[code]:
        return "coercion reason contradicts code"
    construction = payload["construction"]
    nested = {"MalformedParts": ("ContractViolation", "Construction"),
              "PrecisionOrScaleOutOfBounds": ("Unsupported", "Construction"),
              "ResourceLimit": ("ResourceLimit", "Allocation")}
    if construction is not None and (not isinstance(construction, str) or construction not in nested or nested[construction] != (code, payload["reason"])):
        return "constructor cause contradicts coercion code/reason"
    if (payload["reason"] == "Construction" or payload["reason"] == "Allocation" and payload["index"] is not None) and construction is None:
        return "missing constructor cause"
    types = payload["types"]
    if not isinstance(types, list) or len(types) > 10000000 or not all(canonical_type(t) for t in types):
        return "malformed coercion types"
    index = payload["index"]
    if index is not None and (type(index) is not int or not 0 <= index < len(types)):
        return "malformed coercion index"
    if construction is not None and index is None:
        return "missing constructor operand index"
    if payload["reason"] in ("Opaque", "Equality", "Ordering", "LiteralType") and index is None:
        return "missing deciding operand index"
    if payload["reason"] == "Equality" and payload["mode"] != "Equality" or payload["reason"] == "Ordering" and payload["mode"] != "Ordering":
        return "coercion reason contradicts mode"
    return None


def canonical_type(value):
    """Check DataType's tagged payload for transported operand types."""
    if not isinstance(value, dict) or not isinstance(value.get("kind"), str):
        return False
    kind = value["kind"]
    if kind in ("Boolean", "Int32", "Int64", "Float64", "Binary", "Numeric", "Date"):
        return set(value) == {"kind"}
    if set(value) != {"kind", "detail"} or not isinstance(value["detail"], dict):
        return False
    detail = value["detail"]
    if kind == "Decimal":
        return set(detail) == {"precision", "scale"} and type(detail["precision"]) is int and type(detail["scale"]) is int and 0 <= detail["scale"] <= detail["precision"] <= 38 and detail["precision"] > 0
    if kind in ("Timestamp", "Duration"):
        return set(detail) == {"unit"} and detail["unit"] in ("millisecond", "microsecond")
    if kind == "Text":
        return detail == {"encoding": "utf8", "comparison": "binary"}
    if kind == "Opaque":
        return set(detail) == {"namespace", "name", "version"} and all(isinstance(detail[k], str) for k in ("namespace", "name")) and type(detail["version"]) is int and 0 <= detail["version"] <= 0xffffffff
    if kind in ("Geometry", "Geography"):
        return (set(detail) == {"families", "axes", "may_be_empty", "properties"}
                and isinstance(detail["families"], list) and all(f in ("Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon", "GeometryCollection") for f in detail["families"])
                and isinstance(detail["axes"], list) and all(a in ("XY", "XYZ", "XYM", "XYZM") for a in detail["axes"])
                and type(detail["may_be_empty"]) is bool and isinstance(detail["properties"], list)
                and all(canonical_property(prop) for prop in detail["properties"]))
    return False


def canonical_property(prop):
    if not isinstance(prop, dict) or set(prop) != {"id", "version", "value", "affects_meaning"}:
        return False
    if not isinstance(prop["id"], str) or type(prop["version"]) is not int or not 0 <= prop["version"] <= 0xffffffff or type(prop["affects_meaning"]) is not bool:
        return False
    state = prop["value"]
    if not isinstance(state, dict):
        return False
    if state.get("state") in ("Absent", "Unknown"):
        return set(state) == {"state"}
    if set(state) != {"state", "value"}:
        return False
    value = state["value"]
    if state["state"] == "PerValue":
        return type(value) is int and 0 <= value <= 0xffffffff
    if state["state"] != "Uniform":
        return False
    if value is None:
        return True
    if not isinstance(value, dict) or set(value) != {"kind", "value"}:
        return False
    kind, data = value["kind"], value["value"]
    if kind == "Text": return isinstance(data, str)
    if kind == "Boolean": return type(data) is bool
    if kind == "Integer": return type(data) is int and -(2**63) <= data < 2**63
    if kind == "Float64": return type(data) is int and 0 <= data < 2**64
    if kind == "Opaque":
        return isinstance(data, dict) and set(data) == {"type_id", "payload"} and all(isinstance(v, str) for v in data.values())
    if kind == "Crs" and isinstance(data, dict) and isinstance(data.get("kind"), str):
        keys = {"Authority": {"authority", "code", "definition_version"}, "Definition": {"format", "version", "text"}, "Opaque": {"producer", "identity"}}.get(data.get("kind"))
        return keys is not None and set(data) == keys | {"kind"} and all(isinstance(v, str) for v in data.values())
    return False


def cause_problem(record: dict) -> str | None:
    """Validate common-code data, including tagged subjects and owner payloads."""
    origin = record["deciding_origin"]
    if origin is None:
        if any(record[key] is not None for key in ("deciding_code", "deciding_subject", "deciding_source",
                                                  "deciding_payload")):
            return "cause components without an origin"
        return None
    rows = status_classes()["common_codes"].get(origin)
    code = record["deciding_code"]
    if rows is None or code not in rows:
        return "unknown deciding origin/code"
    if record["kind"] != "query" or record["stage"] is None or record["layer"] == "native" \
            or record["native_status"] is not None:
        return "common cause outside a Rust query failure"
    if origin == "builder" and record["sql_code"] is not None:
        return "builder cause beside an SQL code"
    row = rows[code]
    sql_code = record["sql_code"]
    if origin != "builder" and sql_code is not None and sql_code != row["sql_code"]:
        return "SQL code contradicts binder cause"
    refusal = row["refusal"]
    state = (row["sqlstate"]
             or (status_classes()["sql_codes"][sql_code]["sqlstate"] if sql_code else None)
             or (status_classes()["cugeo_geometry_cudf_statuses"][record["native_status_name"]]["sqlstate"]
                 if record["native_status_name"] else None)
             or (refusal_sqlstate(refusal) if refusal else None))
    if (record["refusal_class"], record["sqlstate"]) != (refusal, state):
        return "common cause contradicts refusal class/SQLSTATE"
    payload = record["deciding_payload"]
    key = row["payload"]
    if key == "coercion":
        problem = coercion_payload_problem(payload, code)
        if problem:
            return problem
    elif not isinstance(payload, dict) or set(payload) != ({key} if key else set()) \
            or key and not isinstance(payload[key], str):
        return "malformed deciding payload"
    subject, source = record["deciding_subject"], record["deciding_source"]
    if origin != "binder":
        return "non-binder subject/source must be null" if subject is not None or source is not None else None
    if not isinstance(subject, dict) or len(subject) != 1:
        return "malformed binder subject"
    tag, value = next(iter(subject.items()))
    if tag == "Node":
        if value == "Root":
            tag, value = "Text", value
        elif isinstance(value, dict) and len(value) == 1:
            tag, value = next(iter(value.items()))
            if tag not in ("Relation", "Expression"):
                return "unknown node subject"
        else:
            return "malformed node subject"
    if tag == "Text":
        valid = isinstance(value, str)
    else:
        valid = tag in ("Relation", "Expression", "Field", "Occurrence") and type(value) is int \
                and 0 <= value <= 0xffffffff
    if not valid:
        return "unknown/malformed subject variant"
    if source is not None and (not isinstance(source, dict) or set(source) != {"adapter", "location"}
                               or not all(isinstance(value, str) for value in source.values())):
        return "malformed deciding source"
    return None


def record_problem(record: dict) -> str | None:
    """Why `record` is not a format-2 failure record, or None when it is one."""
    if type(record.get("query_error")) is not int or record["query_error"] != FAILURE_RECORD_FORMAT:
        return f"record format {record.get('query_error')!r} is not {FAILURE_RECORD_FORMAT}"
    for field, types in RECORD_FIELDS.items():
        if field not in record:
            return f"record lacks {field!r}"
        value = record[field]
        if not isinstance(value, types) or (isinstance(value, bool) and bool not in types):
            return f"record field {field!r} is {value!r}"
    for field, values in (("kind", tuple(KIND_EXIT_STATUS)), ("stage", STAGES), ("layer", LAYERS),
                          ("refusal_class", refusal_classes()), ("sql_code", sql_codes())):
        if record[field] is not None and record[field] not in values:
            return f"record {field} {record[field]!r} is not documented"
    if record["sqlstate"] is not None and not SQLSTATE.fullmatch(record["sqlstate"]):
        return f"record sqlstate {record['sqlstate']!r} is not a SQLSTATE"
    staged = record["stage"] is not None
    if staged != (record["layer"] is not None):
        return "record stage and layer are not both set"
    if staged and record["kind"] != "query":
        return f"a {record['kind']} failure has a stage"
    if not staged and any(record[field] is not None for field in ("native_status", "sql_code")) \
            or not staged and (record["device_memory_exhausted"] or record["host_memory_exhausted"]):
        return "codes of a stage failure without a stage"
    # The one refusal no query stage raises: an image a library loaded first keeps from loading.
    if not staged and record["refusal_class"] is not None:
        if (record["kind"], record["refusal_class"]) != ("bootstrap", "missing_capability"):
            return f"a {record['kind']} failure without a stage refused as {record['refusal_class']!r}"
        if record["sqlstate"] != refusal_sqlstate(record["refusal_class"]):
            return f"an unstaged refusal with sqlstate {record['sqlstate']!r}"
    if record["sql_code"] is not None and (record["stage"], record["layer"]) != ("sql_compilation", "frontend"):
        return "an SQL code outside a frontend sql_compilation failure"
    name = record["native_status_name"]
    if (record["native_status"] is None) != (name is None) \
            or name is not None and cugeo_geometry_cudf_statuses().get(name) != record["native_status"]:
        return f"native status {record['native_status']!r} is not named {name!r}"
    if name is not None:
        if record["sql_code"] is not None:
            return "a native status beside an SQL code"
        refusal, sqlstate, device, host = native_status_failure(name)
        if record["refusal_class"] != refusal:
            return f"{name} with refusal class {record['refusal_class']!r}"
        if record["sqlstate"] != sqlstate:
            return f"{name} with sqlstate {record['sqlstate']!r}"
        for field, exhausted in (("device_memory_exhausted", device), ("host_memory_exhausted", host)):
            if record[field] != exhausted:
                return f"{field} {record[field]} with status {name}"
    else:
        for field in ("device_memory_exhausted", "host_memory_exhausted"):
            if record[field]:
                return f"{field} without a native status"
    problem = cause_problem(record)
    if problem is not None:
        return problem
    code = record["sql_code"]
    if code is not None and record["deciding_origin"] is None:
        refusal, sqlstate = sql_code_failure(code)
        if record["refusal_class"] != refusal:
            return f"{code} with refusal class {record['refusal_class']!r}"
        if record["sqlstate"] != sqlstate:
            return f"{code} with sqlstate {record['sqlstate']!r}"
    return None


def accepted_failure(err: str, rc: int) -> tuple[dict | None, str | None]:
    """The failure record of a run that exited `rc` with stderr `err`, and why there is none.
    A record counts only when it is the run's one record, is valid, and `rc` is its kind's exit
    status, so a signal or any other exit is a crash whatever the run printed."""
    if rc == 0:
        return None, None
    records = failure_records(err)
    if len(records) != 1:
        return None, f"{len(records)} failure records"
    record = records[0]
    problem = record_problem(record)
    if problem is not None:
        return None, f"malformed failure record ({problem})"
    if rc != KIND_EXIT_STATUS[record["kind"]]:
        return None, f"exit status {rc} is not {KIND_EXIT_STATUS[record['kind']]} of kind {record['kind']}"
    return record, None


def admission_layer(failure: dict | None) -> str | None:
    """The case-table admission layer (cases/README.md) of a cugeo-geometry-query failure record: its `layer`,
    with `frontend` split into `binder` (SqlCode Binder) and `sql-frontend`. None when no query
    layer raised the failure (no record, or a usage, input, bootstrap or output failure)."""
    if failure is None or failure["kind"] != "query" or failure["layer"] is None:
        return None
    if failure["layer"] == "frontend":
        return "binder" if failure["sql_code"] == "Binder" else "sql-frontend"
    return failure["layer"]


class ScopeFailure(Exception):
    """No host-memory cap could hold a run, so no engine ran: the host failed, not the case."""


def cap_owner() -> str:
    """Who holds MEM_MAX for this process's runs (tools/memory_cap.py owner); ScopeFailure, naming the refusal
    class, when nothing does."""
    try:
        return memory_cap.owner(MEM_MAX, CGROUP_ROOT, PROC_CGROUP)
    except memory_cap.Unavailable as refusal:
        raise ScopeFailure(str(refusal)) from None


def scoped(timeout: int, cmd: list[str], marker: Path) -> list[str]:
    """`cmd` under `timeout` and tools/memory_cap.py's waiter in the MEM_MAX cap cap_owner names. `timeout` leads the
    command's process group, as it leads it without a cap. `marker` exists exactly when the cap held and the command
    was started, and holds the cgroup's memory.events counts over the run when they were readable; `<marker>.process`
    holds the nanoseconds from just before the command starts to its exit (memory_cap's module docstring).
    systemd-run's own failures share the exit statuses an engine can return."""
    return memory_cap.command(cap_owner(), MEM_MAX, timeout, KILL_AFTER, cmd, marker, root=CGROUP_ROOT,
                              score_file=OOM_SCORE_FILE)


def scope_failure(what: str, detail: str) -> ScopeFailure:
    """The failure of `what` (a run of one engine for one case) whose cap did not hold it."""
    return ScopeFailure(f"{memory_cap.REFUSAL}: the {MEM_MAX} host-memory cap of {what} could not hold it: {detail}")


def exit_detail(returncode: int, stderr: str) -> str:
    """How a scope launcher that exited `returncode` before its process started is described: the status and the
    last line of its standard error."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return f"exit status {returncode} before its process started: {lines[-1][:MESSAGE_CHARS] if lines else 'no output'}"


def oom_cause(returncode: int, marker: Path) -> str | None:
    """Why a run whose waiter wrote `marker` was killed (tools/memory_cap.py cause), or None when no signal ended it."""
    return memory_cap.cause(returncode, marker)


def discard_run(base: str) -> None:
    """Removes the files a run of one case attempt wrote beside `base` (a path without extension), so that no
    later grade takes the attempt for a finished one."""
    for extension in ("sql", "tsv", "err", "started", "scope", "scope.process"):
        Path(f"{base}.{extension}").unlink(missing_ok=True)


def run_engine(case: dict, scale: str, out: Path, timeout: int, sx: str, env: dict, attempt: str,
               sx_args: list[str] | tuple[str, ...] = (), guard: Guard | None = None) -> dict:
    """Runs cugeo-geometry-query on `case` once under tools/gpu_run: in one slot, or with `guard` in an exclusive window under
    its quiet guard, capped at guard_cap(timeout), where GUARDED_RUN runs the guard's cache drop right before it.
    Returns the run's record; with `guard` it also holds `prepared` (GUARDED_RUN's record, None when the window
    ended before the drop did), `interference` (gpu_run's line when its quiet guard ended the run, else None),
    `launch` (the argv run) and `launch_env` (the variables run_engine adds to `env`).
    Raises BenchRefusal("cache-drop") when the drop failed and ScopeFailure when no memory cap held the run."""
    rdir = out / "runs" / scale
    rdir.mkdir(parents=True, exist_ok=True)
    base = rdir / f"{case['id']}{attempt}"
    sql_path = Path(f"{base}.sql")
    sql_path.write_text(case["sql"])
    cmd = [sx, "--sql", str(sql_path), *sx_args]
    for rel, table in case["tables"].items():
        cmd += ["--table", f"{rel}={data_root() / scale / table}"]
    marker = Path(f"{base}.scope")
    cmd = scoped(timeout, cmd, marker)
    started = Path(f"{base}.started")
    started.unlink(missing_ok=True)
    if guard is None:
        launch = [str(GPU_RUN), "--started", str(started), "--", *cmd]
    else:
        prepared_path = Path(f"{base}.prepared")
        prepared_path.unlink(missing_ok=True)
        launch = [str(GPU_RUN), "--exclusive", "--quiet", "--", sys.executable, "-I", "-c", GUARDED_RUN,
                  str(prepared_path), str(started), json.dumps(guard.drop), str(CACHE_DROP_SECONDS),
                  str(guard.rootfs / "proc"), str(GUARD_DROP_FAILED), *cmd]
        added = {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": str(guard_cap(timeout))}
        env = env | added
    with open(f"{base}.tsv", "wb") as so, open(f"{base}.err", "wb") as se:
        rc = subprocess.call(launch, stdout=so, stderr=se, env=env)
        end = time.monotonic()
    # wall_ms excludes the wait for the GPU; gpu_run records when it started cmd, if it did. It includes starting
    # the memory cap; process_ms, which tools/memory_cap.py's waiter measures around the engine process alone,
    # does not.
    wall_ms = (end - float(started.read_text())) * 1000.0 if started.exists() else 0.0
    err = Path(f"{base}.err").read_text(errors="replace")
    prepared = interference = None
    if guard is not None:
        prepared = json.loads(prepared_path.read_text()) if prepared_path.exists() else None
        prepared_path.unlink(missing_ok=True)
        if prepared is not None and prepared["status"] != 0:
            lines = prepared["output"].strip().splitlines()
            what = "did not finish" if prepared["status"] is None else f"exited {prepared['status']}"
            raise BenchRefusal("cache-drop", f"`{shlex.join(guard.drop)}` {what}"
                                             + (f": {lines[-1][:MESSAGE_CHARS]}" if lines else ""))
        if rc in (QUIET_EXIT, 124):
            interference = next((line for line in err.splitlines() if line.startswith("gpu_run: ") and (
                line.endswith(f"(exit {QUIET_EXIT})") if rc == QUIET_EXIT else "--exclusive cap" in line)), None)
        if prepared is None and interference is None:
            lines = [line for line in err.splitlines() if line.startswith("gpu_run: ")]
            raise BenchRefusal("gpu", f"gpu_run exited {rc} before the guarded run started"
                                      + (f": {lines[-1][:MESSAGE_CHARS]}" if lines else ""))
    # gpu_run started the command and its guard did not end it, so the cap did not start the engine
    if started.exists() and not marker.exists() and interference is None:
        raise scope_failure(f"the engine run of {case['id']} at {scale}", exit_detail(rc, err))
    oom = oom_cause(rc, marker) if marker.exists() else None
    marker.unlink(missing_ok=True)
    process = Path(f"{marker}.process")
    process_ms = int(process.read_text()) / 1e6 if process.exists() else None
    process.unlink(missing_ok=True)
    profile = read_profile(err)
    failure, problem = accepted_failure(err, rc)
    tail = [l for l in err.splitlines() if "cugeo_geometry_cudf_query_profile" not in l][-6:]
    if failure is not None:
        error = failure["message"]
    elif rc:
        error = f"{problem}; " + "\n".join(tail)
    else:
        error = ""
    return {
        "cmd": cmd, "rc": rc, "oom": oom, "wall_ms": round(wall_ms, 1),
        "process_ms": None if process_ms is None else round(process_ms, 1),
        "e2e_ms": profile.e2e_ms if rc == 0 else None,
        "profile_error": profile.error,
        "failure": failure, "error": error, "tsv": f"{base}.tsv", "err": f"{base}.err",
    } | ({} if guard is None else {"prepared": prepared, "interference": interference, "launch": launch,
                                   "launch_env": added})


# ----------------------------------------------------------------------------- reference
REF_WORKER = r"""
import datetime as dt, decimal, json, sys, time
from pathlib import Path
engine, data, sql_path, out_path = sys.argv[1:5]
tables = json.loads(sys.argv[5])
spill_dir, spill_max, resource_exit = sys.argv[6], sys.argv[7], int(sys.argv[8])
sql = Path(sql_path).read_text()
t0 = time.monotonic()
if engine == "duckdb":
    import duckdb
    try:
        con = duckdb.connect(config={"temp_directory": spill_dir})
        # connect(config=...) reports but does not enforce the cap (https://github.com/duckdb/duckdb-python/issues/667);
        # set it with SET, and pass it to connect() again once that enforces it.
        con.execute(f"SET max_temp_directory_size = '{spill_max}';")
        con.execute("LOAD spatial;")
        con.execute("SET enable_external_file_cache = false;")
        for rel, t in tables.items():
            con.execute(f"CREATE VIEW {rel} AS SELECT * FROM read_parquet('{data}/{t}/*.parquet')")
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    except duckdb.OutOfMemoryException:
        raise SystemExit(resource_exit)
elif engine == "sedonadb":
    import sedonadb
    con = sedonadb.connect()
    con.sql(f"SET datafusion.runtime.max_temp_directory_size = '{spill_max}'")
    for rel, t in tables.items():
        con.read_parquet(f"{data}/{t}/*.parquet").to_view(rel, overwrite=True)
    df = con.sql(sql).to_pandas()
    cols = [str(c) for c in df.columns]
    rows = list(df.itertuples(index=False, name=None))
else:
    raise SystemExit(f"unknown engine {engine}")
elapsed = time.monotonic() - t0
EPOCH = dt.datetime(1970, 1, 1)
def enc(v):
    import numpy as np, pandas as pd
    if v is None or v is pd.NaT: return None  # NaT is a datetime subclass; it is SQL NULL
    if isinstance(v, (bool, np.bool_)): return ["bool", bool(v)]
    if isinstance(v, (int, np.integer)): return ["int", int(v)]
    if isinstance(v, decimal.Decimal): return ["float", float(v)]
    if isinstance(v, (float, np.floating)):
        return None if (v != v and engine == "sedonadb") else ["float", float(v)]  # pandas NULL
    if isinstance(v, pd.Timedelta): v = v.to_pytimedelta()
    if isinstance(v, dt.timedelta): return ["duration", v.total_seconds()]
    if isinstance(v, pd.Timestamp): v = v.to_pydatetime()
    if isinstance(v, dt.datetime):
        if v.tzinfo is not None: v = v.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return ["datetime", (v - EPOCH) // dt.timedelta(microseconds=1)]
    if isinstance(v, dt.date): return ["datetime", (dt.datetime(v.year, v.month, v.day) - EPOCH) // dt.timedelta(microseconds=1)]
    if isinstance(v, (bytes, bytearray, memoryview)): return ["string", "\\x" + bytes(v).hex()]  # PostgreSQL bytea output
    if pd.isna(v): return None
    return ["string", str(v)]
partial = Path(out_path + ".partial")
partial.write_text(json.dumps({"engine": engine, "elapsed_s": elapsed, "columns": cols,
                               "rows": [[enc(v) for v in r] for r in rows]}))
partial.replace(out_path)
"""


def oracle_reference(case: dict) -> dict:
    """Retained SF100 oracle CSV (run_benchmark.normalize form) as a reference dict."""
    q = case["parent"].lower()
    files = sorted((sedona() / SF100_ORACLE).glob(f"*_{q}_result.csv"))
    if not files:
        return {"status": "ref-unavailable", "detail": f"no retained SF100 oracle for {q}"}
    with open(files[0], newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]

    def enc(col: str, v: str):
        if v == "":
            return None
        if re.fullmatch(r"-?\d+", v):
            return ["int", int(v)]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}:\d{2}(\.\d+)?)?", v):
            t = dt.datetime.fromisoformat(v)
            return ["datetime", (t - dt.datetime(1970, 1, 1)) // dt.timedelta(microseconds=1)]
        try:
            return ["duration" if col.endswith("_seconds") else "float", float(v)]
        except ValueError:
            return ["string", v]
    return {"status": "ok", "engine": f"oracle:{files[0].name}", "elapsed_s": None, "columns": header,
            "rows": [[enc(header[i], v) for i, v in enumerate(r)] for r in body]}


@functools.lru_cache(maxsize=None)
def declared_versions(declaration: Path) -> dict[str, dict[str, str]]:
    """The versions the reference environment declared in `declaration` (SEDONA_ENV) gives each reference engine, by
    engine: the version of its distribution in `uv.lock` and, for DuckDB, the spatial extension version
    `[tool.cugeo] duckdb-spatial` of `pyproject.toml`. Exits naming the file when one is unreadable or lacks one."""
    try:
        lock = tomllib.loads((declaration / "uv.lock").read_text())
        project = tomllib.loads((declaration / "pyproject.toml").read_text())
    except (OSError, ValueError) as error:
        sys.exit(f"the reference environment's declaration {declaration}: {error}")
    locked = {package.get("name"): package.get("version") for package in lock.get("package", [])}
    versions = {"sedonadb": {"sedonadb": locked.get("sedonadb")},
                "duckdb": {"duckdb": locked.get("duckdb"),
                           "spatial": project.get("tool", {}).get("cugeo", {}).get("duckdb-spatial")}}
    missing = [f"{engine} {part}" for engine, parts in versions.items() for part, version in parts.items()
               if not isinstance(version, str)]
    if missing:
        sys.exit(f"the reference environment's declaration {declaration} declares no version of {', '.join(missing)}")
    return versions


VERSION_PROBE = r"""
import importlib.metadata, json, duckdb
con = duckdb.connect()
con.execute("LOAD spatial;")
spatial = con.execute("SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'spatial'").fetchone()[0]
print(json.dumps({"sedonadb": {"sedonadb": importlib.metadata.version("sedonadb")},
                  "duckdb": {"duckdb": importlib.metadata.version("duckdb"), "spatial": spatial}}))
"""


@functools.lru_cache(maxsize=None)
def check_environment() -> None:
    """Returns when every reference engine version the sedona-spatialbench environment runs is the one
    `declared_versions` gives; else exits naming each that differs, or naming the probe's failure."""
    proc = subprocess.run(["uv", "run", "--no-sync", "--frozen", "--project", str(sedona()), "python", "-c",
                           VERSION_PROBE], capture_output=True, text=True, cwd=sedona())
    try:
        running = json.loads(proc.stdout) if proc.returncode == 0 else None
    except ValueError:
        running = None
    if not isinstance(running, dict):
        sys.exit(f"cannot read the reference engines' versions in {sedona()}: "
                 f"{engine_error('version probe', proc.returncode, proc.stderr or proc.stdout)}")
    mismatches = [f"{engine} {part}: declared {version}, running {(running.get(engine) or {}).get(part)}"
                  for engine, parts in declared_versions(SEDONA_ENV).items() for part, version in parts.items()
                  if (running.get(engine) or {}).get(part) != version]
    if mismatches:
        sys.exit(f"the reference environment {sedona()} differs from its declaration {SEDONA_ENV}: "
                 f"{'; '.join(mismatches)}; no reference computed")


def reference_identity(case: dict, scale: str, sql: str, engines: Iterable[str]) -> dict:
    """What a cached reference entry must have been computed for to answer the case: the reference `sql`, the
    case's engine order, reference-defect artifacts, the reference worker, dataset revision at `scale` and versions of
    `engines`, the engines that answered: the one whose rows an answer holds, or every engine a failure tried."""
    declared = declared_versions(SEDONA_ENV)
    return {"sql": sql, "engines": case["ref_engine"], "worker": hashlib.sha256(REF_WORKER.encode()).hexdigest(),
            "dataset": f"{DATASET}/{scale}", "versions": {engine: declared.get(engine) for engine in engines}} | (
                {"defect": defect_identity(case, scale)} if case.get("reference_defect") else {})


def write_atomic(path: Path, text: str) -> None:
    """Writes `text` to `path` through a temporary file in the same directory and a rename: `path` holds its old
    content or all of `text`, never part of it. The temporary file is removed when the write fails."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


ANSWER_FIELDS = {"engine": str, "columns": list, "rows": list}
FAILURE_FIELDS = {"errors": str}


def parsed_entry(path: Path, fields: dict[str, type]) -> dict | None:
    """The JSON object at `path` whose `fields` hold values of the given types, a str non-blank. None, after one
    line on stderr naming the file, when the file is empty, truncated or otherwise not such an object."""
    try:
        entry = json.loads(path.read_bytes())
    except ValueError as error:  # fail-open-ok: an unparsable entry is a cache miss, recomputed or ref-unavailable
        print(f"unreadable cached reference entry {path}: {type(error).__name__}: {error}; treated as missing",
              file=sys.stderr, flush=True)
        return None
    if not (isinstance(entry, dict) and all(isinstance(entry.get(name), kind) for name, kind in fields.items())
            and all(entry[name].strip() for name, kind in fields.items() if kind is str)):
        print(f"unreadable cached reference entry {path}: not an object with {', '.join(fields)}; treated as missing",
              file=sys.stderr, flush=True)
        return None
    return entry


def cached_entry(path: Path, identity: Callable[[dict], dict | None],
                 fields: dict[str, type]) -> tuple[str, dict | None]:
    """The cache entry at `path` as (state, entry): ("missing", None) when there is no file, ("unreadable", None)
    when `parsed_entry` rejects it, ("stale", None) when `identity(entry)` is None or its `reference` is not that
    identity object, else ("current", the entry without `reference`)."""
    if not path.exists():
        return "missing", None
    entry = parsed_entry(path, fields)
    if entry is None:
        return "unreadable", None
    expected = identity(entry)
    if not (isinstance(expected, dict) and isinstance(entry.get("reference"), dict)
            and entry["reference"] == expected):
        return "stale", None
    return "current", {name: value for name, value in entry.items() if name != "reference"}


def engine_error(engine: str, returncode: int, message: str) -> str:
    """One engine's outcome in a reference failure's detail: name and status whole, the stderr reason bounded."""
    lines = [line for line in message.splitlines() if line.strip()]
    while lines and (re.fullmatch(r"[\^~|]+", lines[-1].strip()) or re.match(r"LINE [0-9]+:", lines[-1].strip())):
        lines.pop()
    reason = lines[-1].strip() if lines else "?"
    for index in range(len(lines) - 1, -1, -1):
        if lines[index] == "Traceback (most recent call last):":
            reason = next((line.strip() for line in lines[index + 1:] if not line[0].isspace()), reason)
            break
    return f"{engine} rc={returncode}: {reason[:MESSAGE_CHARS]}"


def raw_reference(case: dict, scale: str, refs: Path, timeout: int, allow_run: bool, sql: str | None = None,
                  stem: str | None = None) -> dict:
    """First engine in case['ref_engine'] (comma list) that answers; cached per case and scale under `refs`/<scale>.

    `sql`/`stem` run other reference SQL for the case (the tie proof's larger LIMIT), cached under `stem`.

    The cache holds per stem one answer `<stem>.json` (the worker's columns and rows) or one engine failure
    `<stem>.fail` (`errors`), each a JSON object written atomically with the `reference_identity` it was computed
    for under `reference`. An entry answers only when that identity is the current one; when both answer, the
    answer wins. A stale or unreadable entry is removed and recomputed, or under --no-ref (`allow_run` false)
    reported ref-unavailable naming it. Computing first passes `check_environment`."""
    caps = spill_caps()
    engines = [e for e in case["ref_engine"].split(",") if e]
    if sql is None and scale == ORACLE_SCALE and (case["class"] == "canonical" or case["expect"] == "same-as-parent"):
        return oracle_reference(case)  # a semantics-preserving rewrite must reproduce its parent's oracle
    if engines == ["none"]:
        return {"status": "ref-unavailable", "detail": "no reference engine for this case"}
    sql = case["ref_sql"] if sql is None else sql
    stem = stem or case["id"]
    rdir = refs / scale
    rdir.mkdir(parents=True, exist_ok=True)
    path = rdir / f"{stem}.json"
    fail = rdir / f"{stem}.fail"
    cached = {}
    if path.exists() or fail.exists():
        state, answer = cached_entry(path, lambda entry: reference_identity(case, scale, sql, [entry["engine"]])
                                     if entry["engine"] in engines else None, ANSWER_FIELDS)
        if state == "current":
            return {"status": "ok", **answer}
        cached[path] = state
        state, failure = cached_entry(fail, lambda entry: reference_identity(case, scale, sql, engines), FAILURE_FIELDS)
        if state == "current":
            return {"status": "ref-unavailable", "detail": failure["errors"]}
        cached[fail] = state
    bad = {entry: state for entry, state in cached.items() if state != "missing"}
    if not allow_run:
        if bad:
            return {"status": "ref-unavailable", "detail": "; ".join(
                f"cached reference {entry} is "
                + ("stale (reference SQL, engines, worker, dataset or engine version changed)" if state == "stale"
                   else "unreadable")
                for entry, state in bad.items()) + "; not recomputed (--no-ref)"}
        return {"status": "ref-unavailable", "detail": "reference not computed (--no-ref)"}
    for entry in bad:
        entry.unlink(missing_ok=True)
    if scale not in REF_SCALES:
        return {"status": "ref-unavailable", "detail": f"no CPU reference above SF10 (scale policy); canonical oracle only"}
    check_environment()
    sql_path = rdir / f".{stem}.{os.getpid()}.sql.tmp"
    work = rdir / f".{stem}.{os.getpid()}.answer.tmp"
    try:
        write_atomic(sql_path, sql)
        errors, transient = [], False
        cap_owner()
        for engine in engines:
            work.unlink(missing_ok=True)
            if SPILL_DIR:
                Path(SPILL_DIR).mkdir(parents=True, exist_ok=True)
            spill = tempfile.mkdtemp(prefix="sbr-spill-", dir=SPILL_DIR)
            marker = rdir / f".{stem}.{os.getpid()}.scope.tmp"
            cmd = scoped(timeout, ["uv", "run", "--no-sync", "--frozen", "--project", str(sedona()),
                   "python", "-c", REF_WORKER, engine, str(data_root() / scale), str(sql_path), str(work), json.dumps(case["tables"]),
                   spill, caps.get(engine, ""), str(RESOURCE_EXIT)], marker)
            what = f"the {engine} reference of {case['id']} at {scale}"
            try:
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=sedona(), env={**os.environ, "TMPDIR": spill})
                except OSError as error:
                    raise scope_failure(what, f"cannot start {error.filename or cmd[0]}: {error.strerror}") from None
                if not marker.exists():
                    raise scope_failure(what, exit_detail(proc.returncode, proc.stderr))
                oom = oom_cause(proc.returncode, marker)
            finally:
                marker.unlink(missing_ok=True)
                Path(f"{marker}.process").unlink(missing_ok=True)
                shutil.rmtree(spill, ignore_errors=True)
            if proc.returncode == 0 and work.exists():
                answer = parsed_entry(work, ANSWER_FIELDS)
                if answer is not None:
                    identity = reference_identity(case, scale, sql, [answer["engine"]])
                    write_atomic(path, json.dumps({"reference": identity, **answer}))
                    return {"status": "ok", **answer}
                transient = True
                errors.append(f"{engine}: wrote an unreadable answer; not cached")
                continue
            # A kill or limit depends on the host and ends the case's engine order; the detail keeps the earlier outcomes.
            killed = None
            signal_number = memory_cap.exit_signal(proc.returncode)
            if oom == "cap":
                killed = f"oom@{MEM_MAX} ({engine}); not cached"
            elif oom == "outside":
                killed = f"OOM kill from outside the cap ({engine}); not cached"
            elif proc.returncode == RESOURCE_EXIT:  # the engine's own resource limit, which depends on the host's free disk
                killed = f"resource limit ({engine})"
            elif signal_number == signal.SIGKILL:
                killed = f"killed by signal {signal_number} ({engine}); cause unknown"
            elif signal_number is not None:
                killed = f"killed by signal {signal_number} ({engine})"
            if killed:
                return {"status": "ref-unavailable", "detail": "; ".join([*errors, killed])}
            transient = transient or proc.returncode == 124
            errors.append(engine_error(engine, proc.returncode,
                                       f"timeout {timeout}s" if proc.returncode == 124 else proc.stderr))
        # A timeout or memory kill depends on the host's load; only an engine error is cached as the case's answer.
        if not transient:
            write_atomic(fail, json.dumps({"reference": reference_identity(case, scale, sql, engines),
                                           "errors": "; ".join(errors)}))
        return {"status": "ref-unavailable", "detail": "; ".join(errors)}
    finally:
        for scratch in (sql_path, work, Path(f"{work}.partial")):
            scratch.unlink(missing_ok=True)


def defect_bundle(case: dict, scale: str):
    """Offline evidence and current source identity for an applicable reference-defect record."""
    record = defects.relative(REPO.parent, case['reference_defect'])
    declared = declared_versions(SEDONA_ENV)
    r = defects.read(record)
    r, expected, raw = defects.load(record, case, r['scale'], declared, defects.sql_digest(REF_WORKER))
    if r['scale'] != scale:
        return None
    defects.input_identity(r, data_root())
    return record, r, expected, raw


def defect_identity(case: dict, scale: str):
    bundle = defect_bundle(case, scale)
    if bundle is None:
        return None
    record, r, _, _ = bundle
    return {'record': defects.digest(record), 'model': r['model'], 'inputs': r['inputs'],
            'versions': r['model_versions'], 'expected': r['expected'], 'raw': r['raw']}


MODEL_ANSWERS = {}


def recompute_defect(record: Path, identity: dict, timeout: int) -> dict:
    """Recompute once per model/input/artifact identity in this invocation, in the pinned environment and cap."""
    key = json.dumps(identity, sort_keys=True)
    if key not in MODEL_ANSWERS:
        check_environment()
        with tempfile.TemporaryDirectory(prefix='spatialbench-model-', dir=SPILL_DIR) as tmp:
            target, marker = Path(tmp) / 'model.json', Path(tmp) / 'scope'
            cmd = scoped(timeout, ['uv', 'run', '--no-sync', '--frozen', '--project', str(sedona()),
                                  'python', str(Path(defects.__file__)), 'model', '--record', str(record),
                                  '--data', str(data_root()), '--out', str(target)], marker)
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=sedona())
            if not marker.exists():
                raise scope_failure('independent reference-defect model', exit_detail(proc.returncode, proc.stderr))
            defects.require(proc.returncode == 0 and target.exists(), 'model',
                            engine_error('independent model', proc.returncode, proc.stderr))
            MODEL_ANSWERS[key] = defects.read(target)
    return MODEL_ANSWERS[key]


def reference(case: dict, scale: str, refs: Path, timeout: int, allow_run: bool, sql: str | None = None,
              stem: str | None = None) -> dict:
    """Resolve the raw engine answer and any verified independent oracle; the raw cache remains unchanged."""
    if not case.get('reference_defect'):
        return raw_reference(case, scale, refs, timeout, allow_run, sql, stem)
    try:
        bundle = defect_bundle(case, scale)
        defects.require(sql is None or sql == case['ref_sql'] or bundle is None,
                        'model', 'reference-defect model cannot answer alternate SQL')
        answer = raw_reference(case, scale, refs, timeout, allow_run, sql, stem)
        if bundle is None or answer['status'] != 'ok' or answer['engine'] != bundle[1]['engine']:
            return answer
        record, r, expected, _ = bundle
        identity = defect_identity(case, scale)
        computed = recompute_defect(record, identity, timeout or 600)
        return defects.resolve(r, expected, answer, computed) | {'defect_identity': identity}
    except (defects.Invalid, OSError, KeyError, TypeError, ValueError) as error:
        return {'status': 'ref-unavailable', 'detail': f'reference defect invalid: {error}'}


def refresh_defect_meta(meta: dict, case: dict, path: Path) -> None:
    """Revalidate reference-defect grades when reporting, including removed records and stale stored grades."""
    if (not (case.get('reference_defect') or meta.get('defect_identity')) or meta['engine']['rc'] != 0
            or meta['status'] not in ('ok', 'wrong', 'unchecked', 'ref-unavailable')):
        return
    cache = meta.get('reference_cache')
    ref = (reference(case, meta['scale'], Path(cache), 0, False) if cache and case.get('reference_defect') else
           {'status': 'ref-unavailable', 'detail': 'missing reference-defect record or cache identity'})
    meta.update(ref_status=ref['status'], ref_rows=None, defect_identity=ref.get('defect_identity'))
    if ref['status'] != 'ok':
        meta.update(status='ref-unavailable', detail=ref['detail'])
    else:
        status, detail = grade(ref, run_files(meta['engine'], path), case, schema_err=types_err(meta, path))
        meta.update(status=status, detail=detail, ref_rows=len(ref['rows']), ref_engine=ref['engine'])


def reference_extender(case: dict, scale: str, refs: Path, timeout: int, allow_run: bool):
    """extend(n) for compare(): the case's reference query with its trailing LIMIT raised to n, or None."""
    def extend(n: int) -> dict | None:
        sql = with_limit(case["ref_sql"], n)
        if sql is None:
            return None
        ref = reference(case, scale, refs, timeout, allow_run, sql, f"{case['id']}.limit{n}")
        return ref if ref["status"] == "ok" else None
    return extend


# ----------------------------------------------------------------------------- compare
def read_tsv(path: str) -> tuple[list[str], list[list[str | None]]]:
    lines = Path(path).read_text().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        return [], []

    def unesc(f: str) -> str | None:
        if f == "\\N":
            return None
        return re.sub(r"\\(.)", lambda m: {"t": "\t", "n": "\n", "r": "\r", "\\": "\\"}.get(m.group(1), m.group(1)), f)
    return lines[0].split("\t"), [[unesc(f) for f in l.split("\t")] for l in lines[1:]]


_PG_DATETIME = re.compile(r"(\d{4,})-(\d\d)-(\d\d)(?: (\d\d):(\d\d):(\d\d)(?:\.(\d{1,6}))?)?( BC)?")


def pg_datetime_us(text: str) -> int | None:
    """Epoch microseconds of PostgreSQL date or timestamp text (ISO DateStyle, BC suffix), else None."""
    m = _PG_DATETIME.fullmatch(text)
    if not m:
        return None
    year, month, day = int(m[1]), int(m[2]), int(m[3])
    if m[8]:
        year = 1 - year  # PostgreSQL has no year 0: 1 BC is astronomical year 0
    y = year - (month <= 2)  # days from civil (proleptic Gregorian)
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5 + day - 1
    days = era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468
    secs = int(m[4] or 0) * 3600 + int(m[5] or 0) * 60 + int(m[6] or 0)
    return (days * 86_400 + secs) * 1_000_000 + int((m[7] or "0").ljust(6, "0"))


def cell_ok(kind: str, ref, ours: str | None, rtol: float = RTOL, atol: float = ATOL,
            source: str | None = None, distance: float = 0.0) -> bool:
    """Whether our cell matches the reference's. A `buffer` cell, WKB hex, matches by the library's Buffer
    comparison (crates/execution/tests/support/buffer_geometry_comparison.py) for the Buffer at `distance`
    of `source`, the input row's WKB hex, whose largest ordinate sets the tolerance's scale."""
    if ref is None or ours is None:
        if ref is None and ours is None:
            return True
        # NaN float vs NULL is a real difference; report it
        return False
    try:
        if kind == "buffer":
            support = str(REPO / "crates/execution/tests/support")
            if support not in sys.path:
                sys.path.append(support)
            import struct
            import buffer_geometry_comparison as buffer
            try:
                return buffer.buffer_within(buffer.geometry(ours), buffer.geometry(ref), buffer.geometry(source),
                                            distance)
            except struct.error:  # truncated WKB
                return False
        if kind == "int":
            return float(ours) == ref
        if kind == "float":
            v = float(ours)
            return (math.isnan(v) and math.isnan(ref)) or math.isclose(v, ref, rel_tol=rtol, abs_tol=atol)
        if kind == "duration":  # ours: microseconds
            return math.isclose(float(ours) / 1e6, ref, rel_tol=RTOL, abs_tol=DURATION_ATOL)
        if kind == "datetime":  # ours: PostgreSQL text, or epoch us (date/trunc) or ms (timestamp) or days
            if (us := pg_datetime_us(ours)) is not None:
                return ref == us
            n = int(float(ours))
            return ref in (n, n * 1000, n * 86_400_000_000)
        if kind == "bool":
            return ours.lower() in ("t", "true", "1") if ref else ours.lower() in ("f", "false", "0")
        return ours == ref
    except ValueError:
        return False


def reference_table(ref: dict, case: dict, header: list[str]) -> tuple[list[str], list[list], str]:
    """The reference's column names and [kind, value] rows in output order, or an error message: one when
    the reference or our result repeats a column name, before any mapping can hide the repeat, or when the
    `columns` mapping repeats a name or leaves a reference column unmapped."""
    rcols, rrows = ref["columns"], ref["rows"]
    repeated = sorted({c for names in (rcols, header) for c in names if names.count(c) > 1})
    if repeated:
        return rcols, rrows, f"repeated column names {repeated} in ours {header} / ref {rcols}"
    # References cached before NaT was encoded as NULL carry it as ["datetime", NaN].
    rrows = [[None if v is not None and v[0] == "datetime" and isinstance(v[1], float) and math.isnan(v[1])
              else v for v in r] for r in rrows]
    if case["columns"]:  # explicit mapping: oracle column name for each output column, in output order
        mapped = case["columns"]
        if len(set(mapped)) != len(mapped):
            return rcols, rrows, f"column mapping {mapped} repeats a name; ref {rcols}"
        if (unmapped := [c for c in rcols if c not in mapped]):
            return rcols, rrows, f"column mapping {mapped} leaves ref columns {unmapped} unmapped; ref {rcols}"
        missing = [c for c in mapped if c not in rcols]
        if missing or len(mapped) != len(header):
            return rcols, rrows, f"column mapping {mapped} does not fit ours {header} / ref {rcols}"
        idx = [rcols.index(c) for c in mapped]
        rcols, rrows = list(mapped), [[r[i] for i in idx] for r in rrows]
    if len(header) != len(rcols):
        return rcols, rrows, f"column count ours {len(header)} {header} vs ref {len(rcols)} {rcols}"
    return rcols, rrows, ""


def compare(ref: dict, tsv: str, case: dict, cap: int | None, extend=None) -> tuple[bool, str]:
    """Compare per the case's [compare] table: order, ties, values tolerance and column mapping.

    `extend(n)`, when given, answers the reference query with its trailing LIMIT raised to n (a reference
    dict, or None when it cannot); a `final-row` tie at the cap is proven with it (see BoundaryTie)."""
    ordered = case["ordered"]
    rtol, atol = (0.0, 0.0) if case["exact"] else (case["rtol"], case["atol"])
    header, rows = read_tsv(tsv)
    rcols, rrows, error = reference_table(ref, case, header)
    if error:
        return False, error
    kinds = []
    for c in range(len(rcols)):
        ks = {v[0] for r in rrows if (v := r[c]) is not None}
        kinds.append("float" if "float" in ks else (ks.pop() if len(ks) == 1 else "string"))
    source, distance = None, 0.0
    if buffer := case.get("buffer"):
        if buffer["column"] == buffer["input"] or any(names.count(buffer[k]) != 1 for names in (ref["columns"], rcols)
                                                      for k in ("column", "input")):
            return False, (f"[compare] buffer columns {buffer['column']}, {buffer['input']} do not name two "
                           f"columns, each once, of ref {ref['columns']} and of the compared columns {rcols}")
        kinds[rcols.index(buffer["column"])] = "buffer"
        source, distance = rcols.index(buffer["input"]), buffer["distance"]
    ref_vals = [[None if v is None else v[1] for v in r] for r in rrows]

    def key(r, from_ref):
        out = []
        for c, v in enumerate(r):
            if v is None:
                out.append((0, ""))
                continue
            k = kinds[c]
            try:
                if k == "buffer":  # its last bits may differ; the input column, also a key, orders its rows
                    out.append((1, ""))
                elif k in ("float", "duration"):
                    x = float(v) / (1e6 if (k == "duration" and not from_ref) else 1)
                    out.append((1, f"{x:.6g}"))
                elif k in ("int", "datetime"):
                    us = pg_datetime_us(v) if k == "datetime" and isinstance(v, str) else None
                    x = us if us is not None else int(float(v))
                    out.append((1, f"{x:024d}" if x >= 0 else f"-{-x:023d}"))
                else:
                    out.append((1, str(v)))
            except ValueError:
                out.append((2, str(v)))
        return out
    if not ordered:
        ref_vals = sorted(ref_vals, key=lambda r: key(r, True))
        rows = sorted(rows, key=lambda r: key(r, False))
    elif case.get("tie_columns") and len(rows) == len(ref_vals):
        # Ordered, but reference rows whose tie columns agree within tie_atol form a tie group
        # (e.g. an oracle that truncates AVG(interval) to ms while we order by exact us): the
        # group's position is checked, its members are compared as a bag.
        tcols = [rcols.index(c) for c in case["tie_columns"]]
        tie_atol = case["tie_atol"]

        def tied(a, b):  # NULL keys never tie: a NULL tail must match row by row
            return all(a[c] is not None and b[c] is not None and abs(float(a[c]) - float(b[c])) <= tie_atol
                       for c in tcols)
        start = 0
        for i in range(1, len(ref_vals) + 1):
            if i == len(ref_vals) or not tied(ref_vals[i - 1], ref_vals[i]):
                if i - start > 1:
                    ref_vals[start:i] = sorted(ref_vals[start:i], key=lambda r: key(r, True))
                    rows[start:i] = sorted(rows[start:i], key=lambda r: key(r, False))
                start = i
    issues = []
    if len(rows) != len(ref_vals):
        issues.append(f"row count ours {len(rows)} vs ref {len(ref_vals)}")
    bad_rows = []
    for i in range(min(len(rows), len(ref_vals))):
        row_source = None if source is None else ref_vals[i][source]
        bad = [c for c in range(len(rcols))
               if not cell_ok(kinds[c], ref_vals[i][c], rows[i][c], rtol, atol, row_source, distance)]
        if bad:
            bad_rows.append(i)
            if len(bad_rows) <= 3:
                c = bad[0]
                issues.append(f"row {i} col {c} {rcols[c]}({kinds[c]}): ref={ref_vals[i][c]!r} ours={rows[i][c]!r}")
    if bad_rows:
        if ordered and case["ties"] == "final-row" and cap and len(ref_vals) == cap and len(rows) == cap:
            tie = BoundaryTie(case, kinds, rtol, atol)
            ok, why = tie.check(ref_vals, rows, bad_rows, extend, header)
            if ok:
                return True, why + ": " + "; ".join(issues)
            issues.append(why)
        issues.append(f"{len(bad_rows)} mismatching rows")
    return (not issues), "; ".join(issues)


TIE_PROOF_MAX_ROWS = 100_000  # the largest reference LIMIT a final-row tie proof asks for beyond the cap


class BoundaryTie:
    """`ties = "final-row"`: rows of an ordered result capped by a trailing LIMIT that differ from the reference
    only because rows tied on the ORDER BY keys at the cap may be chosen either way.

    Keys tie lexicographically: equal values (NULL equal to NULL) pass to the next key; float or duration keys
    within the cell tolerance (or the case's tie_atol) end the comparison as tied, because rounding may order
    them either way; anything else does not tie. The ORDER BY keys must all be output columns.

    A difference is tolerated only when (a) both sides have exactly `cap` rows, (b) every differing row lies in
    the reference's tie group at the cap (its final rows tied with its last row), so every row before the group
    equals the reference row at its position, (c) each of our rows there ties the reference's last row on the
    keys, and (d) every row of ours in that group or tied with the last row (tolerance makes the tie
    non-transitive, so a tied row may sit before the group) is, cell for cell within tolerance, a distinct row
    tied with the last row in the reference query rerun with a larger LIMIT. The rerun is widened while it ends
    inside the tie group. So a different tied row or a reordering within the group passes, and a duplicated row
    or a wrong value in any cell (a metric, or a key) does not. Without a larger reference (no `extend`, or a
    rerun that is unavailable) the tie is unproven and the comparison fails."""

    def __init__(self, case: dict, kinds: list[str], rtol: float, atol: float) -> None:
        self.case, self.kinds, self.rtol, self.atol = case, kinds, rtol, atol
        self.keys = order_by_keys(case.get("sql", ""))
        self.tie_atol = case.get("tie_atol") or 0.0

    def number(self, v, c: int, from_ref: bool) -> float:
        return float(v) / (1e6 if self.kinds[c] == "duration" and not from_ref else 1)

    def tied(self, a: list, a_ref: bool, b: list, b_ref: bool = True) -> bool:
        for c in self.keys:
            x, y = a[c], b[c]
            if x is None or y is None:
                if x is None and y is None:
                    continue
                return False
            try:
                if self.kinds[c] in ("float", "duration"):
                    fx, fy = self.number(x, c, a_ref), self.number(y, c, b_ref)
                    if fx == fy:
                        continue
                    duration = self.kinds[c] == "duration"
                    return math.isclose(fx, fy, rel_tol=RTOL if duration else self.rtol,
                                        abs_tol=max(DURATION_ATOL if duration else self.atol, self.tie_atol))
                same = (x == y if a_ref and b_ref else
                        cell_ok(self.kinds[c], x, y, 0.0, 0.0) if a_ref else cell_ok(self.kinds[c], y, x, 0.0, 0.0))
            except ValueError:
                return False
            if not same:
                return False
        return True

    def same_row(self, ref_row: list, ours: list) -> bool:
        return all(cell_ok(self.kinds[c], ref_row[c], ours[c], self.rtol, self.atol) for c in range(len(ours)))

    def check(self, ref_vals: list[list], rows: list[list], bad_rows: list[int], extend, header) -> tuple[bool, str]:
        cap = len(ref_vals)
        if not self.keys or None in self.keys:
            return False, "no LIMIT tie: the ORDER BY keys are not all output columns"
        names = ", ".join(header[c] for c in self.keys)
        last = ref_vals[cap - 1]
        start = cap - 1
        while start > 0 and self.tied(ref_vals[start - 1], True, last):
            start -= 1
        if bad_rows[0] < start:
            return False, (f"no LIMIT tie: row {bad_rows[0]} differs before the reference's tie group at the cap "
                           f"(rows {start}..{cap - 1} on {names})")
        untied = [i for i in bad_rows if not self.tied(rows[i], False, last)]
        if untied:
            return False, f"no LIMIT tie: our row {untied[0]} does not tie the reference's last row on {names}"
        ours = [i for i in range(cap)
                if i >= start or self.tied(rows[i], False, last) or self.tied(ref_vals[i], True, last)]
        if extend is None:
            return False, f"no LIMIT tie: unproven, no reference beyond the cap to find our rows {bad_rows} in"
        n, consulted, unmatched = 2 * cap + 100, None, ours
        while True:
            ext = extend(n)
            if ext is None:
                break
            _, erows, error = reference_table(ext, self.case, header)
            if error:
                return False, f"no LIMIT tie: the reference under LIMIT {n} does not fit: {error}"
            consulted = n
            evals = [[None if v is None else v[1] for v in r] for r in erows]
            pool = [j for j, r in enumerate(evals) if self.tied(r, True, last)]
            matched, unmatched = self.match(ours, pool, evals, rows)
            if not unmatched:
                return True, (f"LIMIT tie tolerated: our rows {bad_rows} tie the reference's last row on {names} "
                              f"and are its tied rows {sorted(matched[i] for i in bad_rows)} under LIMIT {n}")
            if len(evals) < n or not pool or pool[-1] != len(evals) - 1 or n >= TIE_PROOF_MAX_ROWS:
                return False, (f"no LIMIT tie: our row {unmatched[0]} is not one of the {len(pool)} reference rows "
                               f"tied with its last row on {names} under LIMIT {n}")
            n = min(n * 10, TIE_PROOF_MAX_ROWS)
        if consulted is not None:
            return False, (f"no LIMIT tie: our row {unmatched[0]} is not among the reference rows tied with its last "
                           f"row on {names} under LIMIT {consulted}, and the reference under LIMIT {n} is unavailable")
        return False, f"no LIMIT tie: unproven, the reference under LIMIT {n} is unavailable"

    def match(self, ours: list[int], pool: list[int], evals: list[list], rows: list[list]) -> tuple[dict, list[int]]:
        """Distinct pool rows for our rows (bipartite matching by augmenting paths, iterative so a long tie group
        cannot exhaust the stack); the unmatched rows of ours."""
        fits = {i: [j for j in pool if self.same_row(evals[j], rows[i])] for i in ours}
        owner: dict[int, int] = {}  # pool row -> our row
        mine: dict[int, int] = {}  # our row -> pool row

        def augment(root: int) -> bool:
            seen, came = set(), {}  # came[j]: our row whose search reached pool row j
            stack = [(root, iter(fits[root]))]
            while stack:
                i, it = stack[-1]
                for j in it:
                    if j in seen:
                        continue
                    seen.add(j)
                    came[j] = i
                    if j in owner:
                        stack.append((owner[j], iter(fits[owner[j]])))
                        break
                    while True:  # j is free: shift every row on the path to the pool row it reached
                        i = came[j]
                        before = mine.get(i)
                        owner[j], mine[i] = i, j
                        if before is None:
                            return True
                        j = before
                else:
                    stack.pop()
            return False
        unmatched = [i for i in ours if not augment(i)]
        return {i: j for j, i in owner.items()}, unmatched


def published_types(err_path: str) -> list[str] | None:
    """PostgreSQL type names of the result columns, from cugeo-geometry-query's result_schema profile line."""
    for line in reversed(Path(err_path).read_text(errors="replace").splitlines()):
        if '"stage":"result_schema"' in line:
            return [c["type"] for c in json.loads(line)["columns"]]
    return None


def plans(err_path: str) -> list[dict]:
    """Every plan a run selected, in order, from cugeo-geometry-query's `select` profile events
    (crates/execution/README.md#run-sql-from-local-files): {"selection": the route and its
    implementations, "fused": the fused implementations, or None when the event lacks a list of names,
    "demand": the strategies that read demand terms in the native `strategies` record after it, in stage order;
    None for a stage route without one complete, valid record (strategy_demand)}. A line that is not JSON but
    names the select stage counts as a plan without a fused list. A run plans again after a data-driven refusal,
    so the last plan produced the result."""
    events = []
    for line in Path(err_path).read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = {"cugeo_geometry_cudf_query_profile": 1, "stage": "select"} if '"stage":"select"' in line else None
        if not isinstance(event, dict) or event.get("cugeo_geometry_cudf_query_profile") != 1:
            continue
        if event.get("stage") == "strategies" and events:
            plan = events[-1]
            demand = strategy_demand(event.get("stages"), plan["selection"])
            if not plan.get("records"):
                plan["demand"] = demand
            elif demand != plan["demand"]:
                plan["demand"] = None
            plan["records"] = plan.get("records", 0) + 1
            continue
        if event.get("stage") != "select":
            continue
        fused = event.get("fused")
        named = isinstance(fused, list) and all(isinstance(name, str) for name in fused)
        selection = event.get("selection", "")
        events.append({"selection": selection, "fused": fused if named else None,
                       "demand": None if str(selection).startswith("stage:") else []})
    for event in events:
        event.pop("records", None)
    return events


def strategy_demand(stages, selection) -> list[str] | None:
    """The strategies that read demand in one native `strategies` record's `stages`, in stage order, or None when
    the record is not complete and valid for the plan whose `selection` it follows: a non-empty list whose entries
    are stages 0, 1, ... in order, one per implementation the `stage:` selection names and with that
    `implementation`, each with a string `strategy` and a Boolean `reads_demand`."""
    if not isinstance(stages, list) or not stages:
        return None
    planned = str(selection).removeprefix("stage:").split(",") if str(selection).startswith("stage:") else None
    if planned is not None and len(stages) != len(planned):
        return None
    demand = []
    for index, stage in enumerate(stages):
        if not (isinstance(stage, dict) and stage.get("stage") == index and isinstance(stage.get("strategy"), str)
                and isinstance(stage.get("reads_demand"), bool)
                and (planned is None or stage.get("implementation") == planned[index])):
            return None
        if stage["reads_demand"]:
            demand.append(stage["strategy"])
    return demand


def unproven_strategies(events: list[dict]) -> bool:
    """Whether a stage plan of `events` lacks one complete, valid strategies record."""
    return any(str(event["selection"]).startswith("stage:") and event.get("demand") is None for event in events)


def strategies(err_path: str) -> list[str] | None:
    """The strategies other than DEFAULT that the stages of a run's programs chose, in order, from native
    admission's `strategies` profile events (backends/cudf/src/stage_executor.cpp), or None when the run
    published no such event, one without a strategy per stage, or a line naming the strategies stage that is not
    JSON."""
    chosen, seen = [], False
    for line in Path(err_path).read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if '"stage":"strategies"' in line:
                return None
            event = None
        if not isinstance(event, dict) or event.get("cugeo_geometry_cudf_query_profile") != 1 or event.get("stage") != "strategies":
            continue
        stages = event.get("stages")
        if not isinstance(stages, list) or not all(isinstance(s, dict) and isinstance(s.get("strategy"), str)
                                                   for s in stages):
            return None
        seen = True
        chosen += [s["strategy"] for s in stages if s["strategy"] != "DEFAULT"]
    return chosen if seen else None


def memory_warnings(err_path: str, scale: str, case_id: str) -> list[str]:
    """The warnings a finished run's cugeo-geometry-query profile earns, as report() prints them: the device peak (the largest
    `device_memory` peak_bytes) above HEADROOM_PERCENT of the device memory limit the run took (the `bootstrap`
    event's, absent or zero without one), and each out-of-memory retry with its count: the events of
    OOM_RETRY_STAGES, `prepared_eviction` with trigger `allocation` (the reclaimer released prepared geometry for a
    refused allocation), and the positive OOM_RETRY_COUNTERS summed over the events that report them (a counter may
    also count a non-memory cause). A warning never changes a row's outcome."""
    stages = read_profile(Path(err_path).read_text(errors="replace")).other_stages
    peaks = [e["peak_bytes"] for e in stages if e.get("stage") == "device_memory" and type(e.get("peak_bytes")) is int]
    limits = [e["device_memory_limit_bytes"] for e in stages
              if e.get("stage") == "bootstrap" and type(e.get("device_memory_limit_bytes")) is int]
    warnings = []
    if peaks and limits and limits[0] and max(peaks) * 100 > limits[0] * HEADROOM_PERCENT:
        peak, limit = max(peaks), limits[0]
        warnings.append(f"WARN {scale} {case_id}: device peak {peak / 2**30:.2f} GiB of {limit / 2**30:.2f} GiB "
                        f"limit ({100 * peak / limit:.1f}%), above {HEADROOM_PERCENT}%")
    retries = {stage: n for stage in OOM_RETRY_STAGES if (n := sum(e.get("stage") == stage for e in stages))}
    if n := sum(e.get("stage") == "prepared_eviction" and e.get("trigger") == "allocation" for e in stages):
        retries["prepared_eviction"] = n
    for counter in OOM_RETRY_COUNTERS:
        if n := sum(e[counter] for e in stages if type(e.get(counter)) is int and e[counter] > 0):
            retries[counter] = n
    if retries:
        warnings.append(f"WARN {scale} {case_id}: out-of-memory retry: "
                        + ", ".join(f"{stage} x{n}" for stage, n in retries.items()))
    return warnings


TYPES_UNCHECKED = "result types not checked: no result_schema line published"


def check_types(case: dict, types: list[str] | None, detail: str) -> tuple[str, str]:
    """The status (ok, wrong or unchecked) and detail of a run whose rows matched (`detail`), after the case's
    [compare] pg_types (PostgreSQL result types) against the published `types`: unchecked when the case declares
    pg_types and `types` is None."""
    if not case.get("pg_types"):
        return "ok", detail
    if types is None:
        return "unchecked", "; ".join(filter(None, [detail, TYPES_UNCHECKED]))
    if types != case["pg_types"]:
        return "wrong", f"result types ours {types} vs PostgreSQL {case['pg_types']}"
    return "ok", "; ".join(filter(None, [detail, f"types {types}"]))


def grade(ref: dict, engine: dict, case: dict, extend=None, schema_err: str | None = None) -> tuple[str, str]:
    """The status (ok, wrong or unchecked) and detail of compare(), then check_types on the schema the run published,
    or else the one `schema_err` (the bound profiled run of a timed bench run, types_err) published."""
    ok, detail = compare(ref, engine["tsv"], case, limit_cap(case["sql"]), extend)
    if not ok:
        return "wrong", detail
    types = published_types(engine["err"])
    if types is None and schema_err is not None:
        types = published_types(schema_err)
    return check_types(case, types, detail)


def types_err(meta: dict, meta_path: Path) -> str | None:
    """The standard error a timed bench run's record (ROOT/runs/<scale>/<case>.<round>.meta.json) is bound to by
    `types_from` (check_timed_types): its profiled run's, when that file still exists under ROOT with the recorded
    sha256, else None. Timed runs publish no result schema, as they run without CUGEO_GEOMETRY_CUDF_QUERY_PROFILE."""
    bound = meta.get("types_from")
    if not bound:
        return None
    err = meta_path.resolve().parents[2] / bound["err"]
    if not err.is_file() or hashlib.sha256(err.read_bytes()).hexdigest() != bound["sha256"]:
        return None
    return str(err)


# ----------------------------------------------------------------------------- commands
def cmd_list(args) -> None:
    for c in load_cases(args.cases):
        print(f"{c['family']}/{c['id']}\t{c['parent']}\t{c['class']}\t{c['ref_engine']}\t{c['why']}")


def next_attempt(rdir: Path, cid: str) -> str | None:
    if not (rdir / f"{cid}.meta.json").exists() and not (rdir / f"{cid}.err").exists():
        return ""
    n = 2
    while (rdir / f"{cid}.{n}.err").exists():
        n += 1
    return f".{n}"


def attempt_order(meta: dict) -> tuple[str, int]:
    """Sort key of a case's attempts: start time, then attempt number (attempts may start in one second)."""
    return meta["started"], int(meta["attempt"][1:]) if meta.get("attempt") else 1


def latest_metas(root: Path, scale: str) -> dict[str, dict]:
    """The latest attempt's meta of every case run under ROOT/runs/<scale>, by case id."""
    attempts: dict[str, list[dict]] = {}
    for p in sorted((root / "runs" / scale).glob("*.meta.json")):
        m = json.loads(p.read_text())
        attempts.setdefault(m["case"]["id"], []).append(m)
    return {cid: max(ms, key=attempt_order) for cid, ms in attempts.items()}


def unrun(root: Path, scale: str, cases: Iterable[dict]) -> list[str]:
    """The ids of `cases` that do not skip `scale` and have no run under ROOT/runs/<scale>."""
    ran = {json.loads(p.read_text())["case"]["id"] for p in (root / "runs" / scale).glob("*.meta.json")}
    return [case["id"] for case in cases if scale not in case["skip"] and case["id"] not in ran]


def refs_dir(args, out: Path) -> Path:
    return Path(args.refs).resolve() if args.refs else out / "refs"


ROUTES = ("default", "generic")
GENERIC_ARGS = ("--force-generic",)
# The differential's generic route also runs every stage's DEFAULT strategy (backends/cudf/contracts/
# aggregate-state.md), so each strategy is graded against DEFAULT on the same case.
GENERIC_ENV = {"CUGEO_GEOMETRY_CUDF_STRATEGIES": "default"}


def route_root(out: Path, route: str) -> Path:
    """Where a route's runs live: OUT/runs for the default route, OUT/generic/runs for --force-generic."""
    return out if route == "default" else out / "generic"


def differential_subject(case: dict) -> bool:
    """Whether the forced-generic differential checks `case`: every case the engine admits."""
    return case["admission"] == "admit"


def generic_need(case: dict, scale: str, default: dict | None, run_tier: str) -> tuple[str, str]:
    """Whether the generic route of `case` runs at `scale`, from its latest default run, as (need, detail):
    `run` when the default route selected a fused implementation in any plan or a stage chose a strategy other
    than DEFAULT; `same-plan` when it did neither, so the generic route would run the same program with the same
    strategies (select/mod.rs adds fused implementations only under Fusion::Enabled); `deferred` when the case's
    generic_tier is not in `run_tier`; `skipped` for a [run] skip; `FAIL` when the default route did not run,
    failed, or published no fused list, no strategies or, for a stage plan, no complete
    strategies record."""
    if scale in case["skip"]:
        return "skipped", case["skip"][scale]
    if default is None:
        return "FAIL", "the default route did not run"
    if default["engine"]["rc"] != 0:
        return "FAIL", f"the default route did not return rows ({default['status']})"
    events = default.get("plans") or []
    if not events or any(event["fused"] is None for event in events):
        return "FAIL", "the default run published no select event with its fused implementations"
    if default.get("strategies") is None:
        return "FAIL", "the default run published no strategies event"
    if unproven_strategies(events):
        return "FAIL", "the default run published no complete strategies record for a stage plan"
    if not any(event["fused"] for event in events) and not default["strategies"]:
        return "same-plan", ""
    if not tiers.runs(case["generic_tier"], run_tier):
        return "deferred", f"generic route in tier {case['generic_tier']}: not in a {run_tier} run"
    return "run", ""


def run_case(case: dict, scale: str, root: Path, refs: Path, args, sx: str, env: dict, attempt: str,
             sx_args: list[str], route: str, timeout: int, guard: Guard | None = None) -> dict:
    """Runs `case` once into ROOT/runs/<scale> under a limit of `timeout` seconds (run_engine, with `guard`),
    grades it against its reference (cached, or computed unless --no-ref), writes its meta.json and returns the
    meta. The engine runs before the reference is read, so a cold run starts on the cache state its caller left. A
    guarded run that gpu_run ended for another GPU process or its window's cap is `invalid`, with gpu_run's line."""
    res = run_engine(case, scale, root, timeout, sx, env, attempt, sx_args, guard)
    ref = reference(case, scale, refs, args.ref_timeout, not args.no_ref)
    meta = {"case": {k: v for k, v in case.items() if k not in ("dir", "sql", "ref_sql")},
            "scale": scale, "route": route, "attempt": attempt,
            "reference_cache": str(refs), "defect_identity": ref.get("defect_identity"),
            "started": dt.datetime.now().isoformat(timespec="seconds"), "engine": res, "plans": plans(res["err"]),
            "strategies": strategies(res["err"]),
            "ref_status": ref["status"], "ref_engine": ref.get("engine", case["ref_engine"]),
            "ref_ms": round(ref["elapsed_s"] * 1000, 1) if ref.get("elapsed_s") is not None else None,
            "ref_rows": len(ref["rows"]) if ref["status"] == "ok" else None, "layer": ""}
    if res.get("interference"):
        status, detail = "invalid", res["interference"]
    elif res["rc"] == 124 or (res["rc"] in (137, -9) and res["wall_ms"] >= timeout * 1000):
        status, detail = "hang", f"timeout after {timeout}s"
    elif res["oom"] == "cap":
        status, detail = "crash", f"oom@{MEM_MAX} host memory cap (rc={res['rc']})"
    elif res["oom"] == "outside":
        status, detail = "crash", f"OOM kill from outside the cap (rc={res['rc']})"
    elif memory_cap.exit_signal(res["rc"]) == signal.SIGKILL:
        status, detail = "crash", f"killed by signal {signal.SIGKILL}; cause unknown (rc={res['rc']})"
    elif res["rc"] != 0:
        msg = res["error"].replace("\t", " ").replace("\n", " | ")
        layer = admission_layer(res["failure"])
        status = "rejected" if layer is not None else "crash"
        detail = msg if layer is not None else f"rc={res['rc']}: {msg}"
        meta["layer"] = layer or ""
    elif ref["status"] != "ok":
        status, detail = "ref-unavailable", ref["detail"]
    else:
        status, detail = grade(ref, res, case,
                               reference_extender(case, scale, refs, args.ref_timeout, not args.no_ref))
    _, rows = read_tsv(res["tsv"]) if res["rc"] == 0 else ([], None)
    meta.update(status=status, detail=detail, rows=None if rows is None else len(rows))
    Path(root / "runs" / scale / f"{case['id']}{attempt}.meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{scale}\t{case['id']}{'' if route == 'default' else ' (generic)'}\t{status}\te2e_ms={res['e2e_ms']}\t"
          f"wall_ms={res['wall_ms']}\tref={ref['status']}\t{detail[:200]}", flush=True)
    return meta


def cmd_run(args) -> None:
    """Runs the cases on one route (--route). The generic route runs each differential subject (or each --cases
    case) that generic_need() says to run, after its default run under the same --out; it exits non-zero, after
    running the others, when a scale has no such case or one has no default run."""
    out = Path(args.out).resolve()
    refs = refs_dir(args, out)
    sx, env = engine_env(args.bin_dir)
    if args.route == "generic":
        env |= GENERIC_ENV
    cases = load_cases(args.cases)
    root = route_root(out, args.route)
    sx_args = [*args.sx_arg, *(GENERIC_ARGS if args.route == "generic" else ())]
    run_tier = args.tier or tiers.selected()
    failures = []
    for scale in args.scale:
        rdir = root / "runs" / scale
        rdir.mkdir(parents=True, exist_ok=True)
        defaults = latest_metas(out, scale) if args.route == "generic" else {}
        examined = set()
        for case in cases:
            if args.route == "generic":
                if not (args.cases or differential_subject(case)):
                    continue
                examined.add(case["id"])
                need, detail = generic_need(case, scale, defaults.get(case["id"]), run_tier)
                if need != "run":
                    print(f"{scale}\t{case['id']} (generic)\t{need}\t{detail}", flush=True)
                    continue
            elif scale in case["skip"] and not args.include_skipped:
                print(f"{scale}\t{case['id']}\tskipped\t{case['skip'][scale]}", flush=True)
                continue
            attempt = next_attempt(rdir, case["id"])
            if attempt and not args.rerun:
                print(f"skip {scale} {case['id']} (already run; --rerun for a new attempt)", flush=True)
                continue
            timeout = case["generic_timeout"] if args.route == "generic" and case["generic_timeout"] else args.timeout
            case_args = sx_args if args.route == "generic" else with_case_options(case, scale, sx_args)
            try:
                run_case(case, scale, root, refs, args, sx, env, attempt, case_args, args.route, timeout)
            except ScopeFailure:
                discard_run(rdir / f"{case['id']}{attempt}")
                raise
        if args.route == "generic" and not examined:
            failures.append(f"{scale}: no differential subject among the selected cases")
        elif args.route == "generic" and (missing := unrun(out, scale, [c for c in cases if c["id"] in examined])):
            failures.append(f"{scale}: the default route did not run {missing} under {out}")
    if failures:
        sys.exit("\n".join(failures))


def gate_failure(row: dict, case: dict | None) -> str | None:
    """Why a results.tsv row fails the gate, or None: a wrong, unchecked, crashed or hung case; a case not run at a
    scale it does not skip; a case without the reference it declares at a reference scale; an admission that
    differs from the recorded [admission] (a new or moved refusal, or a new admission)."""
    outcome = row["outcome"]
    if outcome in ("wrong", "unchecked", "crash", "hang", "not-run"):
        return outcome
    if outcome == "ref-unavailable" and row["scale"] in REF_SCALES and (case or {}).get("ref_engine") != "none":
        return "missing reference"
    if row.get("admission_changed"):
        return "admission changed"
    if outcome == "rejected" and not (case or {}).get("admission"):
        return "unrecorded refusal"
    return None


def report_rows(out: Path, scales: list[str] | None, cases: dict[str, dict]) -> list[dict]:
    """The default route's results.tsv rows, one per case of `cases` per scale (`scales`, default every scale
    run), run or not; runs of other cases are not graded. The latest attempt decides the outcome; timing is the
    minimum e2e over successful attempts. A row's `compared` is true when its run reached comparison: status ok
    or wrong against a reference that answered."""
    attempts = {}
    for p in sorted((out / "runs").glob("*/*.meta.json")):
        m = json.loads(p.read_text())
        if m["case"]["id"] in cases:
            refresh_defect_meta(m, cases[m["case"]["id"]], p)
        if scales and m["scale"] not in scales:
            continue
        m["engine"] = run_files(m["engine"], p)
        attempts.setdefault((m["case"]["id"], m["scale"]), []).append(m)
    metas = {}
    for key, ms in attempts.items():
        ms.sort(key=attempt_order)
        m = dict(ms[-1])
        runs = [a["engine"]["e2e_ms"] for a in ms if a["engine"]["rc"] == 0 and a["engine"]["e2e_ms"]]
        m["best_e2e"], m["n_runs"] = (min(runs) if runs else m["engine"]["e2e_ms"]), len(runs)
        kinds = {}
        for a in ms:
            k = "ok" if a["engine"]["rc"] == 0 else a["status"]
            kinds[k] = kinds.get(k, 0) + 1
        m["mixed"] = ", ".join(f"{k} x{n}" for k, n in sorted(kinds.items())) if len(kinds) > 1 else ""
        metas[key] = m
    rows = []
    for (cid, scale), m in sorted(metas.items(), key=lambda kv: (kv[0][1], kv[1]["case"]["family"], kv[0][0])):
        if cid not in cases:
            continue
        c, e = m["case"], m["engine"]
        parent = c["parent"]
        pm = metas.get((parent.lower(), scale)) if parent.lower() != cid else None
        p_e2e = pm["best_e2e"] if pm and pm["engine"]["rc"] == 0 else None
        e2e = m["best_e2e"]
        ratio = e2e / p_e2e if (p_e2e and e2e) else None
        status, detail = m["status"], m["detail"]
        if status in ("ok", "ref-unavailable") and e["rc"] == 0:
            if status == "ok" or scale not in REF_SCALES:
                status = "ok-fast"
            if ratio and ratio >= SLOW_RATIO and e2e - p_e2e > 250.0 and scale not in NOISE_SCALES:
                if status == "ok-fast":
                    status = "ok-slow"
                tag = "likely fallback/wrong path" if ratio >= FALLBACK_RATIO else "perf finding"
                detail = f"{ratio:.1f}x parent {parent} ({e2e:.0f} vs {p_e2e:.0f} ms): {tag}; " + detail
            if m["status"] == "ref-unavailable" and scale not in REF_SCALES:
                detail = detail.replace("reference not computed (--no-ref)", "").strip("; ")
                detail = f"timing-only ({m['rows']} rows); correctness graded at SF1/SF10 (scale policy)" + (
                    f"; {detail}" if detail else "")
            elif m["status"] == "ref-unavailable":
                detail = f"engine ok ({m['rows']} rows); " + detail
        if m["mixed"]:
            detail = f"attempt outcomes: {m['mixed']}; " + detail
        recorded = cases[cid].get("admission", "")
        observed = ("admit" if e["rc"] == 0 else
                    f"reject@{m['layer']}" if m["status"] == "rejected" else "")
        admission_changed = bool(recorded and observed and observed != recorded)
        if admission_changed:
            detail = f"admission changed: recorded {recorded}, observed {observed}; " + detail
        rows.append({
            "case_id": cid, "family": c["family"], "parent": parent, "class": c["class"], "scale": scale,
            "outcome": status, "layer": m["layer"] if m["status"] == "rejected" else "",
            "e2e_ms": "" if e2e is None else f"{e2e:.1f}", "wall_ms": f"{e['wall_ms']:.0f}",
            "parent_e2e_ms": "" if p_e2e is None else f"{p_e2e:.1f}",
            "parent_ratio": "" if ratio is None else f"{ratio:.2f}", "runs": m["n_runs"],
            "rows": "" if m["rows"] is None else m["rows"], "ref_rows": "" if m["ref_rows"] is None else m["ref_rows"],
            "ref_engine": m["ref_engine"], "ref_ms": "" if m["ref_ms"] is None else m["ref_ms"],
            "detail": detail.replace("\t", " ").replace("\n", " | ")[:600],
            "admission_changed": admission_changed,
            "warnings": memory_warnings(e["err"], scale, cid) if e["rc"] == 0 and "err" in e else [],
            "compared": (m["status"] in ("ok", "wrong") and m.get("ref_status") == "ok"
                         and m.get("ref_rows") is not None),
        })
    # A case whose [run] skip names a scale, with no attempt at that scale, is an honest skip; any other case
    # without an attempt was not run.
    scales = scales or sorted({scale for _, scale in attempts} | {p.name for p in (out / "runs").glob("*") if p.is_dir()})
    for cid, c in cases.items():
        for scale in scales:
            if (cid, scale) in metas:
                continue
            skipped = scale in c["skip"]
            rows.append({k: "" for k in RESULT_COLUMNS} | {
                "case_id": cid, "family": c["family"], "parent": c["parent"], "class": c["class"],
                "scale": scale, "outcome": "skipped" if skipped else "not-run", "runs": 0,
                "detail": c["skip"][scale] if skipped else "no attempt at this scale"})
    rows.sort(key=lambda r: (r["scale"], r["family"], r["case_id"]))
    return rows


def write_tsv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with open(path, "w") as f:
        f.write("\t".join(columns) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]).replace("\t", " ").replace("\n", " | ") for k in columns) + "\n")


def print_counts(rows: list[dict], key: str) -> None:
    counts = {}
    for r in rows:
        counts[(r["scale"], r[key])] = counts.get((r["scale"], r[key]), 0) + 1
    for (scale, value), n in sorted(counts.items()):
        print(f"{scale}\t{value}\t{n}")


def report(out: Path, scales: list[str] | None, cases: dict[str, dict], *, gate: bool, differential: bool,
           update_pins: bool = False, complete: bool = True, sx_args: list[str] | tuple[str, ...] = (),
           run_tier: str | None = None, output: str | None = None, selected: bool = False) -> int:
    """Writes results.tsv (to `output`, default OUT/results.tsv) for `cases` and, with `differential`,
    OUT/differential.tsv for the differential subjects among them at the reported scales. Returns the number of
    gate failures with `gate`, else 0: every gate_failure() row and, with `differential`, every failing
    differential row and every bucket that differs from the pins (read_pins), unless `update_pins` rewrites
    them or `sx_args` changes the options the pins describe. `complete` says `cases` is the whole subject set,
    so a pinned subject without a row fails. `selected` says `cases` is a selection of the corpus: a reported
    scale of REFERENCE_SCALES at which no case was compared against a reference (report_rows' `compared`) then
    fails, and each case at any other scale prints "not compared: no <scale> reference"."""
    rows = report_rows(out, scales, cases)
    target = Path(output) if output else out / "results.tsv"
    write_tsv(target, RESULT_COLUMNS, rows)
    print_counts(rows, "outcome")
    print(f"wrote {target} ({len(rows)} rows)")
    for warning in (w for r in rows for w in r.get("warnings", ())):
        print(warning)
    failures = [f"FAIL {r['scale']} {r['case_id']} ({why}): {r['outcome']} {r['detail'][:300]}"
                for r in rows if (why := gate_failure(r, cases.get(r["case_id"])))]
    if selected:
        failures += [f"FAIL {scale}: no selected case was compared against a reference"
                     for scale in sorted({r["scale"] for r in rows} & set(REFERENCE_SCALES))
                     if not any(r.get("compared") for r in rows if r["scale"] == scale)]
        for r in rows:
            if r["scale"] not in REFERENCE_SCALES:
                print(f"{r['scale']} {r['case_id']}: not compared: no {r['scale']} reference")
    if differential:
        reported = sorted({r["scale"] for r in rows})
        failures += differential_report(out, reported, cases, update_pins=update_pins, complete=complete,
                                        sx_args=sx_args, run_tier=run_tier or tiers.selected())
    if not gate:
        return 0
    if not rows:
        failures.append(f"FAIL no results to grade under {out} (scales {scales or 'discovered: none'})")
    for failure in failures:
        print(failure)
    print(f"gate: {len(failures)} failing of {len(rows)} rows")
    return len(failures)


def cmd_report(args) -> int:
    """Returns the number of gate failures with --gate, else 0 (see report())."""
    if args.update_pins and not args.differential:
        sys.exit("--update-pins rewrites the differential pins (needs --differential)")
    return report(Path(args.out).resolve(), args.scale, {c["id"]: c for c in load_cases(args.cases)}, gate=args.gate,
                  differential=args.differential, update_pins=args.update_pins, complete=args.cases is None,
                  run_tier=args.tier,
                  output=args.output, selected=args.cases is not None)


def run_files(engine: dict, meta_path: Path) -> dict:
    """`engine` (a record's engine run) with a relative `tsv` and `err` resolved against the root holding
    `meta_path` (ROOT/runs/<scale>/<case>.meta.json), so a moved bench directory still grades."""
    root = meta_path.resolve().parents[2]
    return engine | {key: str(root / engine[key]) for key in ("tsv", "err")
                     if key in engine and not Path(engine[key]).is_absolute()}


def cmd_compare(args) -> None:
    """Re-grade every engine run of both routes of the selected cases that returned rows against its cached
    reference (e.g. run --no-ref, then ref); a LIMIT tie proof may run the reference under a larger LIMIT. A run
    whose reference is not cached, or is stale or unreadable under the current reference identity, becomes
    ref-unavailable with the cache's detail, whatever status and detail the run arrived with (a run of
    `run --no-ref` included). Exits non-zero, after grading the rest, when a scale has no run of the selected
    cases or a selected case that does not skip it has no default-route run there."""
    out = Path(args.out).resolve()
    refs = refs_dir(args, out)
    cases = {c["id"]: c for c in load_cases(args.cases)}
    failures = []
    for scale in args.scale:
        metas = sorted(p for route in ROUTES for p in (route_root(out, route) / "runs" / scale).glob("*.meta.json"))
        runs = [(p, m) for p in metas if (m := json.loads(p.read_text()))["case"]["id"] in cases]
        if not runs:
            failures.append(f"no engine run of the selected cases to grade at {scale} under {out}")
            continue
        if missing := unrun(out, scale, cases.values()):
            failures.append(f"{scale}: no default-route run of {missing} under {out}")
        for p, m in runs:
            case = cases[m["case"]["id"]]
            label = m["case"]["id"] + (" (generic)" if route_root(out, "generic") in p.parents else "")
            if m["engine"]["rc"] != 0 or m["status"] not in ("ok", "wrong", "unchecked", "ref-unavailable"):
                continue
            ref = reference(case, scale, refs, 0, False)
            m.update(reference_cache=str(refs), defect_identity=ref.get("defect_identity"))
            if ref["status"] != "ok":
                m.update(status="ref-unavailable", detail=ref["detail"], ref_status=ref["status"], ref_rows=None)
                p.write_text(json.dumps(m, indent=1))
                print(f"{scale}\t{label}\tref-unavailable\t{ref['detail'][:200]}", flush=True)
                continue
            status, detail = grade(ref, run_files(m["engine"], p), case,
                                   reference_extender(case, scale, refs, args.ref_timeout, True), types_err(m, p))
            m.update(status=status, detail=detail, ref_status="ok", ref_engine=ref.get("engine"),
                     ref_ms=None if ref.get("elapsed_s") is None else round(ref["elapsed_s"] * 1000, 1),
                     ref_rows=len(ref["rows"]))
            p.write_text(json.dumps(m, indent=1))
            print(f"{scale}\t{label}\t{m['status']}\t{detail[:200]}", flush=True)
    if failures:
        sys.exit("\n".join(failures))


# ----------------------------------------------------------------------------- cold benchmark
BENCH_REFUSED = 3  # bench's exit status when it refused to time; it wrote REFUSED and no summary
BENCH_CASES = tuple(f"q{n}" for n in range(1, 13))  # canonical SpatialBench Q1-Q12
ROOTFS = Path("/")  # where bench reads the host's /etc, /proc and /sys
# Leaf kinds of the manifest schemas, each a description and a test of a value.
LEAF_KINDS = {
    "text": ("a nonempty string", lambda v: isinstance(v, str) and v != ""),
    "count": ("a nonnegative integer", lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0),
    "integer": ("an integer", lambda v: isinstance(v, int) and not isinstance(v, bool)),
    "number": ("a finite number",
               lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)),
    "flag": ("true or false", lambda v: isinstance(v, bool)),
    "true": ("true", lambda v: v is True),
    "sha256": ("a lowercase hex SHA-256", lambda v: isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None),
}
# A schema is a leaf kind, a dict of required keys (or {"*": schema}: a nonempty dict whose every value matches), or
# [schema]: a nonempty list whose every item matches. Keys a schema does not name are allowed.
MEMORY_SCHEMA = {"mem_available": "count", "mem_free": "count", "buff_cache": "count"}
TEMPERATURE_SCHEMA = {"*": "integer"}
MANIFEST_SCHEMA = {
    "commit": {"sha": "text", "clean": "true"},
    "build": {"build_type": "text", "cuda_architectures": "text", "cxx": "text", "rustc": "text", "nvcc": "text",
              "cuda_toolkit": "text", "cudf": "text", "rmm": "text", "cccl": "text", "uv_lock_sha256": "sha256",
              "artifacts": {"cugeo_geometry_query_sha256": "sha256", "cugeo_geometry_cudf_sha256": "sha256", "libcudf_sha256": "sha256",
                            "candidate_inventory_sha256": "sha256", "runtime_inventory_sha256": "sha256",
                            "cugeo_geometry_cuda_inventory_sha256": "sha256"}},
    "host": {"name": "text", "l4t_release": "text", "kernel": "text", "driver": "text", "cuda_driver": "text",
             "power": {"*": "text"}, "cpu_model": "text", "cpu_cores": "count", "memory_bytes": "count",
             "storage": {"*": {"device": "text", "filesystem": "text", "model": "text"}}},
    "gpu": {"name": "text", "compute_capability": "text", "sm_count": "count", "memory_bytes": "count",
            "max_clock_khz": "count", "max_memory_clock_khz": "count",
            "clocks": {"graphics": "text", "memory": "text", "max_graphics": "text", "max_memory": "text"}},
    "data": {"dataset": "text", "root": "text", "files": {"*": {"sha256": "sha256", "bytes": "count"}}},
    "selection": {"scales": ["text"], "cases": ["text"], "rounds": "count", "route": "text", "canonical": "flag"},
    "timeouts": {"*": "count"},
    "environment": {"SPATIALBENCH_DATA": "text", "CUGEO_GEOMETRY_QUERY": "text", "CUGEO_GEOMETRY_CUDF_LIBRARY": "text"},
    "guard": {"wrapper": ["text"], "cap_seconds": {"*": "count"}},
    "cache_drop": {"command": ["text"], "helper": "text", "helper_sha256": "sha256", "operations": ["text"]},
    "jit_caches": {"variables": ["text"], "policy": "text"},
    "command": ["text"],
}
QUIET_SCHEMA = {"waited_seconds": "number", "cpu_busy": "number", "cpus": "count", "gpu_utilization": "count"}
RUN_SCHEMA = {"case": "text", "scale": "text", "round": "count", "started_utc": "text", "guard": "text",
              "temperatures_before": TEMPERATURE_SCHEMA, "temperatures_after": TEMPERATURE_SCHEMA,
              "memory_before": MEMORY_SCHEMA, "memory_after": MEMORY_SCHEMA,
              "jit_cache_bytes": {variable: "count" for variable in JIT_CACHES}, "command": ["text"],
              "environment": {variable: "text" for variable in (*JIT_CACHES, "CUGEO_GPU_EXCLUSIVE_CAP_SECONDS")},
              "record": "text"}
PROFILED_SCHEMA = ({key: kind for key, kind in RUN_SCHEMA.items() if key != "round"}
                   | {"environment": RUN_SCHEMA["environment"] | {"CUGEO_GEOMETRY_CUDF_QUERY_PROFILE": "text"},
                      "device": "text", "device_read_bytes_before": "count", "device_read_bytes_after": "count"})
# What a run the guard ended (its `guard` is gpu_run's line, not "quiet") may lack: its window may have closed
# before the cache drop read the memory and the device.
GUARD_ENDED_OPTIONAL = ("memory_before", "device_read_bytes_before")
BUILD_PROCESSES = "nvcc|cicc|ptxas|cc1plus|rustc|cargo|ninja|maturin|cmake"  # process names quiet-before refuses
QUIET_SECONDS = 1800  # how long bench waits for the quiet-before condition by default
GPU_PROBE = r"""
import ctypes, json
cuda = ctypes.CDLL("libcuda.so.1")
def check(status, call):
    if status:
        raise SystemExit(f"{call} failed with CUresult {status}")
check(cuda.cuInit(0), "cuInit")
device, value, version, total = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_size_t()
check(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
check(cuda.cuDriverGetVersion(ctypes.byref(version)), "cuDriverGetVersion")
name = ctypes.create_string_buffer(256)
check(cuda.cuDeviceGetName(name, 256, device), "cuDeviceGetName")
check(cuda.cuDeviceTotalMem_v2(ctypes.byref(total), device), "cuDeviceTotalMem_v2")
def attribute(number):
    check(cuda.cuDeviceGetAttribute(ctypes.byref(value), number, device), f"cuDeviceGetAttribute({number})")
    return value.value
print(json.dumps({"name": name.value.decode(), "cuda_driver": f"{version.value // 1000}.{version.value % 1000 // 10}",
                  "compute_capability": f"{attribute(75)}.{attribute(76)}", "sm_count": attribute(16),
                  "memory_bytes": total.value, "max_clock_khz": attribute(13), "max_memory_clock_khz": attribute(36)}))
"""


class BenchRefusal(Exception):
    """The benchmark refuses to time: `check` names the failed condition (profile, tree, power, gpu, cache-drop,
    config, manifest), and the message its reason."""

    def __init__(self, check: str, reason: str):
        super().__init__(f"REFUSE {check}: {reason}")
        self.check = check


def command_output(cmd: list[str], cwd: Path | None = None) -> str | None:
    """The stripped standard output of `cmd`, or None when it cannot run or exits nonzero. Each caller refuses on
    None, fails the record schema with it, or leaves out an optional field (the GPU temperature)."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):  # fail-open-ok: callers refuse, fail the schema, or omit GPU temp
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def read_text(path: Path) -> str | None:
    """The stripped text of `path`, or None when it cannot be read. Each caller refuses on None, fails the record
    schema with it, leaves out an optional field (a thermal zone's temperature), records one as unknown (the
    storage model, the host record) or prints it (the refusal reason of a refused run)."""
    try:
        return path.read_text().strip()
    except OSError:  # fail-open-ok: callers refuse, fail the schema, or leave an optional field out or unknown
        return None


def jetson() -> bool:
    return (ROOTFS / "etc/nv_tegra_release").is_file()


# What nvidia-smi prints for a field it lacks, besides any bracketed message such as "[N/A]" or "[Requested
# functionality has been deprecated]".
UNAVAILABLE = ("N/A", "Not Supported")


def unavailable(value: str) -> bool:
    return not value or value in UNAVAILABLE or (value.startswith("[") and value.endswith("]"))


def power_setup() -> dict[str, str | None]:
    """The host's power setup. On Jetson (an /etc/nv_tegra_release): `power_mode`, the mode `nvpmodel -q` names,
    and `jetson_clocks`, "on" when every cpufreq policy and devfreq device has its minimum at its maximum, which
    is what jetson_clocks sets, else "off". Elsewhere, from nvidia-smi: `power_limit`, `application_graphics_clock`
    and `application_memory_clock`. A value that cannot be read, or that nvidia-smi reports unavailable (`unavailable`),
    is None."""
    if jetson():
        mode = command_output(["nvpmodel", "-q"])
        mode = next((line.split(":", 1)[1].strip() for line in (mode or "").splitlines()
                     if line.startswith("NV Power Mode:")), None)
        pairs = [(read_text(d / "scaling_min_freq"), read_text(d / "scaling_max_freq"))
                 for d in sorted((ROOTFS / "sys/devices/system/cpu/cpufreq").glob("policy*"))]
        pairs += [(read_text(d / "min_freq"), read_text(d / "max_freq"))
                  for d in sorted((ROOTFS / "sys/class/devfreq").glob("*"))]
        clocks = (None if not pairs or any(None in pair for pair in pairs)
                  else "on" if all(low == high for low, high in pairs) else "off")
        return {"power_mode": mode, "jetson_clocks": clocks}
    keys = ("power_limit", "application_graphics_clock", "application_memory_clock")
    smi = command_output(["nvidia-smi", "--query-gpu=power.limit,clocks.applications.graphics,"
                          "clocks.applications.memory", "--format=csv,noheader"])
    fields = [field.strip() for field in smi.splitlines()[0].split(",")] if smi else []
    if len(fields) != len(keys):
        return dict.fromkeys(keys)
    return {key: None if unavailable(value) else value for key, value in zip(keys, fields)}


def tree_state(sha: str) -> str | None:
    """Why the checkout this run.py belongs to is not a clean checkout of `sha`, or None."""
    top = REPO.parent
    head = command_output(["git", "-C", str(top), "rev-parse", "HEAD"])
    status = command_output(["git", "-C", str(top), "status", "--porcelain"])
    if head is None or status is None:
        return f"git cannot read the checkout at {top}"
    if head != sha:
        return f"{top} is at {head}, not {sha}"
    if status:
        return f"{top} has changes: {status.splitlines()[0]}"
    return None


def check_run(args) -> dict[str, str]:
    """The checks before every cold run; returns the configured power fields as measured and raises BenchRefusal
    for the first that fails: the clean tree; a configured power setup (--power) naming only fields
    power_setup reports; each configured field measurable; and each equal to its configured value."""
    if (problem := tree_state(args.commit)) is not None:
        raise BenchRefusal("tree", problem)
    expected = json.loads(args.power) if args.power else None
    if not isinstance(expected, dict) or not expected:
        raise BenchRefusal("config", "no power setup: --power is empty")
    observed = power_setup()
    if unknown := sorted(set(expected) - set(observed)):
        raise BenchRefusal("config", f"--power names {unknown}; this host reports {sorted(observed)}")
    if unmeasured := sorted(key for key in expected if observed[key] is None):
        raise BenchRefusal("power", f"the configured power field(s) {unmeasured} cannot be measured: nvidia-smi or "
                                    "the host reports them unavailable")
    measured = {key: observed[key] for key in expected}
    if measured != expected:
        raise BenchRefusal("power", f"the power setup is {json.dumps(measured, sort_keys=True)}, not the configured "
                                    f"{json.dumps(expected, sort_keys=True)}")
    return measured


def cache_drop_record(args) -> dict:
    """The cache-drop command and its helper, the command's last word (looked up on PATH unless a path): the helper's
    path, SHA-256 and operations (its lines other than the interpreter line, blank lines and comments). Raises
    BenchRefusal("config") without a command and BenchRefusal("cache-drop") when the helper cannot be read."""
    command = shlex.split(args.cache_drop or "")
    if not command:
        raise BenchRefusal("config", "no cache-drop command: --cache-drop is empty")
    helper = Path(command[-1] if "/" in command[-1] else shutil.which(command[-1]) or command[-1])
    try:
        data = helper.read_bytes()
        text = data.decode()
    except (OSError, UnicodeDecodeError) as error:
        raise BenchRefusal("cache-drop", f"the cache-drop helper {helper} cannot be read: {error}") from None
    return {"command": command, "helper": str(helper), "helper_sha256": hashlib.sha256(data).hexdigest(),
            "operations": [line.strip() for line in text.splitlines()
                           if line.strip() and not line.lstrip().startswith("#")]}


def preflight(args, out: Path) -> tuple[Guard, dict[str, str]]:
    """The checks before the manifest is collected; raises BenchRefusal for the first that fails: check_run, no
    process on the GPU, the cache-drop helper (cache_drop_record), and the cache drop run once in a guarded window
    (gpu_run --exclusive --quiet), exiting 0. Returns the runs' Guard and check_run's measured power fields."""
    power = check_run(args)
    apps = command_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    if apps is None:
        raise BenchRefusal("gpu", "nvidia-smi cannot list the GPU's compute processes")
    if pids := [line.strip() for line in apps.splitlines() if line.strip()]:
        raise BenchRefusal("gpu", f"process(es) {' '.join(pids)} hold the GPU")
    guard = Guard(cache_drop_record(args)["command"], ROOTFS)
    base = out / "preflight"
    prepared, started = Path(f"{base}.prepared"), Path(f"{base}.started")
    prepared.unlink(missing_ok=True)
    env = os.environ | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": str(QUIET_ALLOWANCE + CACHE_DROP_SECONDS)}
    done = subprocess.run([str(GPU_RUN), "--exclusive", "--quiet", "--", sys.executable, "-I", "-c", GUARDED_RUN,
                           str(prepared), str(started), json.dumps(guard.drop), str(CACHE_DROP_SECONDS),
                           str(guard.rootfs / "proc"), str(GUARD_DROP_FAILED), "true"],
                          capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
    record = json.loads(prepared.read_text()) if prepared.exists() else None
    prepared.unlink(missing_ok=True)
    started.unlink(missing_ok=True)
    if record is not None and record["status"] != 0:
        lines = record["output"].strip().splitlines()
        what = "did not finish" if record["status"] is None else f"exited {record['status']}"
        raise BenchRefusal("cache-drop", f"`{shlex.join(guard.drop)}` {what}"
                                         + (f": {lines[-1][:MESSAGE_CHARS]}" if lines else ""))
    if done.returncode:
        lines = done.stderr.strip().splitlines()
        raise BenchRefusal("gpu", f"the guarded cache drop exited {done.returncode}"
                                  + (f": {lines[-1][:MESSAGE_CHARS]}" if lines else ""))
    return guard, power


# Quiet-before samples the host every QUIET_SAMPLE_SECONDS and needs the CPU time used over that interval, in CPUs'
# worth (the busy fraction times the CPU count), at most QUIET_BUSY_CPUS: below one fully busy CPU on any host, and
# above the kernel's own idle work (a Jetson's devfreq worker keeps about half a CPU busy). The load average is no
# measure here: it counts threads in uninterruptible sleep, which use no CPU, and an idle Jetson keeps several there.
QUIET_SAMPLE_SECONDS = 5.0
QUIET_BUSY_CPUS = 0.75


def cpu_times() -> tuple[int, int] | None:
    """The busy and total clock ticks of all CPUs since boot, from the `cpu` line of /proc/stat: total is user, nice,
    system, idle, iowait, irq, softirq and steal (guest time is inside user and nice), and busy is total less idle and
    iowait; None when the line cannot be read."""
    line = next((line for line in (read_text(ROOTFS / "proc/stat") or "").splitlines()
                 if line.split()[:1] == ["cpu"]), "")
    fields = line.split()[1:9]
    if len(fields) < 8 or not all(field.isdigit() for field in fields):
        return None
    ticks = [int(field) for field in fields]
    return sum(ticks) - ticks[3] - ticks[4], sum(ticks)


def quiet_sample(interval: float) -> dict:
    """The quiet-before condition's inputs: the CPUs' busy fraction over `interval` seconds (cpu_times; None when
    /proc/stat cannot be read or no tick passed), then the GPU's compute processes and utilization (None when
    nvidia-smi cannot report it as one percentage), the CPU count and the running build processes (BUILD_PROCESSES,
    by exact process name)."""
    first = cpu_times()
    time.sleep(interval)
    last = cpu_times()
    busy = (None if first is None or last is None or last[1] <= first[1]
            else round((last[0] - first[0]) / (last[1] - first[1]), 4))
    apps = command_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    utilization = command_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
    builds = subprocess.run(["pgrep", "-l", "-x", BUILD_PROCESSES], capture_output=True, text=True,
                            stdin=subprocess.DEVNULL)
    return {"compute_apps": None if apps is None else [line.strip() for line in apps.splitlines() if line.strip()],
            "gpu_utilization": int(utilization) if utilization and utilization.isdigit() else None,
            "cpu_busy": busy, "cpus": os.cpu_count() or 1,
            "build_processes": builds.stdout.splitlines() if builds.returncode in (0, 1) else None}


def quiet_problem(sample: dict) -> str | None:
    """Why `sample` (quiet_sample) does not meet quiet-before (no GPU compute process, GPU utilization at most 5%,
    at most QUIET_BUSY_CPUS of CPU time busy, no build process), or None."""
    if None in (sample["compute_apps"], sample["gpu_utilization"], sample["cpu_busy"], sample["build_processes"]):
        return f"the quiet-before condition cannot be read: {json.dumps(sample, sort_keys=True)}"
    if sample["compute_apps"]:
        return f"process(es) {' '.join(sample['compute_apps'])} hold the GPU"
    if sample["gpu_utilization"] > 5:
        return f"GPU utilization is {sample['gpu_utilization']}%, above 5%"
    if (busy := sample["cpu_busy"] * sample["cpus"]) > QUIET_BUSY_CPUS:
        return (f"the CPUs are {sample['cpu_busy']:.1%} busy over {QUIET_SAMPLE_SECONDS:g} s, {busy:.2f} of "
                f"{sample['cpus']} CPUs, above {QUIET_BUSY_CPUS:g}")
    if sample["build_processes"]:
        return f"build process(es) run: {', '.join(sample['build_processes'])}"
    return None


def quiet_before(limit: float) -> dict:
    """Waits until quiet_sample, over QUIET_SAMPLE_SECONDS at a time, meets the quiet-before condition, and returns
    the QUIET_SCHEMA record of the sample that met it; raises BenchRefusal("quiet") with the last reason once `limit`
    seconds pass, or at once when the condition cannot be read."""
    begun = time.monotonic()
    while True:
        sample = quiet_sample(QUIET_SAMPLE_SECONDS)
        problem = quiet_problem(sample)
        if problem is None:
            return {"waited_seconds": round(time.monotonic() - begun, 1), "cpu_busy": sample["cpu_busy"],
                    "cpus": sample["cpus"], "gpu_utilization": sample["gpu_utilization"]}
        if problem.startswith("the quiet-before condition cannot be read") or time.monotonic() - begun >= limit:
            raise BenchRefusal("quiet", f"{problem} after {round(time.monotonic() - begun)} s")


def memory_sample(meminfo: str) -> dict:
    """The memory in bytes from /proc/meminfo text: MemAvailable, MemFree and buff/cache (Buffers plus Cached, the
    page cache a cache drop empties). A value the text lacks is None."""
    fields = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in meminfo.splitlines()
              if len(line.split()) >= 2 and line.split()[1].isdigit()}
    cache = (fields["Buffers"] + fields["Cached"]) if {"Buffers", "Cached"} <= fields.keys() else None
    return {"mem_available": fields.get("MemAvailable"), "mem_free": fields.get("MemFree"), "buff_cache": cache}


def host_sample() -> dict:
    """Each thermal zone's temperature and the GPU's as nvidia-smi reports it, in milli-degrees Celsius, and the
    memory (memory_sample of /proc/meminfo)."""
    temperatures = {}
    for zone in sorted((ROOTFS / "sys/class/thermal").glob("thermal_zone*")):
        kind, value = read_text(zone / "type"), read_text(zone / "temp")
        if kind and value and value.lstrip("-").isdigit():
            temperatures[f"{zone.name}:{kind}"] = int(value)
    gpu = command_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
    if gpu and gpu.splitlines()[0].strip().isdigit():
        temperatures["nvidia-smi:gpu"] = int(gpu.splitlines()[0]) * 1000
    return {"temperatures": temperatures, "memory": memory_sample(read_text(ROOTFS / "proc/meminfo") or "")}


def storage(path: Path) -> dict | None:
    """The block device and filesystem holding `path`, from df, and the device's model where sysfs names it."""
    out = command_output(["df", "--output=source,fstype", str(path)])
    words = out.splitlines()[-1].split() if out and len(out.splitlines()) == 2 else []
    if len(words) != 2:
        return None
    block = ROOTFS / "sys/class/block" / Path(words[0]).name
    model = read_text(block / "device/model") or read_text(block.resolve().parent / "device/model")
    return {"device": words[0], "filesystem": words[1], "model": model or "not named by sysfs"}


def artifact_identities(args, env: dict) -> dict:
    """The SHA-256 of the cugeo-geometry-query and libcugeo_geometry_cudf.so a run executes, and of the libcudf library and the
    inventories of the candidate, runtime and cugeo-geometry-cuda installs the build's phase-0 manifest records (beside the
    package record); a value it cannot read is None."""
    phase0 = json.loads(read_text(Path(args.package_record).with_name("phase0-candidate-manifest.json")) or "null")
    phase0 = phase0 if isinstance(phase0, dict) else {}
    inventory = phase0.get("inventory") or {}
    files = {"cugeo_geometry_query_sha256": env.get("CUGEO_GEOMETRY_QUERY"), "cugeo_geometry_cudf_sha256": env.get("CUGEO_GEOMETRY_CUDF_LIBRARY")}
    return {key: defects.digest(Path(path)) if path and Path(path).is_file() else None for key, path in files.items()} | {
        "libcudf_sha256": (phase0.get("candidate") or {}).get("library_sha256"),
        "candidate_inventory_sha256": inventory.get("candidate_sha256"),
        "runtime_inventory_sha256": inventory.get("runtime_sha256"),
        "cugeo_geometry_cuda_inventory_sha256": inventory.get("cugeo_geometry_cuda_sha256")}


def bench_selection(args, cases: list[dict]) -> dict:
    """The manifest's `selection`: scales, cases, rounds and route, and whether the run is the canonical
    benchmark: the twelve canonical queries on the default route at all four scales for three rounds."""
    ids = [case["id"] for case in cases]
    return {"scales": args.scale, "cases": ids, "rounds": args.rounds, "route": args.route,
            "canonical": (args.scale == ["sf1", "sf10", "sf100", "sf1000"] and args.route == "default"
                          and ids == list(BENCH_CASES) and args.rounds == 3)}


def collect_manifest(args, cases: list[dict], sx: str, env: dict, power: dict, timeouts: dict[str, int]) -> dict:
    """The run's manifest without its runs (MANIFEST_SCHEMA): the commit, build, host, GPU, data, selection,
    timeouts, environment, guard, cache drop and JIT cache policy the timings come from, with `power` the measured
    configured power fields. Values it cannot read are None, which manifest_problem refuses."""
    record = json.loads(read_text(Path(args.package_record)) or "null")
    versions = record.get("versions", {}) if isinstance(record, dict) else {}
    probe = command_output([sys.executable, "-I", "-c", GPU_PROBE])
    gpu = json.loads(probe) if probe else {}
    smi = command_output(["nvidia-smi", "--query-gpu=driver_version,clocks.gr,clocks.mem,clocks.max.gr,"
                          "clocks.max.mem", "--format=csv,noheader"])
    smi_fields = [field.strip() for field in smi.splitlines()[0].split(",")] if smi else []
    cpu = command_output(["lscpu"]) or ""
    models = sorted({line.split(":", 1)[1].strip() for line in cpu.splitlines() if line.startswith("Model name:")})
    meminfo = read_text(ROOTFS / "proc/meminfo") or ""
    total = next((int(line.split()[1]) * 1024 for line in meminfo.splitlines() if line.startswith("MemTotal:")), None)
    root = data_root()
    files = {}
    for scale in args.scale:
        tables = sorted({table for case in cases for table in case["tables"].values()})
        for table in tables:
            path = root / scale / table
            found = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
            files |= {str(p.relative_to(root)): p for p in found}
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        digests = {name: {"sha256": digest, "bytes": files[name].stat().st_size}
                   for name, digest in zip(files, pool.map(defects.digest, files.values()))}
    uv_lock = REPO / "uv.lock"
    return {
        "commit": {"sha": args.commit, "clean": tree_state(args.commit) is None},
        "build": {"build_type": args.build_type, "cuda_architectures": args.cuda_architectures,
                  "cxx": (command_output([args.cxx, "--version"]) or "").split("\n")[0] or None,
                  "rustc": command_output(["rustc", "--version"], cwd=REPO),
                  "nvcc": (command_output([args.nvcc, "--version"]) or "").split("\n")[-1] or None,
                  "cuda_toolkit": versions.get("cuda"), "cudf": versions.get("libcudf"),
                  "rmm": versions.get("rmm"), "cccl": versions.get("cccl"),
                  "uv_lock_sha256": defects.digest(uv_lock) if uv_lock.is_file() else None,
                  "artifacts": artifact_identities(args, env | {"CUGEO_GEOMETRY_QUERY": sx})},
        "host": {"name": args.host, "l4t_release": (read_text(ROOTFS / "etc/nv_tegra_release") or "").split("\n")[0]
                 if jetson() else "not L4T: no /etc/nv_tegra_release",
                 "kernel": command_output(["uname", "-r"]), "driver": smi_fields[0] if smi_fields else None,
                 "cuda_driver": gpu.get("cuda_driver"), "power": power,
                 "cpu_model": "; ".join(models) or None, "cpu_cores": os.cpu_count(), "memory_bytes": total,
                 "storage": {scale: storage(root / scale) for scale in args.scale}},
        "gpu": {key: gpu.get(key) for key in ("name", "compute_capability", "sm_count", "memory_bytes",
                                              "max_clock_khz", "max_memory_clock_khz")}
               | {"clocks": dict(zip(("graphics", "memory", "max_graphics", "max_memory"), smi_fields[1:]))
                  if len(smi_fields) == 5 else None},
        "data": {"dataset": DATASET, "root": str(root), "files": digests},
        "selection": bench_selection(args, cases),
        "timeouts": timeouts,
        "environment": {name: env.get(name) for name in ("SPATIALBENCH_DATA", "SEDONA_SPATIALBENCH", "CUGEO_GEOMETRY_QUERY",
                                                         "CUGEO_GEOMETRY_CUDF_LIBRARY", "CUGEO_GPU_LOCK_DIR")}
                       | {"CUGEO_GEOMETRY_QUERY": sx},
        "guard": {"wrapper": [str(GPU_RUN.relative_to(REPO.parent)), "--exclusive", "--quiet"],
                  "cap_seconds": {scale: guard_cap(seconds) for scale, seconds in timeouts.items()}},
        "cache_drop": cache_drop_record(args),
        "jit_caches": {"variables": list(JIT_CACHES),
                       "policy": "each timed and profiled run gets a fresh empty directory for each variable, "
                                 "removed after the run"},
        "command": [sys.executable, *sys.argv],
    }


def schema_problem(value, schema, path: str = "") -> str | None:
    """Why `value`, at dotted `path`, does not match `schema` (see MANIFEST_SCHEMA), or None: "has no <path>" for
    a missing, None or empty value, else "has <path> = <value>, not <kind>"."""
    if value is None:
        return f"has no {path}"
    if isinstance(schema, dict):
        if not isinstance(value, dict) or not value:
            return f"has no {path}" if value in ({}, "") else f"has {path} = {value!r}, not an object"
        named = [(key, value[key], schema["*"]) for key in value] if "*" in schema \
            else [(key, value.get(key), item) for key, item in schema.items()]
        return next((problem for key, item, kind in named
                     if (problem := schema_problem(item, kind, f"{path}.{key}" if path else key))), None)
    if isinstance(schema, list):
        if not isinstance(value, list) or not value:
            return f"has no {path}" if value in ([], "") else f"has {path} = {value!r}, not a list"
        return next((problem for index, item in enumerate(value)
                     if (problem := schema_problem(item, schema[0], f"{path}[{index}]"))), None)
    description, valid = LEAF_KINDS[schema]
    if value == "":
        return f"has no {path}"
    return None if valid(value) else f"has {path} = {value!r}, not {description}"


def manifest_problem(manifest: dict, with_runs: bool = False) -> str | None:
    """Why `manifest` does not match MANIFEST_SCHEMA or, with `with_runs`, does not also hold its quiet_before
    (QUIET_SCHEMA), at least one timed run and each timed and profiled run matching RUN_SCHEMA or PROFILED_SCHEMA
    (less GUARD_ENDED_OPTIONAL for a run the guard ended), or None."""
    if (problem := schema_problem(manifest, MANIFEST_SCHEMA)) is not None:
        return f"the manifest {problem}"
    if not with_runs:
        return None
    if (problem := schema_problem(manifest.get("quiet_before"), QUIET_SCHEMA, "quiet_before")) is not None:
        return f"the manifest {problem}"
    if not manifest.get("runs"):
        return "the manifest records no run"
    for label, entries, schema in (("run", manifest["runs"], RUN_SCHEMA),
                                   ("profiled run", manifest.get("profiled") or [], PROFILED_SCHEMA)):
        for index, entry in enumerate(entries):
            ended = isinstance(entry, dict) and entry.get("guard") not in (None, "quiet")
            kinds = {key: kind for key, kind in schema.items() if not (ended and key in GUARD_ENDED_OPTIONAL)}
            if (problem := schema_problem(entry, kinds)) is not None:
                return f"{label} {index} of the manifest {problem}"
    return None


def timed_env(env: dict) -> dict:
    """The environment of a timed run: refuses one that sets CUGEO_GEOMETRY_CUDF_QUERY_PROFILE, whose synchronization makes a
    run's time unclean."""
    if "CUGEO_GEOMETRY_CUDF_QUERY_PROFILE" in env:
        raise BenchRefusal("profile", "a timed run's environment sets CUGEO_GEOMETRY_CUDF_QUERY_PROFILE")
    return env


class Span(NamedTuple):
    """One cugeo_geometry_cudf_query_profile stage: the bucket its time belongs to, the event fields that carry that time (each
    (attribution column, field) pair adds the field's value to the column), the source that emits it, and whether
    an event may lack those fields (one emitter times the stage and another does not)."""
    bucket: str
    times: tuple[tuple[str, str], ...]
    source: str
    untimed_events: bool = False


_RUST = "crates/execution/src/"
_NATIVE = "backends/cudf/src/"
# Every stage cugeo-geometry-query emits, by the bucket its time belongs to. The engine's top-level stages (read, wkb,
# operator, other) do not overlap: their times and the engine's own unattributed time sum to end_to_end. The
# operator stage times its native execution less input advance, the time it spends pulling streamed chunks, and
# reports that advance apart; the parquet_read and wkb_decode stages of those chunks run inside it, so `advance`
# overlaps `read` and `wkb` and is not part of the partition. `nested` stages are timed inside a top-level stage
# and `diagnostic` stages carry no time, so neither adds to a bucket. `other` is end_to_end less read, wkb and
# operator; its stages are listed so that a stage name missing from this table refuses instead.
PROFILE_SPANS = {
    "parquet_read": Span("read", (("read_ms", "elapsed_ms"),), _RUST + "native_grouped_request/projected_load.rs"),
    "scan_plan": Span("read", (("read_ms", "elapsed_ms"),),
                      _RUST + "native_grouped_request/parquet_scan.rs, native_grouped_request/registered_scan.rs",
                      untimed_events=True),
    "schema_discovery": Span("read", (("read_ms", "elapsed_ms"),), _RUST + "query_cli.rs"),
    "wkb_decode": Span("wkb", (("wkb_ms", "elapsed_ms"),), _RUST + "native_grouped_request/projected_load.rs"),
    "operator": Span("operator", (("operator_ms", "elapsed_ms"), ("advance_ms", "input_advance_ms")),
                     _NATIVE + "stage_executor.cpp"),
    "bootstrap": Span("other", (), _RUST + "query_cli.rs"),
    "context_create": Span("other", (), _RUST + "query_cli.rs"),
    "context_release": Span("other", (), _RUST + "query_cli.rs"),
    "sql_compile": Span("other", (), _RUST + "file_query/adapter.rs, file_query/sql.rs"),
    "execution_context": Span("other", (), _RUST + "file_query/adapter.rs"),
    "execution_teardown": Span("other", (), _RUST + "file_query/adapter.rs"),
    "chunk_release": Span("other", (), _RUST + "native_grouped_request/streaming.rs"),
    "wkb_release": Span("other", (), _RUST + "native_grouped_request/projected_load.rs"),
    "host_export": Span("other", (), _RUST + "query_cli/session.rs"),
    "parquet_source_open": Span("nested", (), _NATIVE + "parquet_source.cpp"),
    "geopackage_open": Span("nested", (), _NATIVE + "geopackage_source.cpp"),
    "geopackage_read": Span("nested", (), _NATIVE + "geopackage_decode.cu"),
    "osm_pbf_source": Span("nested", (), _NATIVE + "osm_pbf_source.cpp"),
    "osm_pbf_read": Span("nested", (), _NATIVE + "osm_pbf_source.cpp"),
    "parquet_complete_read": Span("nested", (), _NATIVE + "parquet_source_complete_read.cpp"),
    "parquet_filtered_read": Span("nested", (), _NATIVE + "parquet_source_filtered_read.cpp"),
    "parquet_bbox_prune": Span("nested", (), _NATIVE + "parquet_source_filtered_read.cpp"),
    "schema_discovery_sources": Span("nested", (), _RUST + "native_grouped_request/runtime.rs"),
    "table_import": Span("nested", (), _RUST + "native_grouped_request/projected_load.rs"),
    "prepared_geometry": Span("nested", (), _RUST + "native_grouped_request/projected_load.rs"),
    "native_context_create": Span("nested", (), _NATIVE + "native_context_state.cpp"),
    "device_reserve": Span("nested", (), _NATIVE + "native_context_state.cpp"),
    "aggregate": Span("nested", (), _NATIVE + "stage_plan/stage_aggregate.cpp"),
    "region_reduction": Span("nested", (), _NATIVE + "stage_plan/stage_region_reduction.cpp"),
    "region_point_count": Span("nested", (), _NATIVE + "stage_plan/stage_region_point_count.cpp"),
    "knn_top_k_fast": Span("nested", (), _NATIVE + "stage_plan/stage_knn_group_bound_fast.cpp"),
    "partition_cache": Span("nested", (), _NATIVE + "partitioned_input.cpp"),
    "region_partitions": Span("nested", (), _NATIVE + "stage_executor.cpp"),
    "prepared_eviction": Span("nested", (), _RUST + "native_grouped_request/prepared.rs"),
    "device_memory": Span("diagnostic", (), _NATIVE + "native_context_state.cpp"),
    "pinned_host_fallback": Span("diagnostic", (), _NATIVE + "native_context_state.cpp"),
    "partition_fallback": Span("diagnostic", (), _RUST + "file_query/attempt.rs"),
    "partner_stream_fallback": Span("diagnostic", (), _RUST + "file_query/attempt.rs"),
    "reclaim_retry": Span("diagnostic", (), _RUST + "file_query/attempt.rs"),
    "native_program": Span("diagnostic", (), _RUST + "native_grouped_request/file_query_runtime.rs"),
    "prepared_plan": Span("diagnostic", (), _RUST + "native_grouped_request/warm.rs"),
    "select": Span("diagnostic", (), _RUST + "file_query/adapter.rs"),
    "strategies": Span("diagnostic", (), _NATIVE + "stage_executor.cpp"),
    "result_schema": Span("diagnostic", (), _RUST + "query_cli.rs"),
    "end_to_end": Span("total", (), _RUST + "query_cli.rs"),
}
ATTRIBUTION_TIMES = ("read_ms", "wkb_ms", "operator_ms", "advance_ms", "other_ms")


def attribute_profile(stderr: str) -> dict:
    """The profiled run's end_to_end time and its attribution in ms (ATTRIBUTION_TIMES): the sum of each
    PROFILE_SPANS time per column, and other_ms = e2e_ms - read_ms - wkb_ms - operator_ms, not clamped (a negative
    value shows spans that overlap). Raises BenchRefusal("profile") for a stage PROFILE_SPANS does not name, a span
    time that is not a finite nonnegative number, or a profile read_profile rejects."""
    profile = read_profile(stderr)
    if profile.error is not None:
        raise BenchRefusal("profile", f"the profiled run's profile is unreadable: {profile.error}")
    times = dict.fromkeys(ATTRIBUTION_TIMES, 0.0)
    for event in profile.other_stages:
        span = PROFILE_SPANS.get(event["stage"])
        if span is None or span.bucket == "total":
            raise BenchRefusal("profile", f"the profile has a stage {event['stage']!r} that PROFILE_SPANS does not "
                                          "map to a bucket")
        for column, field in span.times:
            value = event.get(field, 0.0 if span.untimed_events else None)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or value < 0:
                raise BenchRefusal("profile", f"stage {event['stage']!r} has no time {field}: {value!r}")
            times[column] += value
    times["other_ms"] = profile.e2e_ms - times["read_ms"] - times["wkb_ms"] - times["operator_ms"]
    return {"e2e_ms": round(profile.e2e_ms, 1)} | {column: round(value, 1) for column, value in times.items()}


def data_device(path: Path) -> str | None:
    """The /proc/diskstats name of the block device holding `path` (a /dev/mapper link resolves to its dm-N)."""
    found = storage(path)
    return Path(os.path.realpath(found["device"])).name if found else None


def device_read_bytes(device: str, diskstats: str | None = None) -> int | None:
    """Bytes read from `device` since boot: /proc/diskstats' sectors read (from the text `diskstats`, else the
    file), in its fixed 512-byte sectors; None when the device is not listed or the file cannot be read."""
    text = read_text(ROOTFS / "proc/diskstats") if diskstats is None else diskstats
    for line in (text or "").splitlines():
        fields = line.split()
        if len(fields) > 5 and fields[2] == device and fields[5].isdigit():
            return int(fields[5]) * 512
    return None


def tree_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def bench_run(args, out: Path, case: dict, scale: str, attempt: str, sx: str, env: dict, guard: Guard,
              timeout: int, device: str | None = None) -> dict:
    """One cold run of `case` at `scale` (`attempt` .<round> or .profiled) on route `args.route`: check_run, then
    run_case under `guard` (with --force-generic on the generic route; a bench directory holds one route, which
    its records name) with a fresh empty directory for each JIT_CACHES variable, removed after the run. Rewrites
    the run's record with its result and standard error relative to `out`, and returns its manifest entry: when the run's window was asked
    for, gpu_run's verdict (`guard`: "quiet", or the line with which it ended the run), host samples before the
    window and after the run, the memory right after the cache drop, the JIT caches' bytes after the run, the argv
    launched (`command`: gpu_run, GUARDED_RUN with the cache drop, and the scoped engine run) with the variables
    added to `env` for it (`environment`) and, with `device`, its bytes read right after the cache drop and after
    the run."""
    check_run(args)
    jit = out / "jit" / f"{scale}-{case['id']}{attempt}"
    shutil.rmtree(jit, ignore_errors=True)
    caches = {variable: jit / variable.lower() for variable in JIT_CACHES}
    for path in caches.values():
        path.mkdir(parents=True)
    before, started = host_sample(), dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
    try:
        meta = run_case(case, scale, out, Path(args.refs), args, sx,
                        env | {variable: str(path) for variable, path in caches.items()}, attempt,
                        with_case_options(case, scale, list(GENERIC_ARGS if args.route == "generic" else ())),
                        args.route, timeout, guard)
        jit_bytes = {variable: tree_bytes(path) for variable, path in caches.items()}
    finally:
        shutil.rmtree(jit, ignore_errors=True)
    engine = meta["engine"]
    prepared, launch, launch_env = engine.pop("prepared"), engine.pop("launch"), engine.pop("launch_env")
    reads_before = device_read_bytes(device, prepared["diskstats"]) if device and prepared else None
    reads_after = device_read_bytes(device) if device else None
    after = host_sample()
    engine |= {key: str(Path(engine[key]).relative_to(out)) for key in ("tsv", "err")}
    engine["cache_drop"] = None if prepared is None else {key: prepared[key] for key in ("status", "output")}
    record = f"runs/{scale}/{case['id']}{attempt}.meta.json"
    (out / record).write_text(json.dumps(meta, indent=1))
    entry = {"case": case["id"], "scale": scale, "started_utc": started,
             "guard": engine["interference"] or "quiet",
             "temperatures_before": before["temperatures"], "temperatures_after": after["temperatures"],
             "memory_before": memory_sample(prepared["meminfo"]) if prepared else None,
             "memory_after": after["memory"], "jit_cache_bytes": jit_bytes,
             "command": launch,
             "environment": {key: env[key] for key in ("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE",) if key in env}
             | {variable: str(path) for variable, path in caches.items()} | launch_env,
             "record": record}
    if device:
        entry |= {"device": device, "device_read_bytes_before": reads_before, "device_read_bytes_after": reads_after}
    return entry


def check_timed_types(out: Path, manifest: dict, case: dict, scale: str, profiled: dict) -> None:
    """Binds the record of each timed run of `case` at `scale` in this bench's `manifest` to the case's `profiled`
    run (`types_from`: its standard error relative to `out` and that file's sha256), and rewrites each one grading
    left unchecked with check_types on the result schema that run published (types_err)."""
    record = out / profiled["record"]
    err = Path(run_files(json.loads(record.read_text())["engine"], record)["err"])
    bound = {"err": str(err.relative_to(out)),
             "sha256": hashlib.sha256(err.read_bytes()).hexdigest() if err.is_file() else None}
    for entry in manifest["runs"]:
        if (entry["scale"], entry["case"]) != (scale, case["id"]):
            continue
        path = out / entry["record"]
        meta = json.loads(path.read_text()) | {"types_from": bound}
        if meta["status"] == "unchecked":
            source = types_err(meta, path)
            detail = meta["detail"].removesuffix(TYPES_UNCHECKED).removesuffix("; ")
            meta["status"], meta["detail"] = check_types(case, None if source is None else published_types(source),
                                                         detail)
        path.write_text(json.dumps(meta, indent=1))


def cmd_bench(args) -> int:
    """Times the selected cases cold (default the canonical q1 to q12; any case of the case table, on the default
    route or with --route generic). A run of any other case or of the generic route is not canonical (the
    manifest's `selection`), and a case whose reference is not cached is graded ref-unavailable, not refused. After preflight and the
    manifest, waits for the quiet-before condition (quiet_before), then per scale runs `--rounds` rounds of every case in query order (q1 to q12) with
    CUGEO_GEOMETRY_CUDF_QUERY_PROFILE unset and then, per case, one profiled run (CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1) with the data device's
    bytes read from /proc/diskstats; each is a bench_run: a fresh process in a gpu_run exclusive window under its
    quiet guard, right after the host's cache drop in that window. Writes OUT/manifest.json (each timed run's entry
    under `runs`, each profiled run's under `profiled`) and each run's record under
    OUT/runs/<scale>/<case>.<round|profiled>.meta.json, graded against the cached references without computing any;
    a timed run's result types are checked against its case's profiled run (check_timed_types).
    A run the guard ended is kept with status `invalid`. On a refusal it writes OUT/REFUSED with its line and
    returns BENCH_REFUSED."""
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases or list(BENCH_CASES))
    order = {cid: index for index, cid in enumerate(BENCH_CASES)}
    sx, env = engine_env(args.bin_dir, profile=False)
    _, profiled_env = engine_env(args.bin_dir, profile=True)
    timeouts = dict(item.split("=", 1) for item in args.timeout)
    manifest_path = out / "manifest.json"
    try:
        env = timed_env(env)
        cases.sort(key=lambda case: order.get(case["id"], len(order)))
        if unknown := [scale for scale in args.scale if not timeouts.get(scale, "").isdigit()]:
            raise BenchRefusal("config", f"no --timeout <scale>=<seconds> for {unknown}")
        limits = {scale: int(timeouts[scale]) for scale in args.scale}
        devices = {scale: data_device(data_root() / scale) for scale in args.scale}
        if unread := [scale for scale, device in devices.items()
                      if device is None or device_read_bytes(device) is None]:
            raise BenchRefusal("diskstats", f"/proc/diskstats has no reads of the device holding {unread}")
        guard, power = preflight(args, out)
        manifest = collect_manifest(args, cases, sx, env, power, limits)
        write_atomic(manifest_path, json.dumps(manifest, indent=1))
        if (problem := manifest_problem(manifest)) is not None:
            raise BenchRefusal("manifest", problem)
        manifest["quiet_before"] = quiet_before(args.quiet_wait)
        manifest["runs"], manifest["profiled"] = [], []
        write_atomic(manifest_path, json.dumps(manifest, indent=1))
        for scale in args.scale:
            for round_number in range(1, args.rounds + 1):
                for case in cases:
                    entry = bench_run(args, out, case, scale, f".{round_number}", sx, env, guard, limits[scale])
                    manifest["runs"].append({"round": round_number} | entry)
                    write_atomic(manifest_path, json.dumps(manifest, indent=1))
            for case in cases:
                entry = bench_run(args, out, case, scale, ".profiled", sx, profiled_env, guard, limits[scale],
                                  devices[scale])
                manifest["profiled"].append(entry)
                write_atomic(manifest_path, json.dumps(manifest, indent=1))
                check_timed_types(out, manifest, case, scale, entry)
    except BenchRefusal as refusal:
        (out / "REFUSED").write_text(f"{refusal}\n")
        print(refusal, flush=True)
        return BENCH_REFUSED
    finally:
        shutil.rmtree(out / "jit", ignore_errors=True)
    return 0


BENCH_COLUMNS = ("scale", "case_id", "round", "started_utc", "verdict", "status", "wall_ms", "scope_ms",
                 "launch_wall_ms", "e2e_ms", "buff_cache_before", "buff_cache_after", "rows", "ref_rows", "detail")
ATTRIBUTION_COLUMNS = ("scale", "case_id", "started_utc", "verdict", "status", "e2e_ms", *ATTRIBUTION_TIMES,
                       "device_read_bytes", "detail")
SUMMARY_COLUMNS = ("scale", "case_id", "route", "runs", "median_wall_ms", "min_wall_ms", "max_wall_ms", "profiled_e2e_ms",
                   *ATTRIBUTION_TIMES, "device_read_bytes", "excluded")
SPAN_LIMITS = ("The attribution comes from one more cold run per query, separate from the timed rounds, with "
               "`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`. Its spans are host-timed and come from an instrumented run whose "
               "synchronization adds time, so they explain the timed figure rather than partition it. `read_ms` (the "
               "Parquet read path: I/O, Parquet decoding and planning, not disk time alone), `wkb_ms` (WKB decoding), "
               "`operator_ms` (the query operator, less its input advance) and `other_ms` (the rest of the profiled "
               "`e2e_ms`: start-up, contexts, releases and time no stage covers; negative where spans overlap) sum to "
               "the profiled `e2e_ms`. `advance_ms` is the time the operator spends pulling its streamed input; the "
               "read and decode of those chunks run inside it, so it overlaps `read_ms` and `wkb_ms` and is not part "
               "of that sum. `device_read_bytes` is what the data's block device read during the profiled run, from "
               "`/proc/diskstats`, including any other reader of that device.")


def bench_verdict(meta: dict) -> str:
    """`verified` for a run whose answer matched the reference, `timing-only` for one that returned rows at a scale
    without a reference source or of a case outside the canonical queries whose reference is not cached,
    `unverified` for a canonical query's run that returned rows at a scale with a source but was not compared,
    else its status (wrong, unchecked, crash, hang, rejected, invalid): only verified and timing-only runs enter the
    summary."""
    if meta["status"] == "ok":
        return "verified"
    if meta["status"] == "ref-unavailable" and meta["engine"]["rc"] == 0:
        canonical = meta["case"]["family"] == "canonical"
        return "unverified" if canonical and meta["scale"] in REFERENCE_SCALES else "timing-only"
    return meta["status"]


def cmd_bench_report(args) -> int:
    """Writes OUT/results.tsv (one row per timed run), OUT/attribution.tsv (one row per profiled run: its e2e_ms,
    attribute_profile's times and the device's bytes read), OUT/summary.tsv (per scale and case: the median and range
    of the cold wall_ms over the runs bench_verdict admits beside the profiled run's attribution, and what was left
    out) and OUT/README.md from a finished bench run whose records `compare` graded. Refuses (BENCH_REFUSED, writing
    nothing) a run that refused, a manifest that lacks a field and a profile attribute_profile refuses. A sample the guard left absent (a run it ended before its cache drop
    finished) is an empty field. Returns 1 when a run is left out of the summary or a selected case, scale and
    round, or a profiled case and scale, has no run, else 0."""
    out = Path(args.out).resolve()
    if (out / "REFUSED").exists():
        print(f"bench-report: the run refused: {read_text(out / 'REFUSED')}; no summary")
        return BENCH_REFUSED
    manifest = json.loads(read_text(out / "manifest.json") or "{}")
    if (problem := manifest_problem(manifest, with_runs=True)) is not None:
        print(f"bench-report: REFUSE manifest: {problem}; no summary")
        return BENCH_REFUSED
    rows, failures, attribution = [], [], []
    try:
        for entry in manifest.get("profiled") or []:
            meta = json.loads((out / entry["record"]).read_text())
            verdict = bench_verdict(meta)
            reads = (entry["device_read_bytes_before"], entry["device_read_bytes_after"])
            times = (attribute_profile(read_text(Path(run_files(meta["engine"], out / entry["record"])["err"]))
                                       or "")
                     if verdict in ("verified", "timing-only") else {})
            attribution.append({"scale": entry["scale"], "case_id": entry["case"], "started_utc": entry["started_utc"],
                                "verdict": verdict, "status": meta["status"]}
                               | {column: times.get(column, "") for column in ("e2e_ms", *ATTRIBUTION_TIMES)}
                               | {"device_read_bytes": "" if None in reads else reads[1] - reads[0],
                                  "detail": meta["detail"].replace("\t", " ").replace("\n", " | ")[:300]})
            if not times:
                failures.append(f"FAIL {entry['scale']} {entry['case']} profiled: {verdict} {meta['detail'][:200]}")
    except BenchRefusal as refusal:
        print(f"bench-report: {refusal}; no summary")
        return BENCH_REFUSED
    for entry in manifest["runs"]:
        meta = json.loads((out / entry["record"]).read_text())
        engine = meta["engine"]
        verdict = bench_verdict(meta)
        process = engine.get("process_ms")
        rows.append({"scale": entry["scale"], "case_id": entry["case"], "round": entry["round"],
                     "started_utc": entry["started_utc"], "verdict": verdict, "status": meta["status"],
                     "wall_ms": "" if process is None else process,
                     "scope_ms": "" if process is None else round(engine["wall_ms"] - process, 1),
                     "launch_wall_ms": engine["wall_ms"],
                     "e2e_ms": "" if engine["e2e_ms"] is None else engine["e2e_ms"],
                     "buff_cache_before": ("" if entry["memory_before"] is None
                                           else entry["memory_before"]["buff_cache"]),
                     "buff_cache_after": entry["memory_after"]["buff_cache"],
                     "rows": "" if meta["rows"] is None else meta["rows"],
                     "ref_rows": "" if meta.get("ref_rows") is None else meta["ref_rows"],
                     "detail": meta["detail"].replace("\t", " ").replace("\n", " | ")[:300]})
        if verdict not in ("verified", "timing-only") or process is None:
            failures.append(f"FAIL {entry['scale']} {entry['case']} round {entry['round']}: {verdict} "
                            f"{meta['detail'][:200]}")
    selection = manifest["selection"]
    ran = {(row["scale"], row["case_id"], row["round"]) for row in rows}
    failures += [f"FAIL {scale} {cid} round {n}: no run" for scale in selection["scales"] for cid in selection["cases"]
                 for n in range(1, selection["rounds"] + 1) if (scale, cid, n) not in ran]
    profiled = {(row["scale"], row["case_id"]): row for row in attribution}
    failures += [f"FAIL {scale} {cid} profiled: no run" for scale in selection["scales"] for cid in selection["cases"]
                 if (scale, cid) not in profiled]
    summary = []
    for scale in selection["scales"]:
        for cid in selection["cases"]:
            mine = [row for row in rows if (row["scale"], row["case_id"]) == (scale, cid)]
            kept = sorted(row["wall_ms"] for row in mine if row["verdict"] in ("verified", "timing-only")
                          and row["wall_ms"] != "")
            attributed = profiled.get((scale, cid), {})
            excluded = [f"round {row['round']} {row['verdict']}" for row in mine
                        if row["verdict"] not in ("verified", "timing-only") or row["wall_ms"] == ""]
            if attributed and attributed["e2e_ms"] == "":
                excluded.append(f"profiled {attributed['verdict']}")
                attributed = {}
            summary.append({"scale": scale, "case_id": cid, "route": selection["route"], "runs": len(kept),
                            "median_wall_ms": round(statistics.median(kept), 1) if kept else "",
                            "min_wall_ms": kept[0] if kept else "", "max_wall_ms": kept[-1] if kept else "",
                            "profiled_e2e_ms": attributed.get("e2e_ms", "")}
                           | {column: attributed.get(column, "")
                              for column in (*ATTRIBUTION_TIMES, "device_read_bytes")}
                           | {"excluded": ", ".join(excluded)})
    host_config = json.loads(read_text(out / "host.json") or "null")
    try:
        readme = bench_readme(manifest, summary, failures, args.reproduce, host_config)
    except BenchRefusal as refusal:
        print(f"bench-report: {refusal}; no summary")
        return BENCH_REFUSED
    write_tsv(out / "results.tsv", BENCH_COLUMNS, rows)
    write_tsv(out / "attribution.tsv", ATTRIBUTION_COLUMNS, attribution)
    write_tsv(out / "summary.tsv", SUMMARY_COLUMNS, summary)
    (out / "README.md").write_text(readme)
    for failure in failures:
        print(failure)
    print(f"bench-report: {len(rows)} runs, {len(failures)} failing; wrote {out / 'README.md'}")
    return 1 if failures else 0


def bench_readme(manifest: dict, summary: list[dict], failures: list[str], reproduce: str | None,
                 host_config: dict | None = None) -> str:
    host, build, gpu, selection = manifest["host"], manifest["build"], manifest["gpu"], manifest["selection"]
    drop, quiet = manifest["cache_drop"], manifest["quiet_before"]
    started = min(entry["started_utc"] for entry in manifest["runs"])
    lines = [f"# Cold SpatialBench benchmark: {host['name']}, {manifest['commit']['sha'][:12]}", "",
             f"- Commit `{manifest['commit']['sha']}`, clean tree: {manifest['commit']['clean']}",
             f"- First run started {started} (UTC)",
             f"- Selection: {' '.join(selection['scales'])}; {' '.join(selection['cases'])}; {selection['rounds']} "
             f"rounds; route {selection['route']}"
             + ("" if selection["canonical"] else " (not the canonical benchmark: a partial selection, a case "
                                                  "outside q1 to q12 or the generic route)"),
             f"- Host: L4T `{host['l4t_release']}`, kernel `{host['kernel']}`, driver {host['driver']}, CUDA driver "
             f"{host['cuda_driver']}, power setup `{json.dumps(host['power'], sort_keys=True)}`, CPU "
             f"{host['cpu_model']} ({host['cpu_cores']} cores), memory {host['memory_bytes']} bytes",
             f"- GPU: {gpu['name']}, compute capability {gpu['compute_capability']}, {gpu['sm_count']} SMs, "
             f"{gpu['memory_bytes']} bytes, max clocks {gpu['max_clock_khz']} kHz graphics and "
             f"{gpu['max_memory_clock_khz']} kHz memory",
             f"- Build: {build['build_type']}, CUDA architectures {build['cuda_architectures']}, {build['cxx']}, "
             f"{build['rustc']}, nvcc `{build['nvcc']}`, CUDA {build['cuda_toolkit']}, libcudf {build['cudf']}, "
             f"RMM {build['rmm']}, CCCL {build['cccl']}, uv.lock sha256 {build['uv_lock_sha256']}",
             f"- Artifacts (SHA-256): "
             + ", ".join(f"{key.removesuffix('_sha256')} `{value}`" for key, value in build["artifacts"].items()),
             f"- Data: SpatialBench {manifest['data']['dataset']}, {len(manifest['data']['files'])} Parquet files, "
             "each SHA-256 in `manifest.json`",
             f"- Cache drop: `{shlex.join(drop['command'])}`; helper `{drop['helper']}`, SHA-256 "
             f"`{drop['helper_sha256']}`; operations: " + "; ".join(f"`{op}`" for op in drop["operations"]),
             f"- Quiet before round 1: waited {quiet['waited_seconds']} s; GPU utilization {quiet['gpu_utilization']}%,"
             f" CPUs {quiet['cpu_busy']:.1%} busy of {quiet['cpus']}",
             "", "## Method", "",
             "Every timed run is a fresh `cugeo-geometry-query` process with `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE` unset, in rounds of every "
             "query in order. Before each run the tree and the configured power fields are checked; then the host's "
             f"cache drop and, right after it, the run share one `{' '.join(manifest['guard']['wrapper'])}` window, "
             "which starts once the GPU is idle and ends the run (exit 86) when another process takes the GPU: such a "
             "run is kept as `invalid` and left out of the summary. Each run starts with fresh, empty "
             f"{' and '.join(f'`{name}`' for name in manifest['jit_caches']['variables'])} directories, so no "
             "JIT-compiled kernel survives between runs; `jit_cache_bytes` in `manifest.json` is what each run "
             "compiled into them. The job lock is held throughout.",
             "`wall_ms` is the time of the `cugeo-geometry-query` process from its start to its exit, measured inside its "
             "host-memory scope: CUDA initialization, reading the Parquet data and producing the result. "
             "`scope_ms` is the cost of starting that scope, recorded apart; `e2e_ms` is empty because the timed "
             "runs are not profiled. `buff_cache_before` is the host's page cache in bytes right after the cache "
             "drop, empty when the guard ended the run before the drop finished, and `buff_cache_after` just after the "
             "run. At SF1 to SF100 each run's answer is "
             "compared with the cached reference; SF1000 has none, so its runs are timing-only, as are the runs of "
             "a case outside q1 to q12 whose reference is not cached. A wrong, crashed, timed-out, rejected or invalid "
             "run, and at SF1 to SF100 an uncompared run of a canonical query, is kept in `results.tsv` and left out "
             "of the summary.", "",
             SPAN_LIMITS, ""]
    tables = {case["id"]: sorted(case["tables"].values()) for case in load_cases(list(selection["cases"]))}
    files = manifest["data"]["files"]
    for scale in selection["scales"]:
        lines += [f"## {scale}", "",
                  "| Query | Median wall ms | Range ms | Runs | Profiled e2e ms | Read ms | WKB ms | Operator ms | "
                  "Advance ms | Other ms | Device read MiB | Left out |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in (row for row in summary if row["scale"] == scale):
            timed = (f"{row['median_wall_ms']} | {row['min_wall_ms']} to {row['max_wall_ms']}" if row["runs"]
                     else " | ")
            read = row["device_read_bytes"]
            lines.append(f"| {row['case_id']} | {timed} | {row['runs']} | {row['profiled_e2e_ms']} | "
                         + " | ".join(str(row[column]) for column in ATTRIBUTION_TIMES)
                         + f" | {'' if read == '' else round(read / (1 << 20), 1)} | "
                         f"{row['excluded'] or ('none' if row['runs'] else 'no run')} |")
        lines += ["", f"Tables each query reads at {scale}, with their Parquet size:", ""]
        for cid in selection["cases"]:
            sizes = [(table, sum(entry["bytes"] for name, entry in files.items()
                                 if name == f"{scale}/{table}" or name.startswith(f"{scale}/{table}/")))
                     for table in tables[cid]]
            lines.append(f"- {cid}: " + ", ".join(f"{table} ({size / 1e6:.1f} MB)" for table, size in sizes))
        lines.append("")
    lines += ["## Failures", "", *(f"- {failure}" for failure in failures or ["none"]), ""]
    return "\n".join(lines + reproduction(manifest, reproduce, host_config))


# The options of a recorded bench command whose values are host paths, and the values the README's script gives
# them: its inputs, and the compilers of the env tools/build_native.sh creates under $BUILD.
BENCH_PLACEHOLDERS = {"--out": "$OUT", "--refs": "$REFS", "--nvcc": "$BUILD/env/bin/nvcc",
                      "--cxx": "$BUILD/env/bin/$(uname -m)-conda-linux-gnu-g++",
                      "--package-record": "$BUILD/evidence/cudf-candidate-package-record.json"}
SCRIPT_INPUTS = (("SRC", "the checkout's cugeo-geometry directory"),
                 ("BUILD", "an empty build directory"), ("OUT", "the output directory"),
                 ("REFS", "the reference cache directory, read and never computed"),
                 ("SPATIALBENCH_DATA", "the SpatialBench root"),
                 ("SEDONA_SPATIALBENCH", "the sedona-spatialbench checkout"),
                 ("CUGEO_GPU_LOCK_DIR", "the existing gpu_run lock directory the host's other GPU work shares "
                                        "(/var/tmp/cugeo-gpu-locks by default)"))


def reproduction(manifest: dict, reproduce: str | None, host_config: dict | None) -> list[str]:
    """The README's Reproduce section: the command `reproduce` that ran it, the host configuration `host_config`
    (credentials already removed), and one bash script that builds the commit with tools/build_native.sh and the
    gate's cugeo-geometry-query build, then runs the recorded bench command, its host paths replaced by the script's inputs."""
    command = ["uv", "run", "--no-project", "python", *manifest["command"][1:]]
    for index, word in enumerate(command[:-1]):
        if word in BENCH_PLACEHOLDERS:
            command[index + 1] = BENCH_PLACEHOLDERS[word]
    build, environment = manifest["build"], manifest["environment"]
    lines = ["## Reproduce", ""]
    if reproduce:
        lines += ["With the command that ran it, from a checkout of the commit, with the host configured as below:",
                  "", "```bash", reproduce, "```", ""]
    lines += ["By hand, on the same stock hardware, from a checkout of the commit:", "",
              "1. Configure the host. Install a cache-drop helper with the operations above, as the "
              "Cold benchmark section of `cugeo-geometry/tools/AGENTS.md` describes. The host configuration of "
              "this run, without credentials:", "", "```json",
              json.dumps(host_config, indent=1, sort_keys=True) if host_config else "not recorded", "```", "",
              f"2. Run this script with bash. The run resolved libcudf {build['cudf']}, RMM {build['rmm']}, "
              f"CCCL {build['cccl']} and CUDA {build['cuda_toolkit']}; `uv.lock` has SHA-256 "
              f"`{build['uv_lock_sha256']}`, and the artifacts' SHA-256 are in the header above. "
              "`tools/build_native.sh` creates the env under `$BUILD/env` from the repository's conda lock and "
              "builds libcugeo_geometry_cudf with it, recording the versions it resolved in "
              "`$BUILD/evidence/cudf-candidate-package-record.json`; cargo builds cugeo-geometry-query as the merge gate does. "
              "The script then runs the recorded bench command. Timeouts per run: "
              + ", ".join(f"{scale} {seconds} s" for scale, seconds in manifest["timeouts"].items())
              + "; each run's exclusive window is capped at "
              + ", ".join(f"{scale} {seconds} s" for scale, seconds in manifest["guard"]["cap_seconds"].items())
              + ". The run's environment: " + ", ".join(f"`{name}={value}`" for name, value in
                                                         sorted(environment.items()) if value) + ".", "",
              "```bash",
              "# Inputs, set in the environment:",
              *(f"#   {name}: {meaning}" for name, meaning in SCRIPT_INPUTS),
              "#   SANITIZER (optional): the compute-sanitizer configure records",
              *(f': "${{{name}:?set {name}}}"' for name, _ in SCRIPT_INPUTS),
              'export CARGO_TARGET_DIR="$BUILD/cargo-target" SPATIALBENCH_DATA SEDONA_SPATIALBENCH CUGEO_GPU_LOCK_DIR',
              'cd "$SRC" || exit 1',
              f"tools/build_native.sh --prefix \"$BUILD\" --arch {shlex.quote(build['cuda_architectures'])} "
              '${SANITIZER:+--sanitizer "$SANITIZER"} env sdk manifest proj cudf || exit 1',
              "cargo build --release --locked -p cugeo-geometry-execution --features cudf-request,postgis "
              "--bin cugeo-geometry-query || exit 1",
              'CUGEO_GEOMETRY_QUERY="$CARGO_TARGET_DIR/release/cugeo-geometry-query" '
              'CUGEO_GEOMETRY_CUDF_LIBRARY="$BUILD/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so" \\',
              "  " + " ".join(f'"{word}"' if word.startswith("$") else shlex.quote(word) for word in command),
              "```", ""]
    return lines


def cmd_ref(args) -> None:
    """Compute or load every reference; exits 77 after one SKIP line when the checkout's reference engines'
    environment is absent, exits 1 naming SEDONA_SPATIALBENCH when it is unset and, before any reference, exits 1
    naming each engine version the environment runs that differs from its declaration (`check_environment`)."""
    root = sedona()
    if not (root / ".venv").is_dir():
        print(f"SKIP the reference engines' environment {root / '.venv'} is absent (uv sync in {root})")
        sys.exit(77)
    check_environment()
    refs = refs_dir(args, Path(args.out).resolve())
    for scale in args.scale:
        for case in load_cases(args.cases):
            t0 = time.monotonic()
            ref = reference(case, scale, refs, args.ref_timeout, True)
            print(f"{scale}\t{case['id']}\t{ref['status']}\t{time.monotonic() - t0:.1f}s\t"
                  f"{len(ref['rows']) if ref['status'] == 'ok' else ref['detail'][:200]}", flush=True)


# Families whose every differential subject must select the fused implementation or run the demand strategy, and
# the canonical cases that must select a fused implementation or run a strategy that reads demand: without this a
# case falling back to the generic plan would pass as same-plan. Options that take the fused implementation away by
# design (MUST_FUSE_OFF) skip both checks.
MUST_FUSE = {"Q12": "KNN_GROUP_BOUND"}
CANONICAL_FUSED = ("q2",)
MUST_FUSE_OFF = GENERIC_ARGS
DIFFERENTIAL_COLUMNS = ("scale", "case_id", "status", "default_selection", "generic_selection", "rows",
                        "default_e2e_ms", "generic_e2e_ms", "detail")


def last_plan(meta: dict) -> dict:
    events = meta.get("plans") or []
    return events[-1] if events else {"selection": "", "fused": None, "demand": None}


def generic_problem(default: dict, generic: dict) -> str | None:
    """Why a generic run fails the differential, or None: it selected a fused implementation or a strategy other
    than DEFAULT, a stage plan lacks one complete strategies record, its outcome against the reference is not ok,
    or its published result types differ from the default route's."""
    events = generic.get("plans") or []
    if not events or any(event["fused"] is None for event in events):
        return "the generic run published no select event with its fused implementations"
    if any(event["fused"] for event in events):
        return f"--force-generic selected a fused implementation: {last_plan(generic)['selection']}"
    if generic.get("strategies") is None:
        return "the generic run published no strategies event"
    if unproven_strategies(events):
        return "the generic run published no complete strategies record for a stage plan"
    if generic["strategies"]:
        return f"the generic run chose {', '.join(generic['strategies'])}, not DEFAULT"
    if generic["status"] != "ok":
        return f"generic route outcome {generic['status']}: {generic['detail']}"
    types = (published_types(default["engine"]["err"]), published_types(generic["engine"]["err"]))
    if None in types:
        missing = " and ".join(name for name, t in zip(("default", "generic"), types) if t is None)
        return f"no result_schema line published by the {missing} run: result types cannot be compared"
    if types[0] != types[1]:
        return f"published types default {types[0]} vs generic {types[1]}"
    return None


def fusion_problem(case: dict, default: dict, sx_args: list[str] | tuple[str, ...]) -> str | None:
    """Why the default route's plan breaks MUST_FUSE or CANONICAL_FUSED, or None."""
    if any(option in sx_args for option in MUST_FUSE_OFF):
        return None
    fused = last_plan(default)["fused"] or []
    family = MUST_FUSE.get(case["parent"])
    if family and family not in fused and family not in (last_plan(default).get("demand") or []):
        return f"the {case['parent']} family must select {family}: {last_plan(default)['selection']}"
    if case["id"] in CANONICAL_FUSED and not fused and not last_plan(default)["demand"]:
        return (f"canonical {case['id']} did not select a fused implementation or a demand strategy: "
                f"{last_plan(default)['selection']}")
    return None


def differential_row(case: dict, scale: str, default: dict | None, generic: dict | None, run_tier: str,
                     sx_args: list[str] | tuple[str, ...] = ()) -> dict:
    """One differential.tsv row. Status: `fused-compared` (the default route selected a fused implementation or
    a strategy other than DEFAULT, and the generic route matched the reference), `fused-deferred` (its generic
    route is in a later tier), `same-plan` (neither: both routes run the same program with the same strategies),
    `skipped` ([run] skip) or `FAIL`."""
    row = {k: "" for k in DIFFERENTIAL_COLUMNS} | {"scale": scale, "case_id": case["id"]}
    if default is not None:
        row |= {"default_selection": last_plan(default)["selection"],
                "default_e2e_ms": default["engine"]["e2e_ms"] or "", "rows": default.get("rows") or ""}
    need, detail = generic_need(case, scale, default, run_tier)
    status = {"run": "fused-compared", "deferred": "fused-deferred"}.get(need, need)
    if need == "run":
        if case["ref_engine"] == "none":
            status, detail = "FAIL", ("the default route selected a fused implementation or a strategy, but the "
                                      "case has no reference oracle (oracle = \"none\") to grade its "
                                      "forced-generic route")
        elif generic is None:
            status, detail = "FAIL", "the generic route did not run"
        else:
            row |= {"generic_selection": last_plan(generic)["selection"],
                    "generic_e2e_ms": generic["engine"]["e2e_ms"] or ""}
            problem = generic_problem(default, generic)
            status, detail = ("FAIL", problem) if problem else (status, generic["detail"])
    if status not in ("FAIL", "skipped") and (problem := fusion_problem(case, default, sx_args)):
        status, detail = "FAIL", problem
    return row | {"status": status, "detail": detail}


# The checked-in bucket each differential subject lands in, per scale. A case that silently moves bucket (a fused
# case falling back to the generic plan, a subject disappearing) would stop being compared without failing
# anything, so every change of bucket fails until the pins are updated on purpose.
DIFFERENTIAL_PINS = HERE / "differential_buckets.tsv"
DIFFERENTIAL_BUCKETS = {"fused-compared": "fused-compared", "fused-deferred": "fused-compared",
                        "same-plan": "same-plan", "skipped": "skipped"}
PIN_UPDATE_HINT = (f"if the change is intended, rerun with --update-pins (no --cases; it replaces the pins of the "
                   f"scales it runs) and commit {DIFFERENTIAL_PINS.relative_to(HERE.parents[1])} with the reason")


def read_pins(path: Path | None = None) -> dict[tuple[str, str], str]:
    path = path or DIFFERENTIAL_PINS
    pins = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line and not line.startswith("#") and not line.startswith("scale\t"):
                scale, case_id, bucket = line.split("\t")
                pins[(scale, case_id)] = bucket
    return pins


def write_pins(pins: dict[tuple[str, str], str], path: Path | None = None) -> None:
    path = path or DIFFERENTIAL_PINS
    lines = ["# Forced-generic differential buckets (run.py report --differential); regenerate with --update-pins.",
             "# fused-compared: the default route selects a fused implementation or a strategy other than DEFAULT,",
             "# and --force-generic under CUGEO_GEOMETRY_CUDF_STRATEGIES=default is graded against the reference; same-plan:",
             "# neither, so both routes run the same program with the same strategies;",
             "# skipped: [run] skip in case.toml.",
             "scale\tcase_id\tbucket"]
    lines += [f"{scale}\t{case_id}\t{bucket}" for (scale, case_id), bucket in sorted(pins.items())]
    path.write_text("\n".join(lines) + "\n")


def pin_failures(rows: list[dict], pins: dict[tuple[str, str], str], scales: list[str],
                 subjects: set[str], complete: bool) -> list[str]:
    """Bucket changes against the pins, for the rows of pinned subjects. With `complete` (the whole subject
    set was reported), also every pinned subject of a reported scale that produced no row and every unpinned
    subject."""
    failures = []
    seen = set()
    for r in rows:
        key = (r["scale"], r["case_id"])
        seen.add(key)
        if r["status"] == "FAIL" or r["case_id"] not in subjects:
            continue
        bucket = DIFFERENTIAL_BUCKETS[r["status"]]
        pinned = pins.get(key)
        if pinned is None:
            failures.append(f"{key[0]} {key[1]}: no pinned bucket (now {bucket})")
        elif pinned != bucket:
            failures.append(f"{key[0]} {key[1]}: bucket changed from {pinned} to {bucket}")
    if complete:
        for (scale, case_id), pinned in sorted(pins.items()):
            if scale in scales and (scale, case_id) not in seen:
                failures.append(f"{scale} {case_id}: pinned {pinned} but no longer a differential subject")
    return failures


def differential_report(out: Path, scales: list[str], cases: dict[str, dict], *, update_pins: bool,
                        complete: bool, sx_args: list[str] | tuple[str, ...], run_tier: str) -> list[str]:
    """Writes OUT/differential.tsv, one differential_row() per subject of `cases` per scale, and returns the
    gate failures: every FAIL row and every bucket change against the pins. --update-pins (only with
    `complete` and the default options) rewrites the pins of `scales` instead of checking them."""
    subjects = {cid for cid, c in cases.items() if differential_subject(c)}
    rows = []
    for scale in scales:
        defaults, generics = latest_metas(out, scale), latest_metas(route_root(out, "generic"), scale)
        for route, metas in [('default', defaults), ('generic', generics)]:
            for cid, meta in metas.items():
                if cid in cases:
                    path = route_root(out, route) / 'runs' / scale / f"{cid}{meta.get('attempt', '')}.meta.json"
                    refresh_defect_meta(meta, cases[cid], path)
        rows += [differential_row(cases[cid], scale, defaults.get(cid), generics.get(cid), run_tier, sx_args)
                 for cid in sorted(subjects)]
    write_tsv(out / "differential.tsv", DIFFERENTIAL_COLUMNS, rows)
    print_counts(rows, "status")
    print(f"wrote {out / 'differential.tsv'} ({len(rows)} rows)")
    failures = [f"FAIL {r['scale']} {r['case_id']} (differential): {str(r['detail'])[:300]}"
                for r in rows if r["status"] == "FAIL"]
    if not rows:
        failures.append(f"FAIL differential: no subject at scales {scales} ({len(subjects)} subjects)")
    if update_pins:
        if not complete:
            sys.exit("--update-pins needs the full subject set (no --cases)")
        if sx_args:
            sys.exit("--update-pins pins the default options (no --sx-arg)")
        if not failures:
            kept = {k: v for k, v in read_pins().items() if k[0] not in scales}
            write_pins(kept | {(r["scale"], r["case_id"]): DIFFERENTIAL_BUCKETS[r["status"]] for r in rows})
            print(f"pins updated: {DIFFERENTIAL_PINS}; review and commit the diff")
        return failures
    if sx_args:
        print(f"pins not checked: --sx-arg {' '.join(sx_args)}")
        return failures
    pinned = pin_failures(rows, read_pins(), scales, subjects, complete)
    if pinned:
        print(f"{len(pinned)} differential bucket(s) differ from {DIFFERENTIAL_PINS}; {PIN_UPDATE_HINT}")
    return failures + [f"PIN FAIL {failure}" for failure in pinned]


def cmd_differential(args) -> int:
    """The forced-generic differential on its own: runs the default route of every differential subject (every
    admitted case, or --cases) with references computed, then run --route generic, then report --gate
    --differential over those cases. Returns the number of gate failures. --sx-arg passes options to both
    routes; the pins describe the default options, so they are not checked then."""
    out = Path(args.out).resolve()
    subjects = [c for c in load_cases(args.cases) if args.cases or differential_subject(c)]
    if not subjects:
        sys.exit("no differential subject among the cases")
    for route in ROUTES:
        cmd_run(argparse.Namespace(out=args.out, refs=args.refs, bin_dir=args.bin_dir,
                                   cases=[c["id"] for c in subjects], scale=args.scale, timeout=args.timeout,
                                   ref_timeout=args.ref_timeout, no_ref=False, rerun=True, include_skipped=False,
                                   sx_arg=args.sx_arg, route=route, tier=args.tier))
    return report(out, args.scale, {c["id"]: c for c in subjects}, gate=True, differential=True,
                  update_pins=args.update_pins, complete=not args.cases, sx_args=args.sx_arg, run_tier=args.tier)


def pg_column_type(value_type: dict, identity: dict) -> str:
    data = value_type["data"]
    kind, detail = data["kind"], data.get("detail", {})
    schema, name = identity["schema"], identity["name"]
    if not schema or not name or "\0" in schema + name:
        raise ValueError("qualified source type must have nonempty identifiers without NUL")
    qualified = ".".join('"' + part.replace('"', '""') + '"' for part in (schema, name))
    if kind == "Decimal":
        return f"{qualified}({detail['precision']},{detail['scale']})"
    if kind == "Timestamp":
        precision = {"millisecond": 3, "microsecond": 6}[detail["unit"]]
        return f"{qualified}({precision})"
    return qualified


def join_sx_args(argv: list[str]) -> list[str]:
    """`--sx-arg VALUE` as `--sx-arg=VALUE`: argparse reads a separate value that starts with `-` as an option."""
    joined = []
    items = iter(argv)
    for item in items:
        if item == "--sx-arg":
            value = next(items, None)
            joined.append(item if value is None else f"--sx-arg={value}")
        else:
            joined.append(item)
    return joined


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--cases", nargs="*")
    p = sub.add_parser("run")
    p.add_argument("--scale", nargs="+", default=["sf1"])
    p.add_argument("--out", required=True)
    p.add_argument("--cases", nargs="*")
    p.add_argument("--bin-dir")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--ref-timeout", type=int, default=1200)
    p.add_argument("--refs", help="reference cache directory (default OUT/refs)")
    p.add_argument("--no-ref", action="store_true")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--include-skipped", action="store_true", help="also run cases whose [run] skip names the scale")
    p.add_argument("--sx-arg", action="append", default=[],
                   help="pass an option through to cugeo-geometry-query (e.g. --sx-arg --force-generic); repeatable")
    p.add_argument("--route", choices=ROUTES, default="default",
                   help="generic: run --force-generic where the default runs under --out selected a fused "
                        "implementation (into OUT/generic)")
    p.add_argument("--tier", choices=tiers.TIERS, help="the run's tier for [run] generic_tier "
                                                       f"(default ${tiers.ENVIRONMENT}, else merge)")
    p = sub.add_parser("ref")
    p.add_argument("--scale", nargs="+", default=["sf1"])
    p.add_argument("--out", required=True)
    p.add_argument("--refs", help="reference cache directory (default OUT/refs)")
    p.add_argument("--cases", nargs="*")
    p.add_argument("--ref-timeout", type=int, default=1200)
    p = sub.add_parser("compare")
    p.add_argument("--scale", nargs="+", default=["sf1"])
    p.add_argument("--out", required=True)
    p.add_argument("--refs", help="reference cache directory (default OUT/refs)")
    p.add_argument("--cases", nargs="*")
    p.add_argument("--ref-timeout", type=int, default=1200, help="for a LIMIT tie proof's larger reference query")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--scale", nargs="*")
    p.add_argument("--cases", nargs="*", help="grade only the selected cases; the gate also fails at a scale with a "
                                              "reference source where none was compared against a reference")
    p.add_argument("--output")
    p.add_argument("--gate", action="store_true", help="exit 1 when any row fails the gate (see the module doc)")
    p.add_argument("--differential", action="store_true",
                   help="also grade the forced-generic differential into OUT/differential.tsv")
    p.add_argument("--update-pins", action="store_true",
                   help=f"with --differential: rewrite {DIFFERENTIAL_PINS.name} for the reported scales")
    p.add_argument("--tier", choices=tiers.TIERS, help="the run's tier for [run] generic_tier "
                                                       f"(default ${tiers.ENVIRONMENT}, else merge)")
    p = sub.add_parser("differential")
    p.add_argument("--scale", nargs="+", default=["sf1"])
    p.add_argument("--out", required=True)
    p.add_argument("--refs", help="reference cache directory (default OUT/refs)")
    p.add_argument("--cases", nargs="*")
    p.add_argument("--bin-dir")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--ref-timeout", type=int, default=1200)
    p.add_argument("--tier", choices=tiers.TIERS, help="the run's tier for [run] generic_tier "
                                                       f"(default ${tiers.ENVIRONMENT}, else merge)")
    p.add_argument("--update-pins", action="store_true",
                   help=f"rewrite {DIFFERENTIAL_PINS.name} from this run instead of checking it")
    p.add_argument("--sx-arg", action="append", default=[],
                   help="pass an option through to cugeo-geometry-query on both routes (e.g. --sx-arg --unique-key "
                        "--sx-arg trip.t_tripkey); "
                        "repeatable; the pins are not checked, the MUST_FUSE families are")
    p = sub.add_parser("bench", help="time the canonical queries or any case cold (see cmd_bench)")
    p.add_argument("--scale", nargs="+", required=True, choices=("sf1", "sf10", "sf100", "sf1000"))
    p.add_argument("--out", required=True)
    p.add_argument("--cases", nargs="*", help=f"cases (default the canonical {' '.join(BENCH_CASES)})")
    p.add_argument("--route", choices=ROUTES, default="default",
                   help="generic: run --force-generic; the run is not canonical")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--timeout", action="append", default=[], metavar="SCALE=S", help="seconds per run at a scale")
    p.add_argument("--refs", required=True, help="reference cache directory; read, never computed")
    p.add_argument("--bin-dir")
    p.add_argument("--host", required=True, help="the host's configured name")
    p.add_argument("--commit", required=True, help="the 40-hex commit the checkout must be, clean")
    p.add_argument("--cache-drop", default="", help="the host's cache-drop command, run before every run")
    p.add_argument("--power", default="", help="the host's configured power setup, a JSON object")
    p.add_argument("--build-type", required=True)
    p.add_argument("--cuda-architectures", required=True)
    p.add_argument("--cxx", required=True)
    p.add_argument("--nvcc", required=True)
    p.add_argument("--package-record", required=True,
                   help="the build's evidence/cudf-candidate-package-record.json, whose versions the manifest records; "
                        "the phase0-candidate-manifest.json beside it gives the artifact identities")
    p.add_argument("--quiet-wait", type=float, default=QUIET_SECONDS,
                   help="seconds to wait for the quiet-before condition before round 1")
    p.set_defaults(no_ref=True, ref_timeout=0)
    p = sub.add_parser("bench-report", help="grade summary and README of a finished bench run")
    p.add_argument("--out", required=True)
    p.add_argument("--reproduce", help="the command the README gives to reproduce the run")
    args = ap.parse_args(join_sx_args(sys.argv[1:] if argv is None else argv))
    commands = {"differential": cmd_differential, "list": cmd_list, "run": cmd_run,
                "ref": cmd_ref, "compare": cmd_compare, "report": cmd_report, "bench": cmd_bench,
                "bench-report": cmd_bench_report}
    try:
        failures = commands[args.cmd](args)
    except ScopeFailure as failure:
        print(f"infrastructure failure: {failure}; the grade stops here and records no further case",
              file=sys.stderr, flush=True)
        sys.exit(INFRASTRUCTURE_EXIT)
    if args.cmd in ("report", "differential") and failures:
        sys.exit(1)
    if args.cmd in ("bench", "bench-report"):
        sys.exit(failures)


if __name__ == "__main__":
    main()
