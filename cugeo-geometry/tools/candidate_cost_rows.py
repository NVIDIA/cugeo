#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Region-pair candidate cost rows, and the check of the ST_DWithin build rule.

Evidence writer and check. Owns
`backends/cuda/benchmarks/index-traversal/cost-model/rows.parquet`:
one row per timed cursor of `cugeo_geometry_cuda_candidate_cost_rows`
(`backends/cuda/benchmarks/index-traversal/candidate_cost_rows.cpp`),
carrying its run's driver attributes, derived properties, diagnostics, build
identity, context options and allocator configuration (`allocators`: none or
pooled-device), and the commit and isolation the ingest names.

    uv run --group benchmark python tools/candidate_cost_rows.py ingest \\
        --commit SHA --isolation exclusive|shared [--out PATH] LOG...
    ... check [--rows PATH] [--alpha A]

ingest: each LOG is the executable's stdout, read as one test, or a ctest JUnit XML
report (`ctest --output-junit`, which tools/run_all_suites.sh and the nightly
keep), read as one test per testcase with its system-out. A ctest run is read
through its JUnit report. Only tests whose output holds a COST_RUN line are
read; each such JUnit testcase must have status "run" and no `<failure>`, and
each such test's own output must hold no `FAIL` line. Other tests are ignored,
so a failed attempt that printed no run does not refuse its retry. A run
starts at a `COST_RUN key=value` line that follows its predecessor's rows; it
holds its run keys, one `COST_COLUMNS,...` line, its `COST_ROW,...` lines and
ends with `COST_DONE shapes=S rows=R`. Each row takes its own run's keys; a
log may hold several runs. Each run's source_sha256 must equal
`package_source_sha256` at `--commit`, the hash that commit's own
cmake/SourceIdentity.cmake gives, so a run whose package sources (the set
that file hashes) differ from those at `--commit`, whether built from
another commit or a dirty tree, is refused. Sources outside that set, the
benchmark's own among them, are not checked. The rows are added
to `--out` (created when absent), rewritten with zstd. Exit 1, writing
nothing, when a log has no run; a test holding a run did not pass or prints
a `FAIL` line; a run has no row, no COST_DONE, or a COST_DONE whose counts
differ from the shapes and rows read; a run key or column is missing,
unknown or repeated, a row has the wrong width or an unparsable value, or a
run's allocators is neither none nor pooled-device;
the package at `--commit` cannot be extracted or hashed; a run's
source_sha256 differs from the commit's; a row's forced strategy is not the
one that ran; a row's seed is not its shape name's FNV-1a; or a row repeats
one in the table or another log (same commit, build, device, driver,
allocators, grid, shape, strategy, regime and repetition): grids that share
a shape name share its corpus, so their runs time the same cell. Each refusal carries a code
(IngestError.code).

check: scores the build rule of `src/index/selection.h` against the rows.
A cell is one (allocators, device, operation, regime, shape) with rows forced
to the BVH and to packed STR; each strategy's time is the median t_total_ns
over every run and repetition of the cell. The rule picks packed STR in every warm cell
(the right index holds the overlay) and in a cold ST_DWithin cell when
q * alpha >= n, q being the shape's probe rows and n its right rows, and
the BVH in every other cold cell. alpha is `packed_str_build_alpha` as
selection.h states it, or `--alpha`. For each allocator configuration,
pooled-device first, and within it each device, operation and regime, it
prints the cell count, the sum of the picked strategy's times over the sum
of the faster one's (chosen/best), the worst cell's pick over the faster
with its shape, and each pick over 2x the faster.
The rule is graded on pooled-device cells only, because the rule is graded
on what the default production host pays: pooled-device is a private pool
per context with the properties cugeo-geometry-cudf gives its pool, trimmed before
each cold row and at the context's release (cost_allocators.hpp). Cells of
every other configuration are reported, not gated. Cold overlap cells are reported, not gated: the rule
runs the BVH there whatever it costs.
Exit 1 when no cell is read; no pooled-device cell is gated; a row's
allocators is neither none nor pooled-device; a cell lacks one of the two
strategies; a device's pooled-device cold ST_DWithin or warm chosen/best
(each operation) exceeds 1.05, or the device's KNOWN_MISSES bound; or a
shape's rows disagree on n, q, params, radius or key_relation.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "backends/cuda"
DEFAULT_OUT = SDK / "benchmarks/index-traversal/cost-model/rows.parquet"
SELECTION = SDK / "src/index/selection.h"
ISOLATION = ("exclusive", "shared")
# The allocator configurations a run records; check grades the rule on GRADED.
ALLOCATORS = ("none", "pooled-device")
GRADED = "pooled-device"

U64, I64, F64, STR = pa.uint64(), pa.int64(), pa.float64(), pa.string()
RUN_KEYS = {
    "memory_clock_rate_khz": U64, "global_memory_bus_width_bits": U64,
    "multiprocessor_count": U64, "max_threads_per_multiprocessor": U64, "l2_cache_bytes": U64,
    "bandwidth_bytes_per_second": U64, "lanes": U64, "l2_bytes": U64,
    "compute_capability": STR, "clock_rate_khz": I64, "fp32_fp64_ratio": I64,
    "persisting_l2_bytes": I64, "integrated": I64, "pageable_memory_access": I64,
    "concurrent_managed_access": I64, "numa_config": I64, "cooperative_launch": I64,
    "device_name": STR, "driver_version": I64, "source_sha256": STR, "build_sha256": STR,
    "cuda_compiler": STR, "other_compute_processes": I64, "owned_device_bytes": U64,
    "output_rows": U64, "grid": STR, "families": STR,
    "copy_bandwidth_bytes_per_second": U64, "allocators": STR,
}
ROW_COLUMNS = {
    "family": STR, "shape": STR, "params": STR, "seed": U64, "n": U64, "q": U64,
    "c_hat": F64, "k_hat": F64, "measured_k": U64, "emitted_pairs": U64, "operation": STR,
    "radius": F64, "key_relation": STR, "strategy_forced": STR, "strategy_ran": STR,
    "decline": STR, "regime": STR, "reuse_ordinal": U64, "rep": I64, "t_create_ns": U64,
    "t_total_ns": U64, "free_bytes": U64, "retained_bytes": U64, "call_peak_growth_bytes": U64,
}
INGEST = {"commit": STR, "isolation": STR}
SCHEMA = pa.schema([*INGEST.items(), *RUN_KEYS.items(), *ROW_COLUMNS.items()])
IDENTITY = ("commit", "build_sha256", "device_name", "driver_version", "allocators", "grid",
            "shape", "strategy_forced", "regime", "rep")


def seed_of(name: str) -> int:
    """64-bit FNV-1a of `name`'s UTF-8 bytes: cost_corpus.hpp's seed_of, the
    seed of the shape so named."""
    h = 0xcbf29ce484222325
    for byte in name.encode():
        h = ((h ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def disagreement(row: dict) -> str | None:
    """Why a row's shape name and seed disagree, or None: the seed is
    seed_of(name)."""
    shape, seed = row.get("shape"), row.get("seed")
    if not isinstance(shape, str):
        return f"shape {shape!r} is not a name"
    if seed != seed_of(shape):
        return f"seed {seed!r} is not {seed_of(shape)}, the FNV-1a of {shape}"
    return None


class IngestError(Exception):
    """An ingest refusal. `code` classifies it: "log" (a malformed or failed
    log or argument), "source-unreadable"
    (the package at --commit cannot be read from git, or lacks
    cmake/SourceIdentity.cmake), "cmake-unavailable" (no cmake on PATH),
    "source-identity-failed" (SourceIdentity.cmake failed or printed no
    hash) or "source-mismatch", which also sets `recorded` (the run's
    source_sha256) and `expected` (the commit's)."""

    def __init__(self, message: str, code: str = "log", recorded: str | None = None,
                 expected: str | None = None):
        super().__init__(message)
        self.code, self.recorded, self.expected = code, recorded, expected


def extract_package(sdk: Path, commit: str, into: Path) -> None:
    """Writes every file of the package at `sdk` as of `commit` into `into`,
    read from git objects, never the working tree. Raises
    IngestError("source-unreadable") when git cannot read the commit or a
    blob (a partial clone's `missing`), a path is not UTF-8, or an entry is
    not a regular file (a symlink or submodule, whose bytes git does not
    hold)."""
    listed = subprocess.run(["git", "-C", str(sdk), "ls-tree", "-r", "-z", commit, "--", "."],
                            capture_output=True)
    if listed.returncode:
        raise IngestError(f"package sources at {commit}: {listed.stderr.decode().strip()}",
                          "source-unreadable")
    blobs = []
    for entry in listed.stdout.split(b"\0")[:-1]:
        meta, _, raw = entry.partition(b"\t")
        mode, kind, oid = meta.split()
        try:
            path = raw.decode()
        except UnicodeDecodeError:
            raise IngestError(f"package source {raw!r} at {commit} is not a UTF-8 path",
                              "source-unreadable") from None
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise IngestError(f"package source {path} at {commit} is a {mode.decode()} "
                              f"{kind.decode()}, not a regular file", "source-unreadable")
        blobs.append((path, oid))
    shown = subprocess.run(["git", "-C", str(sdk), "cat-file", "--batch"], capture_output=True,
                           input=b"".join(oid + b"\n" for _, oid in blobs))
    if shown.returncode:
        raise IngestError(f"package sources at {commit}: {shown.stderr.decode().strip()}",
                          "source-unreadable")
    at = 0
    for path, _ in blobs:
        header_end = shown.stdout.index(b"\n", at)
        oid, kind, *size = shown.stdout[at:header_end].split()
        if kind != b"blob":
            raise IngestError(f"package source {path} at {commit}: git reports blob "
                              f"{oid.decode()} {kind.decode()}", "source-unreadable")
        target = into / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(shown.stdout[header_end + 1:header_end + 1 + int(size[0])])
        at = header_end + 1 + int(size[0]) + 1


SOURCE_IDENTITY_TIMEOUT = 600


def package_source_sha256(sdk: Path, commit: str) -> str:
    """The kernel_source_sha256 a configure of the package at `sdk` gives at
    `commit`: that commit's own cmake/SourceIdentity.cmake, run by `cmake -P`
    on the package extracted from git objects (extract_package) into a
    private temporary directory. Raises IngestError: "source-unreadable"
    from the extraction or when the commit has no
    cmake/SourceIdentity.cmake; "cmake-unavailable" without cmake on PATH or
    when it cannot be launched (any OSError); "source-identity-failed" when
    CMake exits nonzero, writes stdout, runs past SOURCE_IDENTITY_TIMEOUT
    seconds, or its stderr bytes are not exactly one ASCII
    `SOURCE=<64 lowercase hex>` line."""
    cmake = shutil.which("cmake")
    if cmake is None:
        raise IngestError("no cmake on PATH to run cmake/SourceIdentity.cmake", "cmake-unavailable")
    with tempfile.TemporaryDirectory(prefix="cugeo-source-identity-") as directory:
        package = Path(directory) / "package"
        extract_package(sdk, commit, package)
        script = package / "cmake/SourceIdentity.cmake"
        if not script.is_file():
            raise IngestError(f"commit {commit} has no cmake/SourceIdentity.cmake",
                              "source-unreadable")
        try:
            shown = subprocess.run([cmake, f"-DSOURCE_ROOT={package}", "-P", str(script)],
                                   capture_output=True, timeout=SOURCE_IDENTITY_TIMEOUT)
        except OSError as error:
            raise IngestError(f"cannot launch {cmake}: {error}", "cmake-unavailable") from None
        except subprocess.TimeoutExpired:
            raise IngestError(f"cmake/SourceIdentity.cmake at {commit} ran past "
                              f"{SOURCE_IDENTITY_TIMEOUT} s", "source-identity-failed") from None
    printed = re.fullmatch(rb"SOURCE=([0-9a-f]{64})\n", shown.stderr)
    if shown.returncode or shown.stdout or not printed:
        diagnostics = (shown.stderr or shown.stdout).decode(errors="replace").strip()[-2000:]
        raise IngestError(f"cmake/SourceIdentity.cmake at {commit} exited {shown.returncode}: "
                          f"{diagnostics}", "source-identity-failed")
    return printed[1].decode("ascii")


def value(text: str, kind: pa.DataType, where: str):
    if kind == STR:
        return text
    if text == "":
        if kind == I64:
            return None
        raise IngestError(f"{where}: empty value")
    try:
        return float(text) if kind == F64 else int(text)
    except ValueError:
        raise IngestError(f"{where}: {text!r} is not a number") from None


def tests(path: Path) -> list[tuple[str, bool | None, list[str]]]:
    """The (source, passed, lines) of each test a log holds; passed is None
    for plain stdout, which carries no outcome."""
    text = path.read_text()
    if not text.lstrip().startswith(("<?xml", "<testsuite")):
        return [(str(path), None, text.splitlines())]
    try:
        cases = ElementTree.fromstring(text).iter("testcase")
    except ElementTree.ParseError as error:
        raise IngestError(f"{path}: not JUnit XML: {error}") from None
    return [(f"{path}: testcase {case.get('name')}",
             case.get("status") == "run" and case.find("failure") is None,
             (case.findtext("system-out") or "").splitlines())
            for case in cases]


class Run:
    def __init__(self):
        self.keys: dict[str, str] = {}
        self.columns: list[str] | None = None
        self.rows: list[list[str]] = []
        self.done: str | None = None

    def started(self) -> bool:
        return self.columns is not None or bool(self.rows) or self.done is not None


def runs(source: str, lines: list[str]) -> list[Run]:
    out: list[Run] = []
    for line in lines:
        if line.startswith("COST_RUN "):
            if not out or out[-1].started():
                out.append(Run())
            key, _, text = line[len("COST_RUN "):].partition("=")
            if key in out[-1].keys:
                raise IngestError(f"{source}: run {len(out)} repeats run key {key}")
            out[-1].keys[key] = text
        elif line.startswith(("COST_COLUMNS,", "COST_ROW,", "COST_DONE")):
            if not out or out[-1].done is not None:
                raise IngestError(f"{source}: {line.split(',')[0].split()[0]} outside a run")
            run = out[-1]
            if line.startswith("COST_DONE"):
                run.done = line
            elif line.startswith("COST_COLUMNS,"):
                if run.columns is not None:
                    raise IngestError(f"{source}: run {len(out)} repeats COST_COLUMNS")
                run.columns = line.split(",")[1:]
            else:
                run.rows.append(line.split(",")[1:])
    return out


def read_run(source: str, run: Run) -> list[dict]:
    if not run.rows:
        raise IngestError(f"{source}: no COST_ROW line")
    for name, have, want in (("run key", set(run.keys), set(RUN_KEYS)),
                             ("column", set(run.columns or ()), set(ROW_COLUMNS))):
        if have != want:
            raise IngestError(f"{source}: {name}s missing {sorted(want - have)}, "
                              f"unknown {sorted(have - want)}")
    columns = run.columns
    if len(set(columns)) != len(columns):
        raise IngestError(f"{source}: a column repeats")
    shared = {key: value(run.keys[key], kind, f"{source}: {key}") for key, kind in RUN_KEYS.items()}
    if shared["allocators"] not in ALLOCATORS:
        raise IngestError(f"{source}: allocators {shared['allocators']!r} is not one of "
                          f"{', '.join(ALLOCATORS)}")
    out = []
    for number, fields in enumerate(run.rows, 1):
        where = f"{source}: row {number}"
        if len(fields) != len(columns):
            raise IngestError(f"{where}: {len(fields)} fields for {len(columns)} columns")
        row = dict(shared)
        row.update({c: value(f, ROW_COLUMNS[c], f"{where}: {c}") for c, f in zip(columns, fields)})
        if row["strategy_forced"] != row["strategy_ran"]:
            raise IngestError(f"{where}: forced {row['strategy_forced']} but "
                              f"{row['strategy_ran']} ran")
        wrong = disagreement(row)
        if wrong:
            raise IngestError(f"{where}: {wrong}")
        out.append(row)
    read = f"COST_DONE shapes={len({row['shape'] for row in out})} rows={len(out)}"
    if run.done != read:
        raise IngestError(f"{source}: the run ends with {run.done or 'no COST_DONE'}; "
                          f"its rows give {read}")
    return out


def read_log(path: Path, log=print) -> list[dict]:
    """The rows of every complete run in the passed tests of `path` that
    print one; logs each run's row count."""
    found = []
    for source, passed, lines in tests(path):
        if not any(line.startswith("COST_RUN ") for line in lines):
            continue
        if passed is False:
            raise IngestError(f"{source}: the test holding the run did not pass")
        failure = next((line for line in lines if line.startswith("FAIL")), None)
        if failure:
            raise IngestError(f"{source}: the run failed: {failure}")
        found += [(source, run) for run in runs(source, lines)]
    if not found:
        raise IngestError(f"{path}: no COST_RUN line")
    rows = []
    for number, (source, run) in enumerate(found, 1):
        rows += read_run(source, run)
        log(f"{source}: run {number}: {len(run.rows)} rows")
    return rows


def ingest(logs: list[Path], commit: str, isolation: str, out: Path, sdk: Path = SDK,
           log=print) -> int:
    """Adds the rows of `logs` to `out`; returns the number added."""
    if isolation not in ISOLATION:
        raise IngestError(f"unknown isolation {isolation!r}; expected exclusive or shared")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise IngestError(f"commit {commit!r} is not a full SHA-1")
    if not logs:
        raise IngestError("no log given")
    expected = package_source_sha256(sdk, commit)
    rows = pq.read_table(out).to_pylist() if out.exists() else []
    seen = {tuple(row[k] for k in IDENTITY) for row in rows}
    added = []
    for path in logs:
        for row in read_log(path, log):
            if row["source_sha256"] != expected:
                raise IngestError(f"{path}: the run's source_sha256 {row['source_sha256']} is not "
                                  f"{expected}, the package sources' at {commit}",
                                  "source-mismatch", row["source_sha256"], expected)
            row.update(commit=commit, isolation=isolation)
            identity = tuple(row[k] for k in IDENTITY)
            if identity in seen:
                raise IngestError(f"{path}: repeats the row of {dict(zip(IDENTITY, identity))}")
            seen.add(identity)
            added.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    pq.write_table(pa.Table.from_pylist(rows + added, schema=SCHEMA), partial, compression="zstd")
    partial.replace(out)
    return len(added)


# The build rule check.
RULE_STRATEGIES = ("binary_bvh", "packed_str")
ACCEPT_RATIO = 1.05
OVER_FACTOR = 2.0
# Devices held to a cold ST_DWithin chosen/best bound above ACCEPT_RATIO,
# with that bound. It applies only to the device's gated cells. An entry is
# the device's score at the declared alpha rounded up at the fourth decimal,
# with a comment naming the alpha and the allocator configuration.
KNOWN_MISSES: dict[str, float] = {}
ALPHA = re.compile(r"inline constexpr std::uint64_t packed_str_build_alpha = (\d+);")


class CheckError(Exception):
    """Rows or a selection.h the check cannot score."""


def declared_alpha(path: Path = SELECTION) -> int:
    """packed_str_build_alpha as `path` declares it; CheckError when it
    declares none."""
    found = ALPHA.findall(path.read_text())
    if len(found) != 1:
        raise CheckError(f"{path} declares packed_str_build_alpha {len(found)} times, not once")
    return int(found[0])


def groups(rows: list[dict], key) -> dict:
    out: dict = {}
    for row in rows:
        out.setdefault(key(row), []).append(row)
    return out


class Cell:
    def __init__(self, allocators: str, device: str, operation: str, regime: str, shape: str,
                 n: int, q: int, times: tuple):
        self.allocators = allocators
        self.device, self.operation, self.regime, self.shape = device, operation, regime, shape
        self.n, self.q = n, q
        self.times = times  # median t_total_ns of binary_bvh, of packed_str

    def packed(self, alpha: float) -> bool:
        return self.regime == "warm" or (self.operation == "dwithin" and self.q * alpha >= self.n)

    @property
    def gated(self) -> bool:
        """Whether the check holds the cell's group to a bound: every
        pooled-device warm cell and cold ST_DWithin cell; cold overlap cells
        and the cells of other configurations are reported."""
        return self.allocators == GRADED and (self.regime == "warm" or self.operation == "dwithin")


def rule_cells(rows: list[dict]) -> list[Cell]:
    """One cell per (allocators, device, operation, regime, shape) of the
    rows forced to the BVH or packed STR. Raises CheckError when no row is
    selected, a row's allocators is not one of ALLOCATORS, a cell lacks a
    strategy, or a shape's rows record more than one n and q, or more than
    one params, radius or key_relation: a shape name then names two corpora,
    and pooling them would score neither."""
    chosen = [r for r in rows if r["strategy_forced"] in RULE_STRATEGIES]
    if not chosen:
        raise CheckError("no row of the BVH or packed STR")
    unknown = {r.get("allocators") for r in chosen} - set(ALLOCATORS)
    if unknown:
        raise CheckError(f"rows record allocators {sorted(map(repr, unknown))}, not one of "
                         f"{', '.join(ALLOCATORS)}")
    out = []
    for (allocators, device, operation, regime, shape), part in sorted(groups(
            chosen, lambda r: (r["allocators"], r["device_name"], r["operation"], r["regime"],
                               r["shape"])).items()):
        if len({(r["n"], r["q"]) for r in part}) != 1:
            raise CheckError(f"{device}: {shape} rows record more than one n and q")
        for field in ("params", "radius", "key_relation"):
            if len({r[field] for r in part}) != 1:
                raise CheckError(f"{device}: {shape} rows record more than one {field}")
        by = groups(part, lambda r: r["strategy_forced"])
        missing = [s for s in RULE_STRATEGIES if s not in by]
        if missing:
            raise CheckError(f"{device}: {allocators} {operation} {shape} {regime} has no "
                             f"{', '.join(missing)} row")
        out.append(Cell(allocators, device, operation, regime, shape, part[0]["n"], part[0]["q"],
                        tuple(statistics.median(r["t_total_ns"] for r in by[s])
                              for s in RULE_STRATEGIES)))
    return out


def rule_score(alpha: float, cells: list[Cell]) -> tuple[float, tuple, list]:
    """Sum of the rule's picks over the sum of the faster strategy's times,
    the (cell, pick over faster) of the worst pick, the first of equal ones
    in `cells`' order,
    and that pair of each pick over OVER_FACTOR times the faster."""
    chosen = best = 0.0
    worst = None
    over = []
    for c in cells:
        pick = c.times[1] if c.packed(alpha) else c.times[0]
        fastest = min(c.times)
        chosen += pick
        best += fastest
        if worst is None or pick / fastest > worst[1]:
            worst = (c, pick / fastest)
        if pick > OVER_FACTOR * fastest:
            over.append((c, pick / fastest))
    return chosen / best, worst, over


def check(rows: list[dict], alpha: float, log=print) -> bool:
    """Prints, under an `allocators <configuration>:` line for each
    configuration (pooled-device first), each device, operation and regime's
    score under q * alpha >= n, and returns False when a gated one exceeds
    its bound (the module docstring states which). Raises CheckError when no
    cell is gated."""
    if not (alpha > 0 and math.isfinite(alpha)):
        raise CheckError(f"alpha {alpha!r} is not positive and finite")
    cells = rule_cells(rows)
    if not any(c.gated for c in cells):
        raise CheckError(f"no {GRADED} cold ST_DWithin or warm cell: the rows hold no gated cell")
    passed = True
    log(f"rule q*{alpha:g} >= n")
    shown = None
    for (_, allocators, device, operation, regime), part in sorted(groups(
            cells, lambda c: (c.allocators != GRADED, c.allocators, c.device, c.operation,
                              c.regime)).items()):
        if allocators != shown:
            log(f"allocators {allocators}:")
            shown = allocators
        ratio, (worst, factor), over = rule_score(alpha, part)
        gated = part[0].gated
        log(f"  {device} {operation} {regime}: {len(part)} cells, chosen/best {ratio:.4f}, "
            f"worst {factor:.2f}x {worst.shape}, "
            f"{len(over)} over {OVER_FACTOR:g}x" + ("" if gated else ", not gated"))
        for c, factor in over:
            log(f"    {c.shape} {factor:.2f}x")
        bound = KNOWN_MISSES.get(device, ACCEPT_RATIO) if regime == "cold" else ACCEPT_RATIO
        if gated and ratio > bound:
            log(f"FAIL: {device}: {operation} {regime} {ratio:.4f} (at most {bound})")
            passed = False
    return passed


def load_rows(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist() if path.exists() else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("ingest", help="add cost-row logs to the Parquet table")
    command.add_argument("--commit", required=True)
    command.add_argument("--isolation", required=True)
    command.add_argument("--out", type=Path, default=DEFAULT_OUT)
    command.add_argument("logs", nargs="+", type=Path)
    command = commands.add_parser("check", help="score the ST_DWithin build rule on the rows")
    command.add_argument("--rows", type=Path, default=DEFAULT_OUT)
    command.add_argument("--alpha", type=float)
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            added = ingest(args.logs, args.commit, args.isolation, args.out)
            print(f"added {added} rows to {args.out}")
        else:
            alpha = declared_alpha() if args.alpha is None else args.alpha
            if not check(load_rows(args.rows), alpha):
                return 1
    except (IngestError, CheckError, OSError) as error:
        print(f"candidate_cost_rows: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
