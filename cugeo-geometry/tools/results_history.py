#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence writer: appends the results of gate runs to one Parquet history that DuckDB queries
(``results_history_query.py``).

    uv run --only-group history python tools/results_history.py ingest [--root DIR] [--host NAME] RUN_DIR...
    uv run --only-group history python tools/results_history.py backfill [--root DIR] [--host NAME] PLANNING

The history root is ``--root``, else ``$CUGEO_RESULTS_HISTORY``; without either the tool exits 2. It is a Parquet
dataset partitioned ``kind=<kind>/host=<host>/date=<yyyy-mm-dd>/`` (hive style; DuckDB reads the partition
values as columns), with one file per run and kind, named from the run ID. The date is the run's start in UTC.

A run directory is a gate run, ``<planning>/trains/<train>/<run>/`` beside ``<run>.summary`` and ``<run>.sha`` as
the train's ``run-gate.sh`` writes them, recognised by that layout and nothing else. Its host is ``--host``, else
``$CUGEO_RESULTS_HISTORY_HOST``, else this machine's host name; its run ID is ``<train>/<run>``.

Every row carries the run's ``run_id``, ``origin`` (``train``), ``area`` (the train), ``commit``, ``gpu_name``,
``compute_capability``, ``driver`` and ``cuda`` (NULL: a gate run records none), ``tier``, ``started_at`` and
``ended_at`` (UTC). A run starts when its ``<run>.sha`` and ends when its ``<run>.summary`` was last written. The
measured fields, by kind:

- ``spatialbench``: every column of ``tier2/results.tsv`` (numbers as DOUBLE or BIGINT, an empty cell NULL), its
  ``suite`` (that directory), and from the
  cugeo-geometry-query profile of the case's latest attempt, whose outcome the row reports, ``peak_device_bytes`` (the
  largest ``device_memory`` ``peak_bytes``), ``device_free_bytes`` and ``device_memory_limit_bytes`` (the
  ``bootstrap`` event's); NULL where the attempt has no profile, and the limit NULL where it ran under none. The row's ``e2e_ms`` is ``run.py report``'s: the fastest successful attempt.
- ``test``: one row per test of each ``<suite>.junit.xml`` (ctest's; its empty ``<testsuite tests="0"/>`` of a suite the
  summary records as failed has no rows) and each ``<suite>.tests.tsv`` (``tools/test_membership.py unittest``):
  ``suite``, ``test``, ``framework`` (``ctest`` or ``unittest``), ``status`` (``pass``, ``fail``, ``error``, ``skip``,
  ``notrun`` or ``disabled``), ``time_s`` (ctest only), ``labels``, ``test_tier`` and ``detail`` (a skip reason or the
  failure message's first 500 characters).
- ``gate``: one row per result line of the run's summary: ``suite``, ``status`` (``PASS``, ``FAIL`` or ``SKIP``),
  ``duration_s`` (from the line, or the run's ``timeline.tsv``), ``lane``, ``failure_class`` (``exit-<rc>``,
  ``skip``, ``skip-without-reason``, ``no-result``, ``unexpected-suite`` or ``lane-exit``; NULL for a pass),
  ``retried`` (the tests a ``TIMEOUT``
  or ``SANITIZER ATTACH RETRY`` line names, each once) and ``line``.

Ingesting a run replaces every file of that run, so a second ingest of the same run adds no rows. A run is identified by
its run ID on any host, so ingesting it with another ``--host`` moves it. Every file is converted and staged before the
history changes, and each is replaced by a rename; when a write fails, the run's prior files are restored and the error
ends the tool.
Fail closed: a directory not of that layout, a summary or ``timeline.tsv`` line it does not recognise, a summary without
a result line, a JUnit file that is not ctest's, with a testcase without a ctest status or with an unknown one, or
without a testcase (but the empty ctest form above), a ``results.tsv`` or ``tests.tsv`` whose header differs from the
producer's, a value that does not fit its column, an unparseable profile event, a commit that is not 40 hex, and a
summary whose ``tier2`` passed without its ``results.tsv`` each refuse the run (``REFUSE <run>: <reason>``) and write
nothing for it.

``backfill`` ingests every run under ``PLANNING/trains/*/``, prints one
``INGESTED``, ``REFUSE`` or ``IGNORED`` line per directory it found there (``IGNORED`` for a directory that is
not a run, such as a renamed log directory without its summary) and the row counts per kind. It only reads
PLANNING.

Exit status: 0 when every run was ingested; 1 when a run was refused; 2 for a usage or configuration error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
import xml.etree.ElementTree as ElementTree
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "spatialbench_generalization"))
from membership.records import CTEST_STATUSES  # noqa: E402
from membership.tables import Unreadable, read_table  # noqa: E402
from membership.unittests import RECORD_COLUMNS, RECORD_ROOT, UNITTEST_OUTCOMES  # noqa: E402
from run import RESULT_COLUMNS  # noqa: E402

SHA = re.compile(r"[0-9a-f]{40}")
DETAIL_LIMIT = 500

RUN_FIELDS = [
    ("run_id", pa.string()), ("origin", pa.string()), ("area", pa.string()), ("commit", pa.string()),
    ("gpu_name", pa.string()), ("compute_capability", pa.string()), ("driver", pa.string()), ("cuda", pa.string()),
    ("tier", pa.string()), ("started_at", pa.timestamp("us", tz="UTC")), ("ended_at", pa.timestamp("us", tz="UTC")),
]
DOUBLE_COLUMNS = ("e2e_ms", "wall_ms", "parent_e2e_ms", "parent_ratio", "ref_ms")
INT_COLUMNS = ("runs", "rows", "ref_rows")
SCHEMAS = {
    "spatialbench": pa.schema(RUN_FIELDS + [("suite", pa.string())] + [
        (column, pa.float64() if column in DOUBLE_COLUMNS else pa.int64() if column in INT_COLUMNS else pa.string())
        for column in RESULT_COLUMNS] + [
        ("peak_device_bytes", pa.int64()), ("device_free_bytes", pa.int64()),
        ("device_memory_limit_bytes", pa.int64())]),
    "test": pa.schema(RUN_FIELDS + [
        ("suite", pa.string()), ("test", pa.string()), ("framework", pa.string()), ("status", pa.string()),
        ("time_s", pa.float64()), ("labels", pa.list_(pa.string())), ("test_tier", pa.string()),
        ("detail", pa.string())]),
    "gate": pa.schema(RUN_FIELDS + [
        ("suite", pa.string()), ("status", pa.string()), ("duration_s", pa.float64()), ("lane", pa.string()),
        ("failure_class", pa.string()), ("retried", pa.list_(pa.string())), ("line", pa.string())]),
}

TRAIN_LINES = [
    (re.compile(r"tier (\S+); ctest labels .*; logs .*"), "tier"),
    (re.compile(r"PASS (\S+) \(([0-9]+) s\)"), "pass"),
    (re.compile(r"FAIL (\S+) rc=77 without a SKIP line log=\S+"), "skip-without-reason"),
    (re.compile(r"FAIL (\S+) rc=([0-9]+) log=\S+"), "fail"),
    (re.compile(r"SKIP (\S+): (.*) log=\S+"), "skip"),
    (re.compile(r"(?:TIMEOUT|SANITIZER ATTACH RETRY) (\S+) \(retried once\): (.*) log=\S+"), "retried"),
    (re.compile(r"FAIL lane (\S+) exited rc=([0-9]+)"), "lane-exit"),
    (re.compile(r"FAIL gate: required suite (\S+) skipped"), None),
    (re.compile(r"FAIL (\S+): no result \(.*\)"), "no-result"),
    (re.compile(r"FAIL (\S+): recorded but not in the expected suite list"), "unexpected-suite"),
    (re.compile(r"logs: .*"), None),
    (re.compile(r"gate: pass=[0-9]+ skip=[0-9]+ fail=[0-9]+ lanes=\S+"), None),
    (re.compile(r"gate: stopped before the lanes: .*"), None),
    (re.compile(r"all-suites=[0-9]+"), None),
    (re.compile(r"REFUSE \S+: .*"), None),
    (re.compile(r"gpu_run: .*"), None),
    # Lines of the gate's earlier drivers, still in old summaries.
    (re.compile(r"done"), None),
    (re.compile(r"descriptor-ctest=[0-9]+"), None),
]
TIMELINE_COLUMNS = ("suite", "lane", "start_s", "end_s", "result")


class Refused(Exception):
    """A run this tool does not recognise; nothing of it is written."""


def utc(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, timezone.utc)


def mtime(path: Path) -> datetime:
    return utc(path.stat().st_mtime)


class Run:
    """A recognised run directory: its identity, the fields every row carries, and its rows by kind."""

    def __init__(self, directory: Path, host: str, run_id: str, origin: str, fields: dict, summary: Path):
        self.directory, self.host, self.run_id, self.origin = directory, host, run_id, origin
        self.fields = {"run_id": run_id, "origin": origin} | fields
        self.summary = summary
        self.rows: dict[str, list[dict]] = {kind: [] for kind in SCHEMAS}

    @property
    def date(self) -> date:
        return self.fields["started_at"].date()


def recognise(directory: Path, host: str | None) -> Run:
    """The gate run of a directory; Refused otherwise."""
    directory = directory.resolve()
    if not directory.is_dir():
        raise Refused(f"{directory} is not a directory")
    summary = directory.parent / f"{directory.name}.summary"
    if not summary.is_file():
        raise Refused(f"{directory} is not a gate run (<run>/ beside <run>.summary)")
    return train_run(directory, summary, host)


def train_run(directory: Path, summary: Path, host: str | None) -> Run:
    sha_file = directory.parent / f"{directory.name}.sha"
    if not sha_file.is_file():
        raise Refused(f"{directory}: no {sha_file.name} beside its summary")
    commit = sha_file.read_text().strip()
    if not SHA.fullmatch(commit):
        raise Refused(f"{sha_file}: {commit!r} is not a 40-hex commit")
    fields = {"area": directory.parent.name, "commit": commit, "gpu_name": None, "compute_capability": None,
              "driver": None, "cuda": None, "tier": None, "started_at": mtime(sha_file), "ended_at": mtime(summary)}
    name = host or os.environ.get("CUGEO_RESULTS_HISTORY_HOST") or socket.gethostname()
    run = Run(directory, name, f"{directory.parent.name}/{directory.name}", "train", fields, summary)
    train_summary(run)
    return run


def train_summary(run: Run) -> None:
    timeline = {}
    path = run.directory / "timeline.tsv"
    if path.is_file():
        try:
            rows = read_table(path, TIMELINE_COLUMNS)
        except Unreadable as error:
            raise Refused(str(error)) from None
        for suite, lane, start, end, result in rows:
            if not (start.isdigit() and end.isdigit()) or result not in ("PASS", "FAIL", "SKIP"):
                raise Refused(f"{path}: unrecognised row for {suite}")
            timeline[suite] = (lane, float(int(end) - int(start)))
    rows: dict[str, dict] = {}
    for line in run.summary.read_text().splitlines():
        for pattern, meaning in TRAIN_LINES:
            match = pattern.fullmatch(line)
            if match:
                break
        else:
            raise Refused(f"{run.summary}: unrecognised summary line {line!r}")
        if meaning == "tier":
            run.fields["tier"] = match[1]
        elif meaning == "retried":
            retried = rows.setdefault(match[1], {"suite": match[1], "line": line}).setdefault("retried", [])
            retried += [test for test in match[2].split() if test not in retried]
        elif meaning is not None:
            suite = f"lane-{match[1]}" if meaning == "lane-exit" else match[1]
            lane, duration = timeline.get(suite, (None, None))
            if meaning == "pass":
                status, failure, duration = "PASS", None, float(match[2])
            elif meaning == "skip":
                status, failure = "SKIP", "skip"
            else:
                status, failure = "FAIL", f"exit-{match[2]}" if meaning == "fail" else meaning
            rows.setdefault(suite, {"suite": suite}).update(
                status=status, lane=lane, line=line, failure_class=failure, duration_s=duration)
    for suite, row in rows.items():
        if "status" not in row:
            raise Refused(f"{run.summary}: {suite} has a retry line but no result line")
        run.rows["gate"].append({"retried": None} | row)
    if not run.rows["gate"]:
        raise Refused(f"{run.summary}: no result line")


def junit_rows(path: Path, failed: set[str]) -> list[dict]:
    """The rows of a JUnit file; ctest's empty ``<testsuite tests="0"/>`` gives none when its suite is in
    ``failed`` (a selection that matched no test fails ctest) and is refused otherwise."""
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as error:
        raise Refused(f"{path}: {error}") from None
    if root.tag != "testsuite":
        raise Refused(f"{path}: root element {root.tag!r}, not a testsuite")
    suite = path.name.removesuffix(".junit.xml")
    cases = list(root.iter("testcase"))
    if not cases:
        if root.get("tests") == "0" and len(root) == 0 and suite in failed:
            return []
        raise Refused(f"{path}: no testcase")
    rows = []
    for case in cases:
        failure = next((child for child in case if child.tag in ("failure", "error")), None)
        skipped = case.find("skipped")
        if "status" not in case.attrib:
            raise Refused(f"{path}: {case.get('name')}: no ctest status")
        status = case.get("status")
        if status not in CTEST_STATUSES:
            raise Refused(f"{path}: {case.get('name')}: unknown ctest status {status!r}")
        status = {"run": "pass", "fail": "fail", "disabled": "disabled"}.get(
            status, "skip" if skipped is not None else "notrun")
        labels = [label for prop in case.iter("property") if prop.get("name") == "cmake_labels"
                  for label in prop.get("value", "").split(";") if label]
        name = case.get("name")
        time_s = float(case.get("time")) if case.get("time") else None
        detail = (skipped.get("message", "") if skipped is not None else
                  (failure.get("message") or failure.text or "") if failure is not None else "")
        tiers = [label.removeprefix("tier:") for label in labels if label.startswith("tier:")]
        rows.append({"suite": suite, "test": name, "framework": "ctest", "status": status, "time_s": time_s,
                     "labels": labels, "test_tier": tiers[0] if len(tiers) == 1 else None,
                     "detail": detail[:DETAIL_LIMIT] or None})
    return rows


def tests_tsv_rows(path: Path) -> list[dict]:
    if not path.read_text().startswith(RECORD_ROOT):
        raise Refused(f"{path}: the first line is not {RECORD_ROOT!r}")
    try:
        records = read_table(path, RECORD_COLUMNS)
    except Unreadable as error:
        raise Refused(str(error)) from None
    rows = []
    for test, tier, outcome, detail, *_ in records:
        if outcome not in UNITTEST_OUTCOMES:
            raise Refused(f"{path}: {test}: unknown outcome {outcome!r}")
        rows.append({"suite": path.name.removesuffix(".tests.tsv"), "test": test, "framework": "unittest",
                     "status": outcome, "time_s": None, "labels": [], "test_tier": tier,
                     "detail": None if detail == "-" else detail[:DETAIL_LIMIT]})
    return rows


def profile(err: Path) -> tuple[int | None, int | None, int | None]:
    """The largest device_memory peak_bytes and the bootstrap device_free_bytes and device_memory_limit_bytes
    (None when zero, the run having no limit) of a cugeo-geometry-query profile."""
    peaks, free, limit = [], None, None
    for line in err.read_text(errors="replace").splitlines():
        if '"cugeo_geometry_cudf_query_profile"' not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            raise Refused(f"{err}: unparseable profile event {line[:120]!r}") from None
        if event.get("stage") == "device_memory" and "peak_bytes" in event:
            peaks.append(int(event["peak_bytes"]))
        elif event.get("stage") == "bootstrap" and "device_free_bytes" in event:
            free = int(event["device_free_bytes"])
            limit = int(event.get("device_memory_limit_bytes", 0)) or None
    return (max(peaks) if peaks else None), free, limit


def latest_err(runs: Path, case_id: str) -> Path | None:
    """The .err of the case's latest attempt, ordered as run.py's attempt_order orders them."""
    attempts = []
    pattern = re.compile(rf"{re.escape(case_id)}(\.[0-9]+)?\.meta\.json")
    for meta_path in runs.glob(f"{case_id}*.meta.json") if runs.is_dir() else []:
        if pattern.fullmatch(meta_path.name):
            meta = json.loads(meta_path.read_text())
            attempts.append(((meta["started"], int(meta["attempt"][1:]) if meta.get("attempt") else 1),
                             runs / f"{case_id}{meta.get('attempt', '')}.err"))
    if not attempts:
        return None
    err = max(attempts)[1]
    return err if err.is_file() else None


def spatialbench_rows(results: Path) -> list[dict]:
    try:
        records = read_table(results, RESULT_COLUMNS)
    except Unreadable as error:
        raise Refused(str(error)) from None
    rows = []
    for record in records:
        row = {"suite": results.parent.name}
        for column, value in zip(RESULT_COLUMNS, record):
            try:
                row[column] = (None if value == "" else float(value) if column in DOUBLE_COLUMNS else
                               int(value) if column in INT_COLUMNS else value)
            except ValueError:
                raise Refused(f"{results}: {record[0]}: {column} {value!r} is not a number") from None
        err = latest_err(results.parent / "runs" / row["scale"], row["case_id"])
        row["peak_device_bytes"], row["device_free_bytes"], row["device_memory_limit_bytes"] = (
            profile(err) if err else (None, None, None))
        rows.append(row)
    return rows


def measure(run: Run) -> None:
    failed = {row["suite"] for row in run.rows["gate"] if row["status"] == "FAIL"}
    passed = {row["suite"] for row in run.rows["gate"] if row["status"] == "PASS"}
    for path in sorted(run.directory.glob("*.junit.xml")):
        run.rows["test"] += junit_rows(path, failed)
    for path in sorted(run.directory.glob("*.tests.tsv")):
        run.rows["test"] += tests_tsv_rows(path)
    results = run.directory / "tier2/results.tsv"
    if results.is_file():
        run.rows["spatialbench"] += spatialbench_rows(results)
    elif "tier2" in passed:
        raise Refused(f"{run.directory}: tier2 passed but tier2/results.tsv is missing")


def file_name(run_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", run_id)[:80]
    return f"{slug}-{hashlib.sha256(run_id.encode()).hexdigest()[:12]}.parquet"


def write(run: Run, root: Path) -> dict[str, int]:
    """Replaces the run's files under the history root; returns the rows written per kind.

    A run is identified by its run ID alone, so ingesting it under another host or date moves it. Every kind is
    converted (Refused when a value does not fit its column) and staged beside its target before any file of the
    history changes; each file is then replaced by a rename. When publication fails, the run's prior files are
    restored and the error is raised."""
    name = file_name(run.run_id)
    old = sorted(root.glob(f"kind=*/host=*/date=*/{name}"))
    tables = {}
    for kind, rows in run.rows.items():
        if rows:
            try:
                tables[kind] = pa.Table.from_pylist([row | run.fields for row in rows], schema=SCHEMAS[kind])
            except (OverflowError, pa.ArrowException) as error:
                raise Refused(f"{kind} rows do not fit the history's columns: {error}") from None
    staged = []
    try:
        for kind, table in tables.items():
            target = root / f"kind={kind}" / f"host={run.host}" / f"date={run.date.isoformat()}" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.append((target.with_name(f".{name}.{os.getpid()}.tmp"), target))
            pq.write_table(table, staged[-1][0])
        publish(staged, old)
    finally:
        for staging, _ in staged:
            staging.unlink(missing_ok=True)
    return {kind: len(rows) for kind, rows in run.rows.items()}


def publish(staged: list[tuple[Path, Path]], old: list[Path]) -> None:
    """Renames each staged file onto its target and removes the old files no target replaces; on an OSError,
    puts every old file back, removes the targets that had none, and raises."""
    backups, placed = {}, []
    try:
        for path in old:
            backup = path.with_name(f".{path.name}.{os.getpid()}.old")
            os.link(path, backup)
            backups[path] = backup
        for staging, target in staged:
            os.replace(staging, target)
            placed.append(target)
        for path in old:
            if path not in placed:
                path.unlink()
    except OSError:
        for path in placed:
            if path not in old:
                path.unlink(missing_ok=True)
        for path, backup in backups.items():
            # rename(2) does nothing when both names link one inode, so the backup may remain.
            os.replace(backup, path)
            backup.unlink(missing_ok=True)
        raise
    for backup in backups.values():
        backup.unlink()


def ingest(directory: Path, root: Path, host: str | None) -> dict[str, int]:
    run = recognise(directory, host)
    measure(run)
    return write(run, root)


def counts_text(counts: dict[str, int]) -> str:
    return " ".join(f"{kind}={counts.get(kind, 0)}" for kind in SCHEMAS)


def cmd_ingest(args, root: Path) -> int:
    status = 0
    for directory in args.runs:
        try:
            counts = ingest(Path(directory), root, args.host)
        except Refused as error:  # fail-open-ok: printed as REFUSE and the exit status is 1
            print(f"REFUSE {directory}: {error}")
            status = 1
            continue
        print(f"INGESTED {directory} {counts_text(counts)}")
    return status


def candidates(planning: Path) -> tuple[list[Path], list[tuple[Path, str]]]:
    """The run directories under PLANNING and the directories beside them that are not runs."""
    runs, ignored = [], []
    for train in sorted(planning.glob("trains/*")):
        if not train.is_dir():
            continue
        for entry in sorted(train.iterdir()):
            if not entry.is_dir():
                continue
            if (train / f"{entry.name}.summary").is_file():
                runs.append(entry)
            else:
                ignored.append((entry, f"not a gate run: no {entry.name}.summary beside it"))
    return runs, ignored


def cmd_backfill(args, root: Path) -> int:
    planning = Path(args.planning)
    if not (planning / "trains").is_dir():
        print(f"results_history: {planning} holds no trains/", file=sys.stderr)
        return 2
    runs, ignored = candidates(planning)
    totals = dict.fromkeys(SCHEMAS, 0)
    refused = 0
    for directory in runs:
        try:
            counts = ingest(directory, root, args.host)
        except Refused as error:  # fail-open-ok: printed as REFUSE and the exit status is 1
            print(f"REFUSE {directory}: {error}")
            refused += 1
            continue
        print(f"INGESTED {directory} {counts_text(counts)}")
        for kind, count in counts.items():
            totals[kind] += count
    for directory, why in ignored:
        print(f"IGNORED {directory}: {why}")
    print(f"backfill: runs={len(runs) - refused} refused={refused} ignored={len(ignored)} {counts_text(totals)}")
    return 1 if refused else 0




def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    top.add_argument("--root", help="the history root (default $CUGEO_RESULTS_HISTORY)")
    top.add_argument("--host", help="host of a gate run (default $CUGEO_RESULTS_HISTORY_HOST, else this machine)")
    sub = top.add_subparsers(dest="command", required=True)
    one = sub.add_parser("ingest", help="ingest run directories")
    one.add_argument("runs", nargs="+")
    every = sub.add_parser("backfill", help="ingest every run under a planning directory")
    every.add_argument("planning")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root = args.root or os.environ.get("CUGEO_RESULTS_HISTORY")
    if not root:
        print("results_history: no history root: pass --root or set CUGEO_RESULTS_HISTORY", file=sys.stderr)
        return 2
    return (cmd_ingest if args.command == "ingest" else cmd_backfill)(args, Path(root))


if __name__ == "__main__":
    sys.exit(main())
