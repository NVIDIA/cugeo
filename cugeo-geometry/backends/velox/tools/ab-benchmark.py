#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interleaved A/B timing of two cugeo-geometry-velox adapter builds, with a regression verdict.

Each build is an adapter build directory plus the library search path its
executables need. Every cell is validated on both builds before timing.

Query cells run `cugeo_geometry_velox_cudf_benchmark --benchmark ROWS REPS WIDTH WIDTH`
(batch rows = page rows = WIDTH) in a fresh process per build and round. The
timer is the benchmark's `query_ns`: task creation, execution, owned host
result consumption and destruction; it excludes input packing, registration,
plan construction and QueryCtx/budget binding. Iteration 0 is reported as the
first query in the process; iterations 1..REPS-1 are warm. Every measured query
checks its counts against the benchmark's independent oracle.

Process cells run a correctness executable (join, join contract, functions,
file composition) and time the whole process, CUDA context creation and
registration included. They detect collapse, not small changes.

Rounds alternate the build order (A,B then B,A). For each cell and build the
unit of evidence is one process: its warm median (query cells) or its wall
time (process cells). Every run records the other compute processes on the GPU
before and after it; a run is contended when any were present. `--quiet-wait`
waits, bounded, for no other compute process before each A/B pair.

Verdict per cell, on paired rounds (A and B of the same round, both runs with
the same contention state): ratio = B/A. INCONCLUSIVE with fewer than three
paired rounds; FAIL when the median ratio exceeds 1 + threshold, every paired
ratio exceeds 1 and there are at least five paired rounds (SUSPECT with three or
four: rerun that cell with more rounds); IMPROVED in the mirror case; PASS
otherwise. A cell B cannot run but A can also fails. Exit status 1 when any cell
fails, 3 when any is SUSPECT, 2 on run errors.
Per-build medians and min-max spreads are reported over all rounds and over
uncontended rounds; absolute numbers from contended rounds describe the other
tenant as much as the build.

`profile` captures one query cell per build under Nsight Systems and reports,
inside the `cugeo.query` NVTX ranges only: kernel time, memcpy/memset time and
bytes, and CUDA runtime/driver call counts, including allocation and
synchronization calls.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent
BENCH = "cugeo_geometry_velox_cudf_benchmark"
RESOURCE_ENV = "CUGEO_VELOX_BENCH_DEVICE_RESOURCE"
PROCESS_CELLS = {
    "join": ("cugeo_geometry_velox_cudf_join", []),
    "join_contract": ("cugeo_geometry_velox_cudf_join_contract", []),
    "functions": ("cugeo_geometry_velox_cudf_functions", []),
    "file": ("cugeo_geometry_velox_cudf_file", ["{fixtures}"]),
}
RESOURCES = ["cuda", "async", "pool"]
MATRICES = {
    "full": dict(rows=[4096, 65537, 1000000], widths=[4096, 65536], pinned=[0, 1048576],
                 resources=RESOURCES, short=True, processes=list(PROCESS_CELLS)),
    "quick": dict(rows=[65537, 1000000], widths=[65536], pinned=[1048576],
                  resources=RESOURCES, short=True, processes=list(PROCESS_CELLS)),
}
# Many short queries per process: per-query and per-session fixed costs dominate.
SHORT = dict(rows=64, width=64, pinned=1048576, repetitions=64)
GPU_FIELDS = ("name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,"
              "power.draw,utilization.gpu,memory.used,memory.total,pstate")


class Build:
    def __init__(self, name, adapter_build, library_path, fixed_resource=None):
        self.name = name
        self.fixed_resource = fixed_resource
        self.root = Path(adapter_build).resolve()
        self.library_path = library_path
        for executable in [BENCH] + [cell[0] for cell in PROCESS_CELLS.values()]:
            if not (self.root / executable).is_file():
                raise SystemExit(f"{name}: missing {self.root / executable}")

    def env(self, extra):
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = self.library_path
        for key in (RESOURCE_ENV, "LIBCUDF_PINNED_POOL_SIZE", "LIBCUDF_PINNED_POOL_MAX_SIZE"):
            env.pop(key, None)
        env.update(extra)
        return env

    def describe(self):
        bench = self.root / BENCH
        return {"name": self.name, "adapter_build": str(self.root),
                "fixed_resource": self.fixed_resource,
                "library_path": self.library_path,
                "benchmark_sha256": sha256(bench),
                "benchmark_mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(bench.stat().st_mtime))}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_state():
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}
    return {"gpu": dict(zip(GPU_FIELDS.split(","), (v.strip() for v in out.split(",")))),
            "compute_apps": [line.strip() for line in apps.splitlines() if line.strip()]}


class Cell:
    def __init__(self, kind, **spec):
        self.kind, self.spec = kind, spec

    @property
    def key(self):
        s = self.spec
        if self.kind == "query":
            reps = f" reps={s['repetitions']}" if "repetitions" in s else ""
            return f"query rows={s['rows']} width={s['width']} pinned={s['pinned']} mr={s['resource']}{reps}"
        return f"process {s['name']}"

    def env(self):
        s = self.spec
        if self.kind != "query":
            return {}
        return {RESOURCE_ENV: s["resource"], "LIBCUDF_PINNED_POOL_SIZE": str(s["pinned"]),
                "LIBCUDF_PINNED_POOL_MAX_SIZE": str(s["pinned"])}

    def command(self, build, mode, repetitions, fixtures):
        s = self.spec
        if self.kind == "query":
            repetitions = s.get("repetitions", repetitions)
            args = [str(s["rows"]), str(repetitions), str(s["width"]), str(s["width"])]
            return [str(build.root / BENCH), mode] + args
        executable, args = PROCESS_CELLS[s["name"]]
        return [str(build.root / executable)] + [a.format(fixtures=fixtures) for a in args]


def run(command, env, timeout):
    start = time.perf_counter_ns()
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    return done, time.perf_counter_ns() - start


def ran_resource(config, build):
    """Resource the process ran with: its configuration record, else the build's declared
    fixed mode, else cuda (benchmarks without the record hard-code cuda)."""
    if config:
        return config["device_resource"]
    return build.fixed_resource or "cuda"


def parse_query(stdout, cell, build):
    config, samples = None, []
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if record.get("velox_benchmark_config") == 1:
            config = record
        elif record.get("velox_benchmark") == 1:
            samples.append(record)
    resource = ran_resource(config, build)
    if resource != cell.spec["resource"]:
        return None, f"build ran device resource {resource!r}, cell requires {cell.spec['resource']!r}"
    return {"config": config, "samples": samples}, None


def reason(stderr):
    for line in stderr.splitlines():
        if line.startswith("Reason:"):
            return line[len("Reason:"):].strip()
    return stderr.strip().splitlines()[-1] if stderr.strip() else ""


def validate(builds, cells, fixtures, timeout, log):
    """Per build and cell: 'ok', 'unsupported' (the build cannot run the cell's resource
    mode) or 'failed' (validation error). Query cells run the exact small pair bag
    (7 rows, 2-row pages) and then one measured-mode query with the cell's configuration,
    which checks counts against the oracle and reports the resource actually used."""
    status = {}
    for build in builds:
        for cell in cells:
            jobs = []
            if cell.kind == "query":
                jobs.append([str(build.root / BENCH), "--validate-benchmark", "7", "1", "7", "2"])
                jobs.append(cell.command(build, "--benchmark", 1, fixtures)[:3] + ["1"] +
                            cell.command(build, "--benchmark", 1, fixtures)[4:])
            else:
                jobs.append(cell.command(build, None, 1, fixtures))
            outcome, detail = "ok", ""
            for command in jobs:
                done, wall = run(command, build.env(cell.env()), timeout)
                if done.returncode != 0:
                    outcome, detail = "failed", reason(done.stderr)
                elif cell.kind == "query" and "--benchmark" in command:
                    parsed, problem = parse_query(done.stdout, cell, build)
                    if problem:
                        outcome, detail = "unsupported", problem
                log({"phase": "validate", "build": build.name, "cell": cell.key, "command": command,
                     "returncode": done.returncode, "wall_ns": wall, "outcome": outcome,
                     "detail": detail, "stdout_tail": done.stdout[-2000:],
                     "stderr_tail": done.stderr[-2000:]})
                if outcome != "ok":
                    break
            status[(build.name, cell.key)] = (outcome, detail)
    return status


def summarize(values):
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def availability_verdict(sa, sb):
    """None when both builds ran the cell; otherwise the cell's verdict."""
    if sa == "ok" and sb == "ok":
        return None
    if sa == "ok":
        return "FAIL (B failed)" if sb == "failed" else "B-UNSUPPORTED"
    if sb == "ok":
        return "B-ONLY"
    return "NEITHER"


def paired(a, b):
    """B/A ratios over rounds where both ran with the same contention state."""
    return [b[r][0] / a[r][0] for r in sorted(set(a) & set(b)) if a[r][1] == b[r][1] and a[r][0]]


CONFIRM_ROUNDS = 5


def verdict(ratios, threshold):
    """With n paired rounds all on one side of 1, a no-change cell does that with
    probability 2^(1-n) (two-sided sign test): 1/4 at n=3, 1/16 at n=5. Below five
    rounds a consistent slowdown is SUSPECT, to be rerun for that cell alone."""
    if len(ratios) < 3:
        return "INCONCLUSIVE"
    middle = statistics.median(ratios)
    confirmed = len(ratios) >= CONFIRM_ROUNDS
    if middle > 1 + threshold and min(ratios) > 1:
        return "FAIL" if confirmed else "SUSPECT"
    if middle < 1 - threshold and max(ratios) < 1:
        return "IMPROVED" if confirmed else "SUSPECT-IMPROVED"
    return "PASS"


def foreign_apps():
    state = gpu_state()
    return state.get("compute_apps", [])


def wait_quiet(limit):
    deadline = time.monotonic() + limit
    while foreign_apps() and time.monotonic() < deadline:
        time.sleep(2)


def ms(value):
    return "-" if value is None else f"{value / 1e6:.2f}"


def spread(s):
    return "-" if not s else f"{ms(s['median'])} [{ms(s['min'])}-{ms(s['max'])}] n={s['n']}"


def table(results, names):
    a, b = names
    lines = [f"| cell | metric | {a} ms, all rounds | {b} ms, all rounds | {a} ms, quiet | {b} ms, quiet "
             "| paired B/A median [min-max] n | verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, metrics in results.items():
        if "availability" in metrics:
            av = metrics["availability"]
            detail = "; ".join(f"{n}: {av[n][0]} {av[n][1][-100:]}".strip() for n in names if av[n][0] != "ok")
            lines.append(f"| {key} | availability | {av[a][0]} | {av[b][0]} | | | - | {av['verdict']} ({detail}) |")
        for metric in ("warm", "first", "process"):
            if metric not in metrics:
                continue
            m = metrics[metric]
            r = m["ratios"]
            ratio = f"{statistics.median(r):.3f} [{min(r):.3f}-{max(r):.3f}] n={len(r)}" if r else "-"
            lines.append(f"| {key} | {metric} | {spread(m['all'].get(a))} | {spread(m['all'].get(b))} | "
                         f"{spread(m['quiet'].get(a))} | {spread(m['quiet'].get(b))} | {ratio} | {m['verdict']} |")
    return "\n".join(lines)


def cells_for(args):
    m = dict(MATRICES[args.matrix])
    for field in ("rows", "widths", "pinned", "resources", "processes"):
        value = getattr(args, field)
        if value is not None:
            m[field] = value
    if args.no_short:
        m["short"] = False
    cells = [Cell("query", rows=r, width=w, pinned=p, resource=mr)
             for r in m["rows"] for w in m["widths"] for p in m["pinned"] for mr in m["resources"]]
    if m["short"]:
        cells += [Cell("query", resource=mr, **SHORT) for mr in m["resources"]]
    cells += [Cell("process", name=name) for name in m["processes"]]
    return cells


def compare(args):
    fixed = dict(args.fixed_resource or [])
    builds = [Build(*spec, fixed_resource=fixed.get(spec[0])) for spec in args.build]
    if len(builds) != 2 or builds[0].name == builds[1].name:
        raise SystemExit("exactly two --build entries with distinct names are required")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    raw = (out / "raw.jsonl").open("x")

    def log(record):
        record["time"] = time.time()
        raw.write(json.dumps(record) + "\n")
        raw.flush()

    cells = cells_for(args)
    fixtures = out / "file-fixtures"
    if any(c.kind == "process" and c.spec["name"] == "file" for c in cells):
        subprocess.run([sys.executable, str(TOOLS / "file-fixture.py"), str(fixtures)], check=True,
                       stdout=subprocess.DEVNULL)
    environment = {"argv": sys.argv, "builds": [b.describe() for b in builds],
                   "matrix": [c.key for c in cells], "rounds": args.rounds,
                   "repetitions": args.repetitions, "thresholds": {
                       "warm": args.threshold, "first": args.first_threshold,
                       "process": args.process_threshold},
                   "gpu_start": gpu_state(), "host": dict(zip(("sysname", "nodename", "release", "version", "machine"), os.uname())),
                   "shared_gpu": True}
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    print(f"validating {len(cells)} cells on {len(builds)} builds", flush=True)
    status = validate(builds, cells, fixtures, args.timeout, log)
    environment["validation"] = {f"{b} | {c}": list(v) for (b, c), v in status.items()}
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    for (b, c), (outcome, detail) in status.items():
        if outcome != "ok":
            print(f"{b}: {c}: {outcome}: {detail}", flush=True)
    samples = {c.key: {b.name: {"warm": {}, "first": {}, "process": {}} for b in builds} for c in cells}
    errors = []
    for round_index in range(args.rounds):
        order = builds if round_index % 2 == 0 else builds[::-1]
        for cell in cells:
            if args.quiet_wait:
                wait_quiet(args.quiet_wait)
            for build in order:
                if status[(build.name, cell.key)][0] != "ok":
                    continue
                state = gpu_state() if args.record_gpu else {}
                command = cell.command(build, "--benchmark", args.repetitions, fixtures)
                done, wall = run(command, build.env(cell.env()), args.timeout)
                after = foreign_apps()
                contended = bool(state.get("compute_apps") or after)
                record = {"phase": "measure", "round": round_index, "build": build.name,
                          "cell": cell.key, "spec": cell.spec, "env": cell.env(), "command": command,
                          "returncode": done.returncode, "wall_ns": wall, "gpu": state.get("gpu"),
                          "foreign_apps_before": state.get("compute_apps"), "foreign_apps_after": after,
                          "contended": contended}
                bucket = samples[cell.key][build.name]
                if done.returncode != 0:
                    record["stderr_tail"] = done.stderr[-2000:]
                    errors.append((round_index, build.name, cell.key))
                elif cell.kind == "query":
                    parsed, problem = parse_query(done.stdout, cell, build)
                    if problem:
                        record["problem"] = problem
                        errors.append((round_index, build.name, cell.key))
                    else:
                        record.update(parsed)
                        query = [s["query_ns"] for s in parsed["samples"]]
                        bucket["first"][round_index] = (query[0], contended)
                        if len(query) > 1:
                            bucket["warm"][round_index] = (statistics.median(query[1:]), contended)
                else:
                    bucket["process"][round_index] = (wall, contended)
                log(record)
        print(f"round {round_index + 1}/{args.rounds} done", flush=True)
    environment["gpu_end"] = gpu_state()
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    return write_report(out, environment, [c.key for c in cells], status, samples, errors)


def analyze(names, keys, status, samples, thresholds):
    results = {}
    for key in keys:
        metrics = {}
        gate = availability_verdict(*(status[(n, key)][0] for n in names))
        if gate:
            metrics["availability"] = {"verdict": gate, **{n: list(status[(n, key)]) for n in names}}
        for metric in ("warm", "first", "process"):
            per = {n: samples[key][n][metric] for n in names}
            if not any(per.values()):
                continue
            ratios = paired(per[names[0]], per[names[1]])
            metrics[metric] = {
                "all": {n: summarize([v for v, _ in per[n].values()]) for n in names},
                "quiet": {n: summarize([v for v, c in per[n].values() if not c]) for n in names},
                "rounds": {n: {str(r): list(v) for r, v in per[n].items()} for n in names},
                "ratios": ratios, "verdict": gate or verdict(ratios, thresholds[metric])}
        results[key] = metrics
    return results


def write_report(out, environment, keys, status, samples, errors):
    names = [b["name"] for b in environment["builds"]]
    t = environment["thresholds"]
    results = analyze(names, keys, status, samples, t)
    (out / "summary.json").write_text(json.dumps({"results": results, "errors": errors}, indent=2) + "\n")
    rounds = {r for k in samples for n in samples[k] for m in samples[k][n].values() for r in m}
    report = [f"# A/B: {names[0]} vs {names[1]} (shared GPU)", "",
              f"GPU at start: {environment['gpu_start'].get('gpu')}", "",
              f"Rounds completed {len(rounds)} of {environment['rounds']}, repetitions per process "
              f"{environment['repetitions']}; thresholds warm {t['warm']:.0%}, first query "
              f"{t['first']:.0%}, process {t['process']:.0%}. FAIL = paired B/A median above 1 + "
              "threshold and every paired ratio above 1 with at least 5 pairs (3-4 pairs: SUSPECT); "
              "pairs need equal contention state; fewer than 3 pairs = INCONCLUSIVE. 'quiet' = runs with no other compute process on the GPU.", "",
              "Process cells run each build's executables in the resource mode they hard-code: " +
              ", ".join(f"{b['name']}={b.get('fixed_resource') or 'cuda'}" for b in environment["builds"]) +
              ".", "", table(results, names), ""]
    if errors:
        report += ["Run errors: " + json.dumps(errors), ""]
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))
    if errors:
        return 2
    verdicts = [m["verdict"] for r in results.values() for m in r.values()]
    if any(v.startswith("FAIL") for v in verdicts):
        return 1
    return 3 if "SUSPECT" in verdicts else 0


def report(args):
    """Rebuild summary.json and report.md from an interrupted or finished run's raw.jsonl."""
    out = args.run
    environment = json.loads((out / "environment.json").read_text())
    names = [b["name"] for b in environment["builds"]]
    keys = environment["matrix"]
    status = {(n, k): ("ok", "") for n in names for k in keys}
    samples = {k: {n: {"warm": {}, "first": {}, "process": {}} for n in names} for k in keys}
    errors = []
    for line in (out / "raw.jsonl").read_text().splitlines():
        record = json.loads(line)
        key, name = record["cell"], record["build"]
        if record["phase"] == "validate":
            if record.get("outcome", "ok") != "ok":
                status[(name, key)] = (record["outcome"], record.get("detail", ""))
            continue
        if record["returncode"] != 0 or record.get("problem"):
            errors.append((record["round"], name, key))
            continue
        bucket, r, c = samples[key][name], record["round"], record.get("contended", False)
        if "samples" in record:
            query = [q["query_ns"] for q in record["samples"]]
            bucket["first"][r] = (query[0], c)
            if len(query) > 1:
                bucket["warm"][r] = (statistics.median(query[1:]), c)
        else:
            bucket["process"][r] = (record["wall_ns"], c)
    return write_report(out, environment, keys, status, samples, errors)


QUERY_RANGES = """SELECT e.start, e.end FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id
WHERE COALESCE(e.text, s.value) = 'cugeo.query' AND e.end IS NOT NULL ORDER BY e.start"""


def in_ranges(table, ranges, connection, select):
    clauses = " OR ".join(f"(start >= {a} AND start < {b})" for a, b in ranges)
    return connection.execute(f"SELECT {select} FROM {table} WHERE {clauses}").fetchall()


def has_table(connection, name):
    return connection.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def profile_summary(database):
    connection = sqlite3.connect(database)
    ranges = connection.execute(QUERY_RANGES).fetchall()
    if not ranges:
        raise RuntimeError(f"{database}: no cugeo.query NVTX ranges")
    summary = {"queries": len(ranges), "query_range_ns": [b - a for a, b in ranges]}
    for label, sub in (("all", ranges), ("warm", ranges[1:])):
        if not sub:
            continue
        part = {"queries": len(sub), "range_ns": sum(b - a for a, b in sub)}
        kernels = connection.execute(
            "SELECT s.value, k.end - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.shortName = s.id WHERE " +
            " OR ".join(f"(k.start >= {a} AND k.start < {b})" for a, b in sub)).fetchall()
        by_kernel = {}
        for name, duration in kernels:
            entry = by_kernel.setdefault(name, [0, 0])
            entry[0] += 1
            entry[1] += duration
        part["kernel_launches"] = len(kernels)
        part["kernel_ns"] = sum(d for _, d in kernels)
        part["top_kernels"] = sorted(([n, c, t] for n, (c, t) in by_kernel.items()),
                                     key=lambda x: -x[2])[:12]
        if has_table(connection, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            rows = in_ranges("CUPTI_ACTIVITY_KIND_MEMCPY", sub, connection, "copyKind, bytes, end - start")
            kinds = {}
            for kind, size, duration in rows:
                entry = kinds.setdefault(str(kind), [0, 0, 0])
                entry[0] += 1
                entry[1] += size
                entry[2] += duration
            part["memcpy_by_kind"] = kinds
        if has_table(connection, "CUPTI_ACTIVITY_KIND_MEMSET"):
            rows = in_ranges("CUPTI_ACTIVITY_KIND_MEMSET", sub, connection, "end - start")
            part["memset"] = [len(rows), sum(r[0] for r in rows)]
        calls = {}
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if not has_table(connection, table):
                continue
            rows = connection.execute(
                f"SELECT s.value, r.end - r.start FROM {table} r JOIN StringIds s ON r.nameId = s.id WHERE " +
                " OR ".join(f"(r.start >= {a} AND r.start < {b})" for a, b in sub)).fetchall()
            for name, duration in rows:
                entry = calls.setdefault(name, [0, 0])
                entry[0] += 1
                entry[1] += duration
        part["api_calls"] = dict(sorted(calls.items(), key=lambda x: -x[1][1]))
        keys = ("alloc", "free", "synchron", "memcpy", "hostalloc", "hostregister", "mallochost")
        part["api_focus"] = {n: v for n, v in calls.items() if any(k in n.lower() for k in keys)}
        summary[label] = part
    return summary


def profile(args):
    build = Build(*args.build)
    cell = Cell("query", rows=args.rows, width=args.width, pinned=args.pinned, resource=args.resource)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    nsys = shutil.which("nsys")
    if not nsys:
        raise SystemExit("nsys not found")
    report = out / "profile"
    command = [nsys, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
               "--force-overwrite=false", "-o", str(report)] + \
        cell.command(build, "--benchmark", args.repetitions, None)
    environment = {"argv": sys.argv, "build": build.describe(), "cell": cell.key, "env": cell.env(),
                   "gpu_start": gpu_state(), "command": command}
    done, wall = run(command, build.env(cell.env()), args.timeout)
    (out / "stdout.txt").write_text(done.stdout)
    (out / "stderr.txt").write_text(done.stderr)
    if done.returncode != 0:
        print(done.stderr[-3000:], file=sys.stderr)
        return 2
    subprocess.run([nsys, "export", "--type", "sqlite", "-o", str(report) + ".sqlite",
                    str(report) + ".nsys-rep"], check=True, capture_output=True)
    summary = profile_summary(str(report) + ".sqlite")
    summary["benchmark_query_ns"] = [json.loads(line)["query_ns"] for line in done.stdout.splitlines()
                                     if line.startswith('{"velox_benchmark":')]
    environment["gpu_end"] = gpu_state()
    environment["wall_ns"] = wall
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    warm = summary.get("warm", summary["all"])
    print(json.dumps({"cell": cell.key, "queries": warm["queries"],
                      "per_query_range_ms": warm["range_ns"] / warm["queries"] / 1e6,
                      "per_query_kernel_ms": warm["kernel_ns"] / warm["queries"] / 1e6,
                      "per_query_kernel_launches": warm["kernel_launches"] / warm["queries"],
                      "api_focus_per_query": {k: [v[0] / warm["queries"], v[1] / warm["queries"] / 1e6]
                                              for k, v in warm["api_focus"].items()}}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="validate, then time two builds interleaved")
    c.add_argument("--build", nargs=3, action="append", required=True,
                   metavar=("NAME", "ADAPTER_BUILD", "LD_LIBRARY_PATH"))
    c.add_argument("--output", type=Path, required=True, help="new directory")
    c.add_argument("--matrix", choices=sorted(MATRICES), default="full")
    c.add_argument("--rows", type=int, nargs="+")
    c.add_argument("--widths", type=int, nargs="+")
    c.add_argument("--pinned", type=int, nargs="+")
    c.add_argument("--resources", nargs="+")
    c.add_argument("--processes", nargs="*", choices=sorted(PROCESS_CELLS))
    c.add_argument("--no-short", action="store_true", help="omit the many-short-queries cells")
    c.add_argument("--fixed-resource", nargs=2, action="append", metavar=("NAME", "MODE"),
                   help="device resource a build's executables hard-code when its benchmark "
                        "prints no configuration record; also labels its process cells")
    c.add_argument("--rounds", type=int, default=5)
    c.add_argument("--repetitions", type=int, default=8)
    c.add_argument("--threshold", type=float, default=0.05)
    c.add_argument("--first-threshold", type=float, default=0.10)
    c.add_argument("--process-threshold", type=float, default=0.10)
    c.add_argument("--timeout", type=int, default=900)
    c.add_argument("--no-record-gpu", dest="record_gpu", action="store_false")
    c.add_argument("--quiet-wait", type=int, default=0, metavar="SECONDS",
                   help="before each A/B pair, wait up to SECONDS for no other GPU compute process")
    r = sub.add_parser("report", help="rebuild report.md and summary.json from a run directory")
    r.add_argument("run", type=Path)
    p = sub.add_parser("profile", help="Nsight Systems capture of one query cell on one build")
    p.add_argument("--build", nargs=3, required=True, metavar=("NAME", "ADAPTER_BUILD", "LD_LIBRARY_PATH"))
    p.add_argument("--output", type=Path, required=True, help="new directory")
    p.add_argument("--rows", type=int, default=1000000)
    p.add_argument("--width", type=int, default=65536)
    p.add_argument("--pinned", type=int, default=1048576)
    p.add_argument("--resource", default="cuda")
    p.add_argument("--repetitions", type=int, default=4)
    p.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.command == "compare":
        if args.rounds < 3 or args.repetitions < 2:
            parser.error("at least 3 rounds and 2 repetitions (first + warm) are required")
        return compare(args)
    if args.command == "report":
        return report(args)
    return profile(args)


if __name__ == "__main__":
    sys.exit(main())
