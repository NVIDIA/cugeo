# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grade ordinary native GeoPackage sources against complete independent GDAL rows."""
import importlib.util
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile

try:
    from geopackage import oracle
except ModuleNotFoundError as error:
    if error.name != "osgeo": raise
    print("SKIP GeoPackage oracle requires GDAL Python bindings")
    raise SystemExit(77)


PREFIX = sys.argv[3:]

def runs(executable, requests, env=None):
    """Yield each request's output lines from one driver process; print each file as it starts."""
    finished = 0
    with tempfile.TemporaryFile("w+") as errors, subprocess.Popen(
            [*PREFIX, str(executable)], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
            env=env) as process:
        try:
            process.stdin.write("".join("\t".join(map(str, request)) + "\n" for request in requests))
            process.stdin.close()
        except BrokenPipeError:  # fail-open-ok: the driver's early exit is graded by its return code below
            pass
        for request in requests:
            print("file", Path(request[0]).name, *request[4:], flush=True)
            output = []
            for line in process.stdout:
                if line == "END\n": break
                output.append(line.rstrip("\n"))
            else:
                break
            finished += 1
            yield output
        rest = process.stdout.read()
        returncode = process.wait()
        errors.seek(0); stderr = errors.read()
    if returncode == 77:
        print("\n".join(output), rest, stderr); raise SystemExit(77)
    assert returncode == 0 and finished == len(requests), (
        Path(request[0]).name, returncode, output[-10:], rest[-1000:], stderr[-1000:])


def run(executable, path, mode="1", first=0, count="all", fields=(), layer="features", env=None):
    output, = runs(executable, [(path, layer, first, count, mode, *fields)], env)
    return output


def check(executable, path, *args, **kwargs):
    request, grade = plan(path, *args, **kwargs)
    output, = runs(executable, [request])
    return grade(output)


def plan(path, first=0, count=None, mode="1", fields=None, captured=None, rejected=()):
    """Return the driver request for a read graded against complete oracle rows, and its grader."""
    wanted, srid, crs, _ = oracle.expected(path) if captured is None else captured
    geometry = mode in ("1", "repeat", "admit")
    with sqlite3.connect(path) as db:
        names = [row[1] for row in db.execute('pragma table_info("features")')]
        geometry_name, local = db.execute("select column_name,srs_id from gpkg_geometry_columns where table_name='features'").fetchone()
    if fields is None: fields = [name for name in names if name != geometry_name]
    count = len(wanted) - first if count is None else count

    def grade(output):
        assert "PASS" in output and not any(line.startswith("STATUS ") for line in output), output[-10:]
        assert [line.split()[1:] for line in output if line.startswith("S ")] == [[str(srid), str(local), crs.encode().hex()]]
        nulls = {int(parts[1]): int(parts[2]) for line in output if line.startswith("Z ") for parts in [line.split()]}
        assert nulls == {i: sum(row[1 + names.index(name)] == "-" for row in wanted[first:first + count])
                         for i, name in enumerate(fields)}, nulls
        actual = {(int(parts[1]), int(parts[2])): parts[3] for line in output if line.startswith("V ") for parts in [line.split(" ", 3)]}
        expected = {}
        for column, name in enumerate(fields):
            for row, values in enumerate(wanted[first:first + count]):
                value = values[1 + names.index(name)]
                expected[column, row] = ("-" if value == "-" else struct.pack("<q", int(value[1:])).hex() if value[0] == "i" else value[1:])
        assert actual == expected, (path.name, first, count, list(actual.items())[:8], list(expected.items())[:8])
        if mode == "admit":
            assert [line for line in output if line.startswith("R ")] == [
                f"R {i} {int(int(row[0]) in rejected)}" for i, row in enumerate(wanted[first:first + count])], output
        if geometry:
            got = [line.split()[2] for line in output if line.startswith("G ")]
            target = [values[1 + names.index(geometry_name)] for values in wanted[first:first + count]]
            assert len(got) == len(target), (len(got), len(target))
            for a, b in zip(got, target, strict=True): assert oracle.geometry_equal("g" + a if a != "-" else a, b), (a[:100], b[:100])
            observed = [line.split()[2] for line in output if line.startswith("N ")]
            assert observed == ["-" if value == "-" else str(oracle.npoints(bytes.fromhex(value[1:]))) for value in target]
        if expected:
            mutated = dict(expected); key = next(iter(mutated)); mutated[key] = "not-an-oracle-value"
            try:
                assert actual == mutated
            except AssertionError:  # fail-open-ok: the control requires a comparator failure; else raises
                pass
            else:
                raise AssertionError("changed expected row passed")
        return count
    return (path, "features", first, count, mode, *fields), grade


def main():
    executable, case = Path(sys.argv[1]), sys.argv[2]
    with tempfile.TemporaryDirectory(prefix="gpkg-public-") as temporary:
        corpus = Path(temporary) / "corpus"; oracle.generate(corpus, 128)
        path = corpus / (case + ".gpkg")
        if case == "sanitize":
            check(executable, corpus / "mixed-512.gpkg", 0, 4, "repeat")
            check(executable, oracle.empty_envelope_file(corpus), mode="repeat")
            check(executable, oracle.wide_file(corpus, count=5, groups=1), mode="repeat")
            _, rejected_path, captured, rejected, fatal = next(oracle.rejected_geometry_files(corpus))
            assert fatal is None and rejected
            check(executable, rejected_path, mode="admit", captured=captured, rejected=rejected)
            print("PASS sanitized public GeoPackage read and released-source GPU consumer")
        elif case.startswith(("mixed-", "polygons-")):
            total = check(executable, path)
            total += check(executable, path, 1, 3, "repeat")
            total += check(executable, path, 0, 0)
            total += check(executable, path, 0, 1, "0", ["text", "fid"])
            if case == "mixed-4096":
                wide = oracle.wide_file(corpus, count=64, groups=4)
                total += check(executable, wide)
                check(executable, wide, 1, 3, "repeat")
                check(executable, wide, 0, 0)
                check(executable, wide, mode="0")
                with sqlite3.connect(wide) as db:
                    db.execute("update features set text_mixed_2=cast(x'ff' as text) where fid=4")
                assert "STATUS 23" in run(executable, wide, fields=["fid", "text", "text_mixed_2"])
                with sqlite3.connect(wide) as db:
                    db.execute("update features set integer_valid_2=x'00' where fid=4")
                assert "STATUS 25" in run(executable, wide, fields=["fid", "integer", "integer_valid_2"])
            print(f"PASS {case}: {total} full GDAL rows/ranges, zero rows, repeat use, released-source output and GPU NPoints")
        elif case == "capabilities":
            for name, path in oracle.capability_files(corpus):
                output = run(executable, path)
                assert "STATUS 25" in output, (name, output)
                if name == "extended-gpb":
                    projected = run(executable, path, mode="0", fields=["fid"])
                    assert "PASS" in projected and "V 0 0 0100000000000000" in projected, projected
                elif name != "trailing-field": check(executable, path, mode="0", fields=["fid"])
            output = run(executable, corpus / "mixed-512.gpkg", env=os.environ | {"GPKG_TEST_MAX_ROWS":"1"})
            assert "STATUS 4" in output, output
            print("PASS valid unsupported records/geometry, attribute-only unsupported-geometry projections and structured resource refusal")
        elif case == "invalid":
            def refused(name, code):
                def grade(output): assert f"STATUS {code}" in output, (name, code, output[-6:])
                return grade
            checks = [((path, "features", 0, "all", "1", "text"), refused(name, status))
                      for name, path, status in oracle.invalid_files(corpus)]
            for name, path, captured, rejected, fatal in oracle.rejected_geometry_files(corpus):
                if fatal is not None:
                    checks.append(((path, "features", 0, "all", "admit", "fid", "text"), refused(name, fatal)))
                    continue
                checks.append(((path, "features", 0, "all", "1", "fid", "text"), refused(name, 23)))
                checks.append(plan(path, mode="admit", captured=captured, rejected=rejected))
                for first in (0, len(captured[0]) - 1):
                    checks.append(plan(path, first, 1, "admit", captured=captured, rejected=rejected))
            for (_, grade), output in zip(checks, runs(executable, [request for request, _ in checks]), strict=True):
                grade(output)
            print("PASS separate malformed record/header/WKB and page/overflow guards")
        elif case == "changed":
            for mode in ("changed", "sidecar"):
                path = corpus / (mode + ".gpkg"); shutil.copyfile(corpus / "mixed-512.gpkg", path)
                output = run(executable, path, mode)
                assert "STATUS 23" in output, output
            for suffix in ("-wal", "-shm", "-journal"):
                path = corpus / "mixed-512.gpkg"; sidecar = Path(str(path) + suffix); sidecar.touch()
                assert "STATUS 23" in run(executable, path)
                sidecar.unlink()
            print("PASS sidecars before/after open and detected mutation")
        elif case == "crs":
            source = corpus / "mixed-4096.gpkg"
            for label, local, authority in (("local", 1004326, 4326), ("undefined", 0, 0), ("undefined-cartesian", -1, 0)):
                path = corpus / (label + ".gpkg"); shutil.copyfile(source, path)
                with sqlite3.connect(path) as db:
                    if authority:
                        db.execute("insert into gpkg_spatial_ref_sys select srs_name,?,organization,organization_coordsys_id,definition,description from gpkg_spatial_ref_sys where srs_id=4326", (local,))
                    db.execute("update gpkg_geometry_columns set srs_id=? where table_name='features'", (local,))
                    db.execute("update gpkg_contents set srs_id=? where table_name='features'", (local,))
                    db.execute("update features set shape=cast(substr(shape,1,4)||?||substr(shape,9) as BLOB) where shape is not null", (struct.pack("<i", local),))
                check(executable, path)
                assert "STATUS 30" in run(executable, path, "wrong-srid")
            check(executable, oracle.empty_envelope_file(corpus))
            print("PASS legacy EMPTY NaN envelopes in both byte orders; EPSG authority independent of local SRS ID, undefined CRS and SRID mismatch refusal")
        else: raise AssertionError(f"unknown case {case}")

if __name__ == "__main__": main()
