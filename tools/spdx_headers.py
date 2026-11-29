#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""The NVIDIA SPDX header of every tracked source file: the merge gate's check and the pre-commit hook's fix.

  spdx_headers.py check [--root DIR]
  spdx_headers.py fix [--root DIR] [PATH ...]
  spdx_headers.py fix [--root DIR] --staged

Every tracked regular file in scope starts with these two lines, in its comment syntax, within its first lines:

  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

The copyright line may instead read `Copyright (c) YYYY-2026 ...` for a file that comes from an earlier NVIDIA
project and keeps its first year. The pair may follow the upstream notices of a mixed-origin file. A first line of
`SPDX-` text that holds no such pair, a copyright line of another year or holder form, one line without the other
and the two lines apart are malformed.

Scope: the tracked files of the repository that holds DIR (default: this script's repository) that git lists as
regular files, less `EXCLUDED`, the explicit list of paths and globs with the origin or reason of each (`*` crosses
`/`), less the files a fixture manifest or reference-defect record pins by sha256 (`sealed`) and less the files
whose index blob git classifies as binary (`binary`). A suffix of `DATA_SUFFIXES` (documentation, serialized and text
data, YAML, `.txt`, ignore and attribute files, lock files and patches, the version file) and a `DATA_NAMES` base
name (license and notice texts) are out of scope: such a file passes with or without a header, and `fix` adds none.
A base name of `NAMES` is in scope whatever its suffix (`CMakeLists.txt`). Every other file in a syntax of `SYNTAX`
or `NAMES` is in scope: source, TOML, shell, Python and Dockerfile. A file with no comment
syntax in `SYNTAX` or `NAMES` fails until the table maps it or `EXCLUDED` lists it, and so does an `EXCLUDED` entry
that matches no tracked file. A suffix `.in` selects its template's syntax (`x.h.in` is `.h`).

`check` prints one line per problem, `PATH: missing`, `PATH: malformed: REASON`, `PATH: unmapped: ...` for a file
with no comment syntax, `PATH: unreadable: ...` for one that is not UTF-8 text, or `PATTERN: stale: ...`, and exits 1
when it printed any. It exits 2 when git fails or when it checked no file, and 0 otherwise. It writes nothing.

`fix` inserts the header into each named file, or into each failing file when none is named, and prints one
`fixed PATH` line per file. The header goes first, after the lines that must stay first: a shebang, a Python
encoding line, an XML declaration, an HTML doctype, a Dockerfile parser directive. A blank line follows it unless
the file's next line is blank. Rust inner attributes and `//!` documentation follow the header, as in hand-written
files, and the file's line endings are kept. `fix` never rewrites a malformed header or an excluded file: it names
the file and exits 1, as for a named path that is untracked, out of scope or has no comment syntax. A second run
changes nothing.

`fix --staged` is the pre-commit hook's step: it fixes the staged files in scope that lack the header and stages
each with `git add`. A staged file that also has unstaged changes is not fixed, since staging it would stage the
unstaged work: it is named with the command that fixes it, and the exit is 1.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

YEAR = 2026
COPYRIGHT = f"SPDX-FileCopyrightText: Copyright (c) {YEAR} NVIDIA CORPORATION & AFFILIATES. All rights reserved."
LICENSE = "SPDX-License-Identifier: Apache-2.0"
COPYRIGHT_FORM = re.compile(
    r"SPDX-FileCopyrightText: Copyright \(c\) (?:(\d{4})-)?" + str(YEAR) + r" NVIDIA CORPORATION & AFFILIATES\. "
    r"All rights reserved\."
)
HEAD_LINES = 12


class Syntax(NamedTuple):
    """How a header looks in one comment syntax. `leaders` are the tokens that may precede a header line on read;
    `first`, `lead` and `last` are the lines `fix` writes around the two header lines: the opening line, the
    prefix of each line and the closing line, the first and last empty for a line-comment syntax. `bare` marks a
    syntax whose header lines inside the block carry no leader."""

    leaders: tuple[str, ...]
    first: str
    lead: str
    last: str
    bare: bool = False


SLASH = Syntax(("//", "/*", "*"), "", "// ", "")
HASH = Syntax(("#",), "", "# ", "")
DASH = Syntax(("--",), "", "-- ", "")
BLOCK = Syntax(("/*", "*"), "/*", " * ", " */")
MARKUP = Syntax((), "<!--", "", "-->", bare=True)

SYNTAX = {
    **dict.fromkeys((".rs", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".js"), SLASH),
    **dict.fromkeys((".py", ".sh", ".toml", ".cmake", ".service", ".timer", ".conf", ".rules"), HASH),
    ".sql": DASH,
    **dict.fromkeys((".css", ".map"), BLOCK),
    **dict.fromkeys((".xml", ".html", ".svg"), MARKUP),
}
# Files named without a suffix of SYNTAX: the exact base name.
NAMES = {
    "CMakeLists.txt": HASH,
    "Dockerfile": HASH,
    "MANIFEST.in": HASH,
    "build-requirements.in": HASH,
    "pre-commit": HASH,
    "pre-merge-commit": HASH,
    "gpu_run": HASH,
}
# Out of scope: documentation, serialized data (JSON has no comment syntax), configuration that is no code (YAML,
# `.txt` lists and captures, ignore and attribute files), lock files and patches (generated or hash-bound), tables
# and logs, the `.sources` lists CMake reads line by line, raw rasters that git reads as text, and the version file
# `.python-version`, whose whole content is the version. Binary files of any suffix are out of scope through
# `binary`.
DATA_SUFFIXES = (
    ".md", ".rst", ".json", ".jsonl", ".geojson", ".geojsonl", ".ipynb", ".yml", ".yaml", ".txt", ".gitignore",
    ".gitattributes", ".lock", ".tsv", ".csv", ".patch", ".kml", ".cpg", ".rpc", ".safe", ".sources", ".log", ".ptx",
    ".bip", ".chw", ".python-version",
)
# Out of scope by base name glob: license and notice texts, checksum lists and version files.
DATA_NAMES = ("LICENSE", "LICENSE.*", "LICENSE-*", "*-LICENSE", "NOTICE", "NOTICE.*", "THIRD_PARTY_NOTICES*",
              "AUTHORS", "SHA256SUMS", "VERSION")
PINNED_SPATIALBENCH = ("SpatialBench query text whose sha256 a cugeo-geometry-execution SpatialBench fixture or test "
                       "pins; attributed by cugeo-geometry/NOTICE")
# (path or glob, origin or reason). Nothing here gets a header; third-party and mixed-origin files keep their
# upstream notices.
EXCLUDED: tuple[tuple[str, str], ...] = (
    # Third-party and mixed-origin: the upstream notice stays as it is.
    ("cugeo-geometry/backends/cuda/include/cugeo/geometry/cuda/arrow_c_device.h", "copy of Apache Arrow's abi.h"),
    ("cugeo-geometry/backends/cudf/include/cugeo/geometry/cudf/arrow_c_abi.h", "copy of Apache Arrow's abi.h"),
    ("cugeo-proj/include/cugeo/proj/experimental/device/detail/utm_row.cuh", "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/kernels/cuda/utm.cu", "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/src/convergence.rs", "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/include/cugeo/proj/experimental/device/detail/route_row.cuh",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/kernels/cuda/projections/sinu_robin.cu",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/kernels/cuda/projections/specialized.cu",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/kernels/cuda/projections/tmerc_general.cu",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/kernels/cuda/projections/world/solvers.cuh",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/src/math.rs",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/src/resolution/route/reference.rs",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/kernels/cuda/operations/geocentric/rows.cuh",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/src/ffi/geocentric.rs",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/src/resolution/host.rs",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-proj/src/resolution/route.rs",
     "derived from PROJ; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cuda/src/io/text/decimal.cuh",
     "Eisel-Lemire port from fast_float; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cuda/src/io/text/generate_pow5_128.py",
     "follows fast_float's table generator; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cuda/src/io/text/pow5_128.cuh",
     "generated by generate_pow5_128.py; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cudf/src/postgres_float8_accum.cuh",
     "adapted from PostgreSQL; Apache-2.0 AND PostgreSQL"),
    ("cugeo-geometry/backends/cudf/src/interval_average_core.hpp",
     "adapted from PostgreSQL; Apache-2.0 AND PostgreSQL"),
    ("cugeo-geometry/backends/cudf/src/stage_plan/stage_extract.cu",
     "adapted from PostgreSQL; Apache-2.0 AND PostgreSQL"),
    ("cugeo-geometry/backends/cudf/src/date_trunc_calendar.hpp",
     "adapted from PostgreSQL; Apache-2.0 AND PostgreSQL"),
    ("cugeo-geometry/backends/cudf/src/osm_pbf_inflate.cuh",
     "puff port from zlib; Apache-2.0 AND Zlib"),
    ("cugeo-geometry/backends/cuda/include/cugeo/geometry/cuda/device/ring_classification.cuh",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cuda/src/device/filegdb_polygons.cu",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-raster/src/raster_grid/suggestion.rs",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-raster/kernels/cuda/geolocation_planning.cuh",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-raster/src/rpc_transform.rs",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-raster/src/rpc_transform/dem.rs",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-raster/kernels/cuda/rpc.cu",
     "adapted from GDAL; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cudf/src/fgb_format.cpp",
     "adapted from FlatGeobuf; Apache-2.0 AND MIT"),
    ("cugeo-geometry/backends/cudf/tests/live_exact_sum.hpp",
     "adapted from CPython math.fsum; Apache-2.0 AND PSF-2.0"),
    # SpatialBench Q1 to Q3, Q5 to Q10 and Q12 copies. Q4 and Q11 are unpinned and carry the mixed header.
    ("cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q[1235-9]/*.sql",
     PINNED_SPATIALBENCH),
    ("cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q1[02]/*.sql",
     PINNED_SPATIALBENCH),
    ("cugeo-geometry/crates/cases/tests/fixtures/admission_probes/spatialbench-q[1235-9].sql",
     PINNED_SPATIALBENCH),
    ("cugeo-geometry/crates/cases/tests/fixtures/admission_probes/spatialbench-q1[02].sql",
     PINNED_SPATIALBENCH),
    ("cugeo-geometry/crates/cases/tests/fixtures/admission_probes/aggregate-q5.sql",
     PINNED_SPATIALBENCH),
    ("cugeo-geometry/tools/spatialbench_generalization/cases/canonical/q[1235-9]/query.sql",
     PINNED_SPATIALBENCH),
    ("cugeo-geometry/tools/spatialbench_generalization/cases/canonical/q1[02]/query.sql",
     PINNED_SPATIALBENCH),
    # Test data read by the reader under test.
    ("cugeo-raster/tests/data/jpeg2000_masks/*MTD_MSIL1C.xml", "synthetic Sentinel-2 product metadata, test input"),
    ("cugeo-raster/tests/data/jpeg2000_masks/pam.jp2.aux.xml", "GDAL PAM sidecar, test input"),
)

# Lines that must stay first, in this order, each at most once, by the pattern of the line: a shebang, a Python
# encoding line (line 2 only after a shebang), an XML declaration, an HTML doctype, Dockerfile parser directives.
KEEP_FIRST = (
    re.compile(r"#!(?!\[)"),
    re.compile(r"#.*coding[:=]"),
    re.compile(r"<\?xml"),
    re.compile(r"<!doctype", re.IGNORECASE),
)
DIRECTIVE = re.compile(r"#\s*(syntax|escape)\s*=")


class Problem(NamedTuple):
    path: str
    kind: str  # "missing", "malformed", "unmapped", "unreadable"
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.path}: {self.kind}" + (f": {self.detail}" if self.detail else "")


def git(directory: Path, *arguments: str) -> subprocess.CompletedProcess:
    """`git -C directory ARGUMENTS`. A hook's GIT_DIR and GIT_WORK_TREE are dropped, so `directory` finds its own
    repository; its GIT_INDEX_FILE stays, so `git add` stages into the index the commit uses."""
    environment = {key: value for key, value in os.environ.items() if key not in ("GIT_DIR", "GIT_WORK_TREE")}
    return subprocess.run(["git", "-C", str(directory), *arguments], capture_output=True, check=False,
                          env=environment)


def top_level(root: Path) -> Path:
    done = git(root, "rev-parse", "--show-toplevel")
    if done.returncode != 0:
        raise ValueError(f"{root} is in no git repository: {done.stderr.decode(errors='replace').strip()}")
    return Path(done.stdout.decode().strip())


def tracked(top: Path) -> list[str]:
    """The tracked regular files of the repository at `top`, as paths relative to it, sorted."""
    done = git(top, "ls-files", "-z", "--stage")
    if done.returncode != 0:
        raise ValueError(f"git ls-files failed in {top}: {done.stderr.decode(errors='replace').strip()}")
    paths = set()
    for record in filter(None, done.stdout.decode().split("\0")):
        meta, path = record.split("\t", 1)
        if meta.split(" ", 1)[0] in ("100644", "100755"):
            paths.add(path)
    return sorted(paths)


def binary(top: Path) -> set[str]:
    """The tracked paths whose index blob git classifies as binary (`i/-text` of `git ls-files --eol`)."""
    done = git(top, "ls-files", "--eol", "-z")
    if done.returncode != 0:
        raise ValueError(f"git ls-files failed in {top}: {done.stderr.decode(errors='replace').strip()}")
    paths = set()
    for record in filter(None, done.stdout.decode().split("\0")):
        meta, path = record.split("\t", 1)
        if meta.split(" ", 1)[0] == "i/-text":
            paths.add(path)
    return paths


def suffix_of(base: str) -> str:
    """The suffix that selects a file's syntax: the last suffix, or the one before `.in` of a template."""
    name = base[:-3] if base.endswith(".in") and base != "MANIFEST.in" else base
    return name[name.rfind("."):] if "." in name else ""


def syntax_of(path: str) -> tuple[str, Syntax] | None:
    """The suffix key and syntax of a tracked path, None when none is mapped."""
    base = path.rsplit("/", 1)[-1]
    if base in NAMES:
        return base, NAMES[base]
    suffix = suffix_of(base)
    return (suffix, SYNTAX[suffix]) if suffix in SYNTAX else None


def out_of_scope(path: str) -> bool:
    base = path.rsplit("/", 1)[-1]
    if base in NAMES:
        return False
    return (any(fnmatch.fnmatchcase(base, pattern) for pattern in DATA_NAMES) or base.endswith(DATA_SUFFIXES)
            or base.removesuffix(".in").endswith(DATA_SUFFIXES))


def sealed(top: Path, files: list[str]) -> set[str]:
    """The paths whose bytes a fixture manifest pins: the keys of the `sha256` map of every tracked JSON file that
    has one (tools/oracle_manifest.py), relative to the manifest directory, and SQL inputs whose text identities
    match a reference-defect record. A header changes a pinned identity."""
    pinned = set()
    for path in files:
        if not path.endswith(".json"):
            continue
        try:
            text = (top / path).read_bytes()
        except OSError as error:
            raise ValueError(f"{path}: {error}") from None
        try:
            manifest = json.loads(text)
        except ValueError:
            manifest = None  # not JSON: it pins nothing, so every file it might have named still needs a header
        if isinstance(manifest, dict) and isinstance(manifest.get("sha256"), dict):
            directory = path.rpartition("/")[0]
            pinned.update(posixpath.normpath(posixpath.join(directory, name)) for name in manifest["sha256"])
        if isinstance(manifest, dict) and manifest.get("format") == "spatialbench-reference-defect":
            directory = posixpath.dirname(path)
            query = posixpath.join(directory, "query.sql")
            ref = posixpath.join(directory, "ref.sql")
            try:
                sql = (top / query).read_text(encoding="utf-8")
                ref_sql = (top / ref).read_text(encoding="utf-8") if (top / ref).exists() else sql
            except (OSError, UnicodeError):
                sql = ref_sql = None
            digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
            if (sql is not None and manifest.get("sql_sha256") == digest(sql)
                    and manifest.get("ref_sql_sha256") == digest(ref_sql)):
                pinned.update((query, ref))
    return pinned


def excluded(path: str) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern, _ in EXCLUDED)


def exempt(top: Path, files: list[str]) -> set[str]:
    """The tracked paths that need no header: binary, out of scope, excluded or sealed."""
    pinned = sealed(top, files) | binary(top)
    return {path for path in files if out_of_scope(path) or excluded(path) or path in pinned}


def payload(line: str, syntax: Syntax) -> str | None:
    """The text of a header line under `syntax`: the line without its leader and block terminator; None for a line
    that is no comment of the syntax."""
    text = line.strip()
    for end in ("*/", "-->"):
        text = text.removesuffix(end).rstrip()
    if syntax.bare:
        return text
    for leader in syntax.leaders:
        if text.startswith(leader):
            return text[len(leader):].strip()
    return None


def classify(text: str, syntax: Syntax) -> Problem | None:
    """None when the first lines of `text` hold the header; otherwise the problem, with an empty path."""
    lines = text.splitlines()[:HEAD_LINES]
    payloads = [payload(line, syntax) for line in lines]
    spdx = [i for i, item in enumerate(payloads) if item and item.startswith("SPDX-")]
    if not spdx:
        return Problem("", "missing")
    for i in spdx:
        match = COPYRIGHT_FORM.fullmatch(payloads[i])
        if match and i + 1 < len(payloads) and payloads[i + 1] == LICENSE:
            if match.group(1) is not None and int(match.group(1)) >= YEAR:
                return Problem("", "malformed", f"line {i + 1}: first year {match.group(1)} is not before {YEAR}")
            if syntax.bare and not ("<!--" in "\n".join(lines[: i + 1]) and "-->" in "\n".join(lines[i + 1:])):
                return Problem("", "malformed", f"line {i + 1}: the header is outside a comment")
            return None
    first = spdx[0]
    if not any(payloads[i].startswith("SPDX-FileCopyrightText: Copyright (c)") and "NVIDIA" in payloads[i]
               for i in spdx):
        return Problem("", "malformed", f"line {first + 1}: SPDX lines, none the NVIDIA copyright line")
    if not any(item == LICENSE for item in payloads if item):
        return Problem("", "malformed", f"line {first + 1}: no `{LICENSE}` line")
    if not any(item and COPYRIGHT_FORM.fullmatch(item) for item in payloads):
        return Problem("", "malformed",
                       f"line {first + 1}: the copyright line is not `{COPYRIGHT}` or its YYYY-{YEAR} form")
    return Problem("", "malformed",
                   f"line {first + 1}: the copyright and license lines are not adjacent, in that order")


def read(top: Path, path: str) -> str | Problem:
    try:
        return (top / path).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return Problem(path, "unreadable", str(error))


def index_text(top: Path, path: str) -> str | Problem:
    """The staged content of `path`, as `read` gives a file of the worktree."""
    done = git(top, "cat-file", "blob", f":{path}")
    if done.returncode != 0:
        return Problem(path, "unreadable", done.stderr.decode(errors="replace").strip())
    try:
        return done.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        return Problem(path, "unreadable", str(error))


def examine(top: Path, path: str, staged: bool = False) -> Problem | None:
    """The problem of one in-scope tracked path, None when it carries the header; `staged` reads the index's
    content of the path, not the worktree's."""
    found = syntax_of(path)
    if found is None:
        return Problem(path, "unmapped", "no comment syntax in tools/spdx_headers.py; map it or exclude it")
    text = index_text(top, path) if staged else read(top, path)
    if isinstance(text, Problem):
        return text
    problem = classify(text, found[1])
    return problem._replace(path=path) if problem else None


def scan(top: Path) -> tuple[list[Problem], int]:
    """The problems of every tracked file in scope and the count of files checked. An `EXCLUDED` entry that
    matches no tracked file is a problem."""
    files = tracked(top)
    problems = [
        Problem(pattern, "stale", "an EXCLUDED entry that matches no tracked file")
        for pattern, _ in EXCLUDED
        if not any(fnmatch.fnmatchcase(path, pattern) for path in files)
    ]
    checked = 0
    skipped = exempt(top, files)
    for path in files:
        if path in skipped:
            continue
        checked += 1
        problem = examine(top, path)
        if problem:
            problems.append(problem)
    return problems, checked


def insertion_index(lines: list[str], path: str) -> int:
    """The index of the first line of `lines` (without line ends) that may follow the header."""
    index = 0
    if path.rsplit("/", 1)[-1] == "Dockerfile":
        while index < len(lines) and DIRECTIVE.match(lines[index]):
            index += 1
        return index
    for pattern in KEEP_FIRST:
        if index < len(lines) and pattern.match(lines[index]) and (pattern is not KEEP_FIRST[1] or index < 2):
            index += 1
    return index


def with_header(text: str, path: str) -> str:
    """`text`, a file without the header, with it inserted."""
    syntax = syntax_of(path)[1]
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    index = insertion_index([line.rstrip("\r\n") for line in lines], path)
    if index and not lines[index - 1].endswith(("\n", "\r")):
        lines[index - 1] += newline
    block = [syntax.first] if syntax.first else []
    block += [syntax.lead + COPYRIGHT, syntax.lead + LICENSE]
    if syntax.last:
        block.append(syntax.last)
    out = "".join(line + newline for line in block)
    if index < len(lines) and lines[index].strip():
        out += newline
    return "".join(lines[:index]) + out + "".join(lines[index:])


def fix(top: Path, named: list[str]) -> tuple[list[str], list[Problem]]:
    """Insert the header into the named tracked files, or into every failing file; returns the fixed paths and
    the problems left."""
    files = tracked(top)
    if named:
        skipped = exempt(top, files)
        wanted, left = [], []
        for path in named:
            if path not in files:
                left.append(Problem(path, "untracked", "not a tracked regular file"))
            elif path in skipped:
                left.append(Problem(path, "out-of-scope", "listed by tools/spdx_headers.py as needing no header"))
            else:
                wanted.append(path)
    else:
        problems, _ = scan(top)
        known = set(files)
        wanted = [problem.path for problem in problems if problem.path in known]
        left = [problem for problem in problems if problem.path not in known]
    fixed = []
    for path in wanted:
        problem = examine(top, path)
        if problem is None:
            continue
        if problem.kind != "missing":
            left.append(problem)
            continue
        (top / path).write_bytes(with_header(read(top, path), path).encode("utf-8"))
        fixed.append(path)
    return fixed, left


def git_paths(top: Path, *arguments: str) -> set[str]:
    done = git(top, *arguments, "-z")
    if done.returncode != 0:
        raise ValueError(f"git {' '.join(arguments)} failed: {done.stderr.decode(errors='replace').strip()}")
    return set(filter(None, done.stdout.decode().split("\0")))


def fix_staged(top: Path) -> tuple[list[str], list[Problem]]:
    """`fix` of the staged files of the index, each stored with `git add` after its fix; a staged file with
    unstaged changes is left, with a problem."""
    staged = git_paths(top, "diff", "--cached", "--name-only", "--diff-filter=ACMR")
    unstaged = git_paths(top, "diff", "--name-only")
    fixed, left = [], []
    files = tracked(top)
    for path in sorted(staged & set(files) - exempt(top, files)):
        problem = examine(top, path, staged=True)
        if problem and problem.kind == "missing" and path in unstaged:
            left.append(Problem(path, "unstaged", f"it has unstaged changes; run `uv run tools/spdx_headers.py fix "
                                                  f"{path}`, review the result and stage it"))
        elif problem:
            done, rest = fix(top, [path])
            left += rest
            for name in done:
                added = git(top, "add", "--", name)
                if added.returncode != 0:
                    raise ValueError(f"git add {name} failed: {added.stderr.decode(errors='replace').strip()}")
            fixed += done
    return fixed, left


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="a directory of the repository (default: this script's)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", parents=[common])
    fixer = commands.add_parser("fix", parents=[common])
    fixer.add_argument("paths", nargs="*", help="tracked paths relative to the repository's top level")
    fixer.add_argument("--staged", action="store_true", help="fix and stage the staged files (pre-commit hook)")
    args = parser.parse_args(argv)
    try:
        top = top_level(args.root)
        if args.command == "check":
            problems, checked = scan(top)
            for problem in problems:
                print(problem)
            if problems:
                print(f"spdx_headers: {len(problems)} of {checked} files fail; "
                      "`uv run tools/spdx_headers.py fix` adds a missing header", file=sys.stderr)
                return 1
            if not checked:
                print("spdx_headers: no tracked file in scope; nothing was checked", file=sys.stderr)
                return 2
            print(f"spdx_headers: {checked} files carry the header")
            return 0
        if args.staged and args.paths:
            parser.error("--staged takes no paths")
        fixed, left = fix_staged(top) if args.staged else fix(top, args.paths)
        for path in fixed:
            print(f"fixed {path}")
        for problem in left:
            print(problem, file=sys.stderr)
        return 1 if left else 0
    except ValueError as error:
        print(f"spdx_headers: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
