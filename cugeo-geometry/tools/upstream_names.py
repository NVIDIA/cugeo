#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Upstream-name lint (read-only check) over every tracked file of a repository; the gate's test-membership
preflight runs it.

    python tools/upstream_names.py [--root <project directory>]

Text states the behaviour the code matches, through public reference names (SQL functions, documented behaviour).
It names no class, method, C function, constant or source file of GEOS or PostGIS, whose internals are not part of
cuGeo's contract.

U1: a tracked UTF-8 text file with a line that matches ``NAMES`` after the strings of ``ALLOWED`` are removed from
it. The scan covers every file of the repository, every library's included, except stored oracle data and
this file, whose pattern names them. Stored oracle data is a file with a suffix of ``DATA_SUFFIXES`` and a file that
a stored-oracle manifest of the project records in its ``sha256`` (``oracle_manifest.sealed_files``): the fixtures'
stored files, whose generators write them. A tracked file is exempt only through a ``DATA_SUFFIXES`` suffix or a
manifest's ``sha256`` record. A ``.json`` file that no manifest records is read for provenance only: the strings
under a key named ``provenance``, ``source`` or ``derivation``, or ending in ``_source`` or ``_derivation``, are
scanned as text; the rest of the document, which holds captured reference output, is not. A file that is not UTF-8
text is binary data and is not read; a symlink is read as its target path.

``NAMES`` lists names of the reference engines' internals that no cuGeo identifier carries. cuGeo's own identifiers
that echo a reference name for what they do (a point-location enum, the floating-point noder) are outside it.

``ALLOWED`` holds exact text that cuGeo must name, never a file: quoted text of the reference that cuGeo reproduces
(the reference's error messages and message prefixes, and the names of its library files that the CI image check
looks for) and the reference symbols a detector rejects. Each entry is removed
wherever it occurs, so a name beside it still fails. ``tests/documentation/test_upstream_names.py``
requires every entry to occur in the tree.

The tracked files are every file of the repository that holds the root (default: the project this tool belongs to,
``project_root.ROOT``), as ``git ls-files`` lists them; findings name them relative to the repository's top level.
It prints one line per finding; exit 0 when there is none, 1 on a finding, 2 when git lists no file or a tracked
file is missing or unreadable (a tracker_references T0 condition), it holds no text file to scan, or the project's
manifests cannot be read or hold none (``oracle_manifest.sealed_files``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from project_root import ROOT
from tracker_references import GITLINK, content, top_level, tracked

NAMES = re.compile(
    r"OverlayNG"
    r"|\b(?:SnappingNoder|IntersectionAdder|RayCrossingCounter|CGAlgorithms|CGAlgorithmsDD|LineIntersector|OverlayOp"
    r"|OverlayEdge|MCIndexNoder|SnapRounding|HotPixel|safeEnv|OffsetCurveBuilder|OffsetSegmentGenerator"
    r"|BufferBuilder|BufferOp|BufferSubgraph|EdgeRing|MaximalEdgeRing|PolygonBuilder|IsValidOp"
    r"|IndexedPointInAreaLocator|SegmentIntersector|NodedSegmentString|SegmentNodeList|SegmentNode"
    r"|insertUniqueEdge|EdgeEnd|DirectedEdgeStar|link(?:Result|Minimal)DirectedEdges|EdgeNodingBuilder"
    r"|CascadedPolygonUnion|findEdgeRingContaining|WKBFromLWGEOM|isCCW|resultArea|seedSnapIndex|isTrivialIntersection)\b"
    r"|\b(?:findCollapses|geos::|lwgeom_|LWGEOM_|ptarray_|gbox_|lw_dist2d_|gserialized|liblwgeom)\w*")
DATA_SUFFIXES = (".tsv", ".inc", ".bin")
PROVENANCE_KEY = re.compile(r"(?:^|_)(?:derivation|provenance|source)$")
FIX = "state the behaviour the code matches instead of the upstream name"
MIXED_SRID = " Operation on mixed SRID geometries"
ALLOWED = (
    # Reference error messages and the message prefixes that name the failing reference function.
    "LWGEOM_collect_garray:" + MIXED_SRID,
    "LWGEOM_dwithin:" + MIXED_SRID,
    "LWGEOM_makeline:" + MIXED_SRID,
    "lwgeom_intersection_prec:",
    "lwgeom_difference_prec:",
    "lwgeom_union_prec:",
    "lwgeom_symdifference_prec:",
    "ptarray_contains_point called on unclosed ring",
    "BufferOp::getResultGeometry distance must be",
    # The same prefixes as the C strings that build the messages.
    '"LWGEOM_collect_garray"',
    '"LWGEOM_dwithin"',
    '"LWGEOM_makeline"',
    '"LWGEOM_mindistance2d"',
    '"lwgeom_intersection_prec"',
    '"lwgeom_difference_prec"',
    '"lwgeom_union_prec"',
    '"lwgeom_symdifference_prec"',
    # The prefixes named in prose by the contracts that state them.
    "prefix `LWGEOM_dwithin`",
    "the text names `LWGEOM_dwithin`",
    "likewise `lwgeom_difference_prec`,",
    "`lwgeom_union_prec` and `lwgeom_symdifference_prec`",
    # Library file names the CI image check looks for to refuse PostGIS in an image.
    "'liblwgeom*'",
    # Reference symbols the Transform qualification rejects in a native binary.
    r"(?:GEOS[A-Z]|geos::|LWGEOM_|lwgeom_|cugeo_geometry_execution::postgis::(?:client|device)::|tokio_postgres::)",
)


def names_in(line: str) -> list[str]:
    """The upstream internals `line` names outside ``ALLOWED``, sorted."""
    for allowed in ALLOWED:
        line = line.replace(allowed, "")
    return sorted({match.group(0) for match in NAMES.finditer(line)})


def findings(path: str, text: str) -> list[str]:
    """One U1 line per line of `text` that names an upstream internal outside ``ALLOWED``."""
    return [f"U1 {path}:{number}: names {', '.join(names)}; {FIX}"
            for number, line in enumerate(text.split("\n"), 1) if (names := names_in(line))]


def provenance_findings(path: str, text: str) -> list[str]:
    """One U1 line per string under a ``PROVENANCE_KEY`` key of the JSON document `text` that names an upstream
    internal. Other strings of stored data (captured reference output, source file names) are not read; text that
    is not JSON yields none."""
    try:
        document = json.loads(text)
    except ValueError:  # fail-open-ok: a tracked .json file that is not JSON holds no provenance key
        return []
    found = []
    pending = [("", document)]
    while pending:
        location, value = pending.pop()
        if isinstance(value, dict):
            pending += [(f"{location}/{key}", item) for key, item in value.items()]
        elif isinstance(value, list):
            pending += [(f"{location}/{index}", item) for index, item in enumerate(value)]
        elif isinstance(value, str) and PROVENANCE_KEY.search(location.rpartition("/")[2]) and (names := names_in(value)):
            found.append(f"U1 {path}: {location} names {', '.join(names)}; {FIX}")
    return sorted(found)


def own_path(top: Path) -> str | None:
    """This file's path relative to the repository at `top`; None when it lies outside it."""
    try:
        return Path(__file__).resolve().relative_to(top.resolve()).as_posix()
    except ValueError:  # fail-open-ok: a tool outside the repository scanned is not one of its tracked files
        return None


def upstream_names(root: Path, problems: list[str]) -> None:
    """Appends a line per U1 finding in the repository that holds `root` to `problems`; ValueError when git lists
    no file, a tracked file cannot be read or the manifests cannot be read (`oracle_manifest.sealed_files`)."""
    import oracle_manifest  # reads the reference pin from the project directory when imported

    top = top_level(root)
    base = root.relative_to(top)
    own = own_path(top)
    sealed = {(base / file).as_posix() for file in oracle_manifest.sealed_files(root)}
    unread, scanned = [], 0
    for mode, path in tracked(top):
        if mode == GITLINK or path == own or path in sealed or path.endswith(DATA_SUFFIXES):
            continue
        try:
            data = content(top, mode, path)
        except ValueError as error:  # fail-open-ok: every unread entry is raised after the loop
            unread.append(str(error))
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:  # fail-open-ok: a file that is not UTF-8 text is binary data
            continue
        if path.endswith(".json"):
            problems += provenance_findings(path, text)
            continue
        scanned += 1
        problems += findings(path, text)
    if unread:
        raise ValueError("; ".join(unread))
    if not scanned:
        raise ValueError(f"{top} tracks no text file to scan")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args(argv).root.resolve()
    problems: list[str] = []
    try:
        upstream_names(root, problems)
    except ValueError as error:
        print(f"upstream-names: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
