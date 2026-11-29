#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check CugeoGeometryCuda ring order against the independent geometry oracle.

Writes geometry-overlay-order.tsv and its manifest under
backends/cuda/tests/geometry/fixtures; check compares stored rows offline.
EMPTY/disjoint rows follow the captured SQL contract (verbatim operands,
POLYGON EMPTY or both operands' parts); overlaps use the polygonal result of
independent Shapely 2.1.2 linked against geometry library 3.13.1. On these
fixture cases, rings, start vertices, direction and part/hole order equal
SQL spatial extension 3.6.4 linked against geometry library 3.14.1
(tests/fixtures/reference-environment.json). Double-double intersections
from geometry library 3.11.4 onward are compared with binary64 SDK crossings
within backends/cuda/contracts/geometry-overlay.md's tolerance. Dump area comparisons use
8 eps x S^2, where S is the largest operand ordinate magnitude.
Recorded wheel-binary hashes stay pinned across architectures while versions,
fixture and spatialbench-q9-sf1.tsv checksums match.

    GEOS313="uv run --no-project --python 3.12 --with shapely==2.1.2 --with pyarrow==23.0.1"
    $GEOS313 python tools/geometry_overlay_order_oracle.py generate
    $GEOS313 python tools/geometry_overlay_order_oracle.py check
    $GEOS313 python tools/geometry_overlay_order_oracle.py pairs building <sf-dir> out.tsv
    $GEOS313 python tools/geometry_overlay_order_oracle.py pairs zones <sf-dir> out.tsv <count>
    $GEOS313 python tools/geometry_overlay_order_oracle.py compare pairs.tsv dump.tsv
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from collections import Counter
from pathlib import Path

import shapely
from shapely import wkb as shapely_wkb
from shapely import wkt as shapely_wkt
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry_overlay_oracle  # noqa: E402
import oracle_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "backends/cuda/tests/geometry/fixtures"
FIXTURE = FIXTURES / "geometry-overlay-order.tsv"
Q9 = FIXTURES / "spatialbench-q9-sf1.tsv"
MANIFEST = FIXTURES / "geometry-overlay-order-manifest.json"
GENERATOR = "tools/geometry_overlay_order_oracle.py"
OPERATIONS = ["intersection", "difference", "union", "symdifference"]
GEOS = (3, 13, 1)
EMPTY_POLYGON = "010300000000000000"


def geos_version() -> tuple[int, int, int]:
    version = getattr(shapely, "geos_version", None)
    if version is None:
        from shapely import geos
        version = geos.geos_version
    return tuple(version)


def require_geos() -> None:
    if geos_version() != GEOS:
        raise SystemExit(f"the fixture pins GEOS {GEOS}; shapely runs {geos_version()}")


def shapely_identity() -> dict:
    package = Path(shapely.__file__).resolve().parent
    files = [*package.glob("*.so"), *(package.parent / "shapely.libs").glob("libgeos*")]
    return {"shapely": shapely.__version__, "geos": ".".join(map(str, geos_version())),
            "artifacts": oracle_manifest.digests({path.name: path.read_bytes() for path in files})}


def generated_identity() -> dict:
    """Keep recorded wheel-binary identity across architectures while versions and the seal match."""
    try:
        recorded = json.loads(MANIFEST.read_text())
        check_manifest(recorded)
    except (OSError, ValueError, AttributeError):
        return shapely_identity()
    return recorded["reference"]


def check_manifest(manifest) -> None:
    """Raises unless `manifest` seals the fixture, its Q9 input, this generator and the running shapely."""
    oracle_manifest.check(FIXTURES, manifest, names=[FIXTURE.name], unrecorded=None,
                          inputs=[Q9.relative_to(ROOT).as_posix()], fields={"generator": GENERATOR},
                          identity=running_shapely)


def manifest_fields() -> dict:
    return {"generator": GENERATOR,
            "input_sha256": oracle_manifest.input_digests([Q9.relative_to(ROOT).as_posix()])}


# --- answers -----------------------------------------------------------------

def polygons_of(g) -> list[Polygon]:
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def polygonal_hex(polygons: list[Polygon]) -> str:
    if not polygons:
        return EMPTY_POLYGON
    return wkb_hex(polygons[0] if len(polygons) == 1 else MultiPolygon(polygons))


def disjoint_boxes(a, b) -> bool:
    ax0, ay0, ax1, ay1 = a.bounds
    bx0, by0, bx1, by1 = b.bounds
    return ax0 > bx1 or bx0 > ax1 or ay0 > by1 or by0 > ay1


GEOS_OPS = {
    "intersection": lambda a, b: a.intersection(b),
    "difference": lambda a, b: a.difference(b),
    "union": lambda a, b: a.union(b),
    "symdifference": lambda a, b: a.symmetric_difference(b),
}


def answer(operation: str, a_hex: str, b_hex: str) -> str:
    a = shapely_wkb.loads(bytes.fromhex(a_hex))
    b = shapely_wkb.loads(bytes.fromhex(b_hex))
    if operation == "intersection":
        if b.is_empty:
            return b_hex
        if a.is_empty:
            return a_hex
        if disjoint_boxes(a, b):
            return EMPTY_POLYGON
    elif operation == "difference":
        if a.is_empty or b.is_empty:
            return a_hex
    else:
        if b.is_empty:
            return a_hex
        if a.is_empty:
            return b_hex
        if disjoint_boxes(a, b):
            return polygonal_hex(polygons_of(a) + polygons_of(b))
    return polygonal_hex(polygons_of(GEOS_OPS[operation](a, b)))


# --- cases -------------------------------------------------------------------

def wkb_hex(g) -> str:
    """Little-endian XY WKB (both shapely series write the host order)."""
    assert sys.byteorder == "little" and not g.has_z
    return shapely_wkb.dumps(g, hex=True).lower()


def admissible(a, b) -> bool:
    for g in (a, b):
        if g is None or g.geom_type not in ("Polygon", "MultiPolygon") or g.has_z:
            return False
        if not g.is_empty and not g.is_valid:
            return False
    try:
        for op in GEOS_OPS.values():
            op(a, b)
    except Exception:
        return False
    return True


def ring(points, close=True):
    return list(points) + ([points[0]] if close else [])


def rotate(points, k):
    return points[k:] + points[:k]


def star(rng, cx, cy, radius, n, spread):
    out = []
    for i in range(n):
        r = radius * (1 - spread * rng.random())
        out.append((cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)))
    return out


def square(x, y, s=1.0):
    return [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]


def ordering_cases():
    """Cases aimed at ring starts, part order and hole order."""
    out = []
    # Multipart results: a comb against bars, each starting at another tooth.
    comb = unary_union([box(0, 0, 9, 1)] + [box(2 * k, 0, 2 * k + 1, 5) for k in range(5)])
    for k in range(3):
        out.append((f"comb-bar-{k}", comb, box(-1, 2 + 0.5 * k, 10, 3 + 0.5 * k)))
    # Checkerboards: squares touching at corners (shells meeting at vertices).
    cells = [Polygon(square(i, j)) for i in range(4) for j in range(4) if (i + j) % 2 == 0]
    board = MultiPolygon(cells)
    out.append(("board-box", board, box(0.5, 0.5, 3.5, 3.5)))
    out.append(("board-diamond", board, Polygon([(2, -0.5), (4.5, 2), (2, 4.5), (-0.5, 2)])))
    out.append(("board-reversed", MultiPolygon(cells[::-1]), box(0.25, 1.5, 3.75, 2.5)))
    # Holes: a shell with several holes, cut so holes survive, merge and open.
    holes = [square(1 + 3 * i, 1 + 3 * j, 1.5) for i in range(3) for j in range(3)]
    holed = Polygon(square(0, 0, 10), holes)
    out.append(("holes-band", holed, box(-1, 3.5, 11, 7.5)))
    out.append(("holes-cover", holed, box(0.5, 0.5, 9.5, 9.5)))
    out.append(("holes-reversed", Polygon(square(0, 0, 10), holes[::-1]), box(2, -1, 8, 11)))
    # Nested islands: shell, hole, island, hole, island.
    nested = MultiPolygon([Polygon(square(0, 0, 10), [square(1, 1, 8)]),
                           Polygon(square(2, 2, 6), [square(3, 3, 4)]),
                           Polygon(square(4, 4, 2))])
    out.append(("nested-box", nested, box(-1, -1, 5, 11)))
    out.append(("nested-diamond", nested, Polygon([(5, -1), (11, 5), (5, 11), (-1, 5)])))
    out.append(("nested-inner", nested, box(3.5, 3.5, 6.5, 6.5)))
    # Rings touching at vertices: a hole touching its shell, two holes
    # touching, shells meeting at a point.
    touch = Polygon(square(0, 0, 6), [[(0, 3), (2, 2), (2, 4)], [(2, 2), (4, 1), (4, 3)]])
    out.append(("touch-holes", touch, box(1, 1.5, 5, 4.5)))
    out.append(("touch-holes-around", touch, box(-1, -1, 7, 7)))
    out.append(("touch-shells", MultiPolygon([Polygon(square(0, 0, 2)), Polygon(square(2, 2, 2))]),
                Polygon([(1, 1), (3, 1), (3, 3), (1, 3)])))
    out.append(("touch-shells-union", Polygon(square(0, 0, 2)), Polygon(square(2, 2, 2))))
    out.append(("touch-hole-island", Polygon(square(0, 0, 6), [square(2, 2, 2)]),
                Polygon(square(2, 2, 2))))
    # Ring starts: collinear first vertices, starts inside, outside and on
    # the other operand, starts on shared edges, and every rotation.
    base = [(0, 0), (2, 0), (4, 0), (4, 2), (4, 4), (2, 4), (0, 4), (0, 2)]
    other = [(1, -1), (3, -1), (3, 5), (1, 5)]
    for k in range(len(base)):
        out.append((f"start-{k}", Polygon(rotate(base, k)), Polygon(rotate(other, k % 4))))
        out.append((f"start-rev-{k}", Polygon(rotate(base, k)[::-1]),
                    Polygon(rotate(other, k % 4)[::-1])))
    shared = [(0, 0), (4, 0), (4, 4), (0, 4)]
    for k in range(4):
        out.append((f"shared-edge-{k}", Polygon(rotate(shared, k)),
                    Polygon(rotate([(2, 0), (6, 0), (6, 4), (2, 4)], (k + 1) % 4))))
        out.append((f"shared-identical-{k}", Polygon(rotate(shared, k)),
                    Polygon(rotate(shared, (k + 2) % 4)[::-1])))
    # Clipped rings (intersection and difference clip a large operand to
    # the result's envelope): starts inside, outside and on the clip box.
    rng = random.Random(9091)
    big = star(rng, 0, 0, 30, 200, 0.1)
    for k, start in enumerate((0, 50, 100, 150)):
        small = Polygon(square(-30 + 2 * k, -3, 6))
        out.append((f"clip-start-{k}", Polygon(rotate(big, start)), small))
        out.append((f"clip-start-b-{k}", small, Polygon(rotate(big, start))))
    out.append(("clip-start-inside", Polygon(rotate(big, 0)), box(25, -5, 35, 5)))
    # Seeded random stars, holed stars and multipolygons.
    for k in range(24):
        a = star(rng, 0, 0, rng.uniform(3, 8), rng.randint(3, 30), rng.choice([0.0, 0.5]))
        b = star(rng, rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(3, 8),
                 rng.randint(3, 30), rng.choice([0.0, 0.5]))
        out.append((f"star-{k}", Polygon(a), Polygon(b)))
    for k in range(12):
        a = Polygon(star(rng, 0, 0, 8, 24, 0.2),
                    [star(rng, -3, 0, 2, 9, 0.2)[::-1], star(rng, 3, 0, 2, 9, 0.2)[::-1]])
        b = MultiPolygon([Polygon(star(rng, rng.uniform(-6, 6), rng.uniform(-6, 6), 2.5, 12, 0.5))
                          for _ in range(3)])
        b = make_valid(b)
        if b.geom_type == "Polygon":
            b = MultiPolygon([b])
        if b.geom_type != "MultiPolygon":
            continue
        out.append((f"holed-multi-{k}", a, b))
        out.append((f"multi-holed-{k}", b, a))
    return out


def cases():
    out = []
    for name, a_wkt, b_wkt in geometry_overlay_oracle.cases():
        if a_wkt is None or b_wkt is None:
            continue
        a, b = shapely_wkt.loads(a_wkt), shapely_wkt.loads(b_wkt)
        if admissible(a, b):
            out.append((name, wkb_hex(a), wkb_hex(b)))
    lines = Q9.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        out.append((f"q9-{row['building_1']}-{row['building_2']}", row["left_wkb"],
                    row["right_wkb"]))
    for name, a, b in ordering_cases():
        if admissible(a, b):
            out.append((name, wkb_hex(a), wkb_hex(b)))
    return out


def fixture_text() -> str:
    lines = ["\t".join(["name", "a_wkb", "b_wkb"] + OPERATIONS)]
    for name, a, b in cases():
        lines.append("\t".join([name, a, b] + [answer(op, a, b) for op in OPERATIONS]))
    return "\n".join(lines) + "\n"


# --- corpora -----------------------------------------------------------------

def pairs(kind: str, directory: str, out: str, count: int) -> None:
    import glob

    import numpy as np
    import pyarrow.parquet as pq
    if kind == "building":
        files = sorted(glob.glob(f"{directory}/building/*.parquet"))
        column = "b_boundary"
    else:
        files = sorted(glob.glob(f"{directory}/zone/*.parquet"))
        column = "z_boundary"
    raw = []
    for f in files:
        raw.extend(pq.read_table(f, columns=[column]).column(0).to_pylist())
    g = shapely.from_wkb(raw)
    i, j = shapely.STRtree(g).query(g, predicate="intersects")
    keep = i < j
    i, j = i[keep], j[keep]
    if kind == "zones":
        n = shapely.get_num_coordinates(g)
        order = np.argsort(-(n[i] + n[j]), kind="stable")[:count]
        i, j = i[order], j[order]
    with open(out, "w", encoding="utf-8") as f:
        f.write("left_wkb\tright_wkb\n")
        for a, b in zip(i, j):
            f.write(f"{wkb_hex(g[a])}\t{wkb_hex(g[b])}\n")
    print(f"{kind}: {len(g)} geometries, {len(i)} pairs written")


# --- comparison --------------------------------------------------------------

def rings_of(polygons):
    return [[list(r.coords) for r in [p.exterior, *p.interiors]] for p in polygons]


def bits(v: float) -> int:
    return struct.unpack("<q", struct.pack("<d", v))[0]


def same_bits(a, b) -> bool:
    return all(len(x) == len(y) and all(bits(p) == bits(q) for u, v in zip(x, y)
                                        for p, q in zip(u, v)) for x, y in zip(a, b)) \
        and len(a) == len(b)


def cyclic(r):
    """A ring as a rotation-free key: its closed vertices rotated to the least."""
    body = [tuple(map(bits, p)) for p in r[:-1]]
    k = min(range(len(body)), key=lambda i: body[i:] + body[:i]) if body else 0
    return tuple(body[k:] + body[:k])



def area_units(got: float, reference: float, left_hex: str, right_hex: str) -> int:
    """|got - reference| over 8 eps x S^2 as a power-of-two bucket: the least
    k with the ratio <= 2^k, from -20 (and for 0) to 20."""
    coordinates = [abs(float(c)) for h in (left_hex, right_hex) if h
                   for c in shapely.get_coordinates(shapely_wkb.loads(bytes.fromhex(h))).ravel()]
    tolerance = 8 * 2.0**-52 * max(coordinates, default=0.0) ** 2
    difference = abs(got - reference)
    if difference == 0:
        return -20
    if tolerance == 0:
        return 20
    return max(-20, min(20, math.ceil(math.log2(difference / tolerance))))


def classify(expected, got) -> str:
    e, g = rings_of(expected), rings_of(got)
    if len(e) == len(g) and all(same_bits(x, y) for x, y in zip(e, g)):
        return "exact"
    ek = [[cyclic(r) for r in p] for p in e]
    gk = [[cyclic(r) for r in p] for p in g]
    if ek == gk:
        return "ring-start"
    if sorted(map(sorted, ek)) == sorted(map(sorted, gk)):
        return "ring-or-part-order"
    if sorted(r for p in ek for r in p) == sorted(r for p in gk for r in p):
        return "hole-assignment"
    ev = sorted({v for p in ek for r in p for v in r})
    gv = sorted({v for p in gk for r in p for v in r})
    return "same-vertices-other-rings" if ev == gv else "vertices"


def compare(pairs_path: str, dump_path: str, details: int) -> None:
    pair_lines = Path(pairs_path).read_text(encoding="utf-8").splitlines()
    header = pair_lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"))) for line in pair_lines[1:]]
    dump = {}
    for line in Path(dump_path).read_text(encoding="utf-8").splitlines()[1:]:
        row, op, w, area = line.split("\t")
        dump[(int(row), op)] = (w, area)
    for op in OPERATIONS:
        kinds, units, shown = Counter(), Counter(), 0
        for i, r in enumerate(rows):
            w, area = dump[(i, op)]
            if w == "refused":
                kinds["refused"] += 1
                continue
            try:
                expected = polygons_of(shapely_wkb.loads(bytes.fromhex(
                    answer(op, r["left_wkb"], r["right_wkb"]))))
            except Exception:  # fail-open-ok: oracle errors are outcomes; the row is counted as geos-error
                kinds["geos-error"] += 1
                continue
            got = polygons_of(shapely_wkb.loads(bytes.fromhex(w))) if w else []
            kind = classify(expected, got)
            kinds[kind] += 1
            got_area = struct.unpack("<d", struct.pack("<Q", int(area, 16)))[0]
            reference = sum(p.area for p in expected)
            units["bits"] += bits(got_area) == bits(reference)
            units[area_units(got_area, reference, r["left_wkb"], r["right_wkb"])] += 1
            if kind != "exact" and shown < details:
                shown += 1
                print(f"  {op} row {i}: {kind}: expected {len(expected)} parts "
                      f"{[len(p.interiors) for p in expected]} holes, got {len(got)} parts "
                      f"{[len(p.interiors) for p in got]} holes")
        print(f"{op}: {len(rows)} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
              + f"; area bits equal {units.pop('bits', 0)}; |dA| / 8 eps S^2 <= 2^k: "
              + ", ".join(f"{k}:{v}" for k, v in sorted(units.items())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("generate")
    sub.add_parser("check")
    p = sub.add_parser("pairs")
    p.add_argument("kind", choices=["building", "zones"])
    p.add_argument("directory")
    p.add_argument("out")
    p.add_argument("count", type=int, nargs="?", default=0)
    c = sub.add_parser("compare")
    c.add_argument("pairs")
    c.add_argument("dump")
    c.add_argument("--details", type=int, default=20)
    args = parser.parse_args()
    if args.mode == "pairs":
        pairs(args.kind, args.directory, args.out, args.count)
        return 0
    if args.mode == "compare":
        print("GEOS " + ".".join(map(str, geos_version())))
        compare(args.pairs, args.dump, args.details)
        return 0
    require_geos()
    text = fixture_text()
    if args.mode == "generate":
        FIXTURE.write_text(text, encoding="utf-8")
        MANIFEST.write_bytes(oracle_manifest.seal(
            FIXTURES, {**manifest_fields(), "reference": generated_identity()}, [FIXTURE.name]))
        return 0
    if not FIXTURE.exists() or FIXTURE.read_text(encoding="utf-8") != text:
        print(f"stale fixture: {FIXTURE.relative_to(ROOT)}", file=sys.stderr)
        return 1
    try:
        check_manifest(json.loads(MANIFEST.read_text()))
    except (OSError, ValueError, oracle_manifest.StoredOracleError) as error:
        print(f"stale manifest: {MANIFEST.relative_to(ROOT)}: {error}", file=sys.stderr)
        return 1
    return 0


def running_shapely(recorded) -> None:
    if not isinstance(recorded, dict) or (recorded.get("shapely"), recorded.get("geos")) != (
            shapely.__version__, ".".join(map(str, GEOS))):
        raise oracle_manifest.StoredOracleError("reference identity: not the running shapely and pinned GEOS")


if __name__ == "__main__":
    sys.exit(main())
