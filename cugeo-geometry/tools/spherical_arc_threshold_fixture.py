# /// script
# requires-python = ">=3.12"
# dependencies = ["mpmath==1.4.1"]
# ///
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render rows.tsv, opposite.hpp and native capture SQL; validate their offline seal."""
import argparse
from collections import Counter
import json
from decimal import Decimal
from fractions import Fraction
from math import inf, ldexp, nextafter, ulp
from pathlib import Path
import re
import random
import struct
from typing import NamedTuple

import mpmath as mp

import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "backends/cuda/tests/geometry/fixtures/geography-arc-thresholds"
OPPOSITE_GAPS = (ulp(0.), 1e-320, 1e-310, 1e-160)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

def dot(a, b):
    return mp.fsum(x * y for x, y in zip(a, b))

def unit(a):
    norm = mp.sqrt(dot(a, a))
    return tuple(x / norm for x in a)

def scale(a, c):
    return tuple(x * c for x in a)

def vec(coordinate):
    x, y = coordinate
    if abs(y) == 90:
        return mp.mpf(0), mp.mpf(0), mp.mpf(1 if y > 0 else -1)
    phi, lam = mp.mpf(y) / 180, mp.mpf(x) / 180
    return mp.cospi(phi) * mp.cospi(lam), mp.cospi(phi) * mp.sinpi(lam), mp.sinpi(phi)

def angle(a, b):
    delta = cross(a, b)
    return mp.atan2(mp.sqrt(dot(delta, delta)), dot(a, b))

def interior(q, a, b, n):
    return dot(cross(a, q), n) >= 0 and dot(cross(q, b), n) >= 0

def point_distance(q, a, b, n):
    endpoint = min(angle(q, a), angle(q, b))
    if n is None:
        return endpoint
    side = dot(q, n)
    foot = tuple(x - side * y for x, y in zip(q, n))
    if any(foot) and interior(foot, a, b, n):
        return min(endpoint, mp.asin(min(mp.mpf(1), abs(side))))
    return endpoint

def reference(a, b, c, d, kind):
    av, bv, cv, dv = map(vec, (a, b, c, d))
    norm_left = None if a == b or av == bv else unit(cross(av, bv))
    norm_right = None if c == d or cv == dv else unit(cross(cv, dv))
    if kind == 0 or norm_left is None:
        return point_distance(av, cv, dv, norm_right)
    if norm_right is None:
        return point_distance(cv, av, bv, norm_left)
    joint = cross(norm_left, norm_right)
    if any(joint) and any(interior(q, av, bv, norm_left) and interior(q, cv, dv, norm_right)
                          for q in (joint, scale(joint, -1))):
        return mp.mpf(0)
    return min(point_distance(av, cv, dv, norm_right), point_distance(bv, cv, dv, norm_right),
               point_distance(cv, av, bv, norm_left), point_distance(dv, av, bv, norm_left))

class Threshold(NamedTuple):
    group: str
    a: tuple[float, float]
    b: tuple[float, float]
    c: tuple[float, float]
    d: tuple[float, float]
    radius: float
    kind: int
    expected: bool
    distance: str


def cases():
    rng = random.Random(17124)
    result = []

    def emit(group, a, b, c, d, kind, *, extra_radii=()):
        digits = 420 if group in ("extreme", "meridian-off-plane", "opposite-hemisphere") else 135
        def measure(precision):
            with mp.workdps(precision):
                radius = 6378137 * (1 - 1 / (3 * mp.mpf("298.257223563")))
                value = reference(a, b, c, d, kind) * radius
                return mp.mpf(0) if abs(value) < mp.mpf(10)**-(precision - 16) else value
        exact = measure(2 * digits)
        rounded = float(exact)
        previous = max(0., nextafter(rounded, -inf))
        following = nextafter(rounded, inf)
        check_value = measure(digits)
        for radius in dict.fromkeys((0., previous, rounded, following, *extra_radii)):
            expected = mp.mpf(radius) >= exact
            if expected != (mp.mpf(radius) >= check_value):
                raise ValueError(f"{group} independent evaluation disagrees between precisions")
            result.append(Threshold(group, a, b, c, d, radius, kind, expected, mp.nstr(exact,110)))

    def p():
        return rng.uniform(-180, 180), rng.uniform(-90, 90)

    for i in range(260):
        a, b, c, d = (p(), p(), p(), p())
        emit('global', a, a, c, d, 0)
        emit('global', a, b, c, d, 1)
        if i % 7 == 0:
            emit('global-reverse', d, c, b, a, 1)
    for near in (4, 16, 35, 50, 180, 600, 1073, 1074):
        tiny = ldexp(1., -near)
        group = 'extreme' if near >= 180 else 'small'
        for a, c, d in (
            ((tiny, 0.), (0., -20.), (0., 20.)),
            ((0., tiny), (-20., 0.), (20., 0.)),
            ((0., 20.), (-tiny, 10.), (tiny, 10.)),
            ((77., 10.), (0., -tiny), (0., 60.)),
            ((0., 0.), (-tiny, -tiny), (tiny, 2*tiny)),
            ((tiny, tiny), (0., 0.), (0., 2*tiny)),
            ((tiny, tiny), (-2*tiny, 0.), (2*tiny, 0.)),
            ((0., 70.), (0., 10.), (nextafter(180., -inf), -10.+tiny)),
        ):
            emit(group, a, a, c, d, 0)
            emit(group, a, a, d, c, 0)
    for a, c, d in (
        ((0., 90.), (-20., 0.), (30., 0.)),
        ((0., 0.), (0., 90.), (23., 0.)),
        ((-180., 30.), (170., 11.), (-169., 25.)),
        ((30., 0.), (0., -10.), (60., 10.)),
        ((30., 10.), (10., -10.), (50., 30.)),
        ((0., 40.), (0., 10.), (0., 40.)),
        ((180., 70.), (-180., 69.), (0., 80.)),
        ((0., 0.), (180., 45.), (180., -25.)),
    ):
        emit('special', a, a, c, d, 0)
        emit('special', a, a, d, c, 0)
    a, b = (13.7,21.3), (47.1,33.9)
    c, d = (10.770566908945712,19.657112091710466), (50.864997952762714,34.64186947230874)
    emit("shallow-crossing", a, b, c, d, 1, extra_radii=(9.22478627263609e-11,))
    emit("shallow-crossing", d, c, b, a, 1, extra_radii=(9.22478627263609e-11,))
    for power in (-40, -160, -550, -800, -1000):
        for latitude in (-8.25, 2.5, 22.0):
            a = (ldexp(1.,power), latitude)
            c, d = (0.,-20.), (0.,35.)
            emit("meridian-off-plane", a, a, c, d, 0)
            emit("meridian-off-plane", (-a[0],latitude), (-a[0],latitude), d, c, 0)
    for a, c, d in (
        ((12.,20.), (13.,90.), (20.,90.)),
        ((177.,37.), (180.,10.), (-180.,10.)),
    ):
        emit("coincident-arc-endpoints", a, a, c, d, 0)
        emit("coincident-arc-endpoints", a, a, d, c, 0)
    disjoint = [
        ("opposite-intersections", (-42.16861711346102, 35.57341832736676),
         (169.57440893491994, 4.138431212548129), (111.93471195265272, -50.39094168789874),
         (1.4439754254316597, -20.53015671120852)),
        ("one-sided-shallow-pair", (163.09624850326207, 85.27053465121045),
         (97.29196433727532, 86.08240044811177), (-37.624612102267676, -86.19800997403027),
         (-76.06534401981902, -86.25519408701459)),
    ]
    for name, a, b, c, d in disjoint:
        emit(name, a, b, c, d, 1)
        emit(name, c, d, a, b, 1)
    for gap in (*OPPOSITE_GAPS, 1.):
        p, a, b = (180., 0.), (0., 0.), (gap, gap)
        for first, last in ((a, b), (b, a)):
            emit("opposite-hemisphere", p, p, first, last, 0, extra_radii=(19e6, 21e6))
            emit("opposite-hemisphere", first, last, p, p, 1, extra_radii=(19e6, 21e6))
    return result


def opposite_header():
    """Exact rational elliptic-integral series and Machin bounds enclose the minimum."""
    def atan_inverse(n):
        lower = sum((Fraction((-1)**k, (2*k+1)*n**(2*k+1)) for k in range(96)), Fraction())
        return lower, lower + Fraction(1, 193*n**193)

    a, b = atan_inverse(5), atan_inverse(239)
    pi_lower, pi_upper = 16*a[0]-4*b[1], 16*a[1]-4*b[0]
    f = 1 / Fraction("298.257223563")
    m = f * (2-f)
    coefficient, total = Fraction(1), Fraction(0)
    for n in range(1, 65):
        coefficient *= Fraction(2*n-1, 2*n)**2
        total += coefficient*m**n/(2*n-1)
    # E(m)=(pi/2)*(1-sum(c_n*m^n/(2*n-1))), with 0<c_n<=1.
    tail = m**65/(1-m)
    lower = 6378137*pi_lower*(1-total-tail)
    upper = 6378137*pi_upper*(1-total)
    below = float(lower)
    if Fraction(below) >= lower:
        below = nextafter(below, -inf)
    above = nextafter(below, inf)
    for gap in OPPOSITE_GAPS:
        motion = 6400000 * 2 * Fraction(gap) * pi_upper / 180
        if not Fraction(below) < lower-motion <= upper < Fraction(above):
            raise ValueError("adjacent radii do not enclose the short arc minimum")
    return ("// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "// SPDX-License-Identifier: Apache-2.0\n\n#pragma once\n\n"
            "constexpr double opposite_gaps[] = {" + ",".join(x.hex() for x in OPPOSITE_GAPS) + "};\n"
            "constexpr double opposite_radii[] = {" + ",".join(x.hex() for x in (19e6, below, above, 21e6)) + "};\n").encode()

def ewkb(point, second=None):
    if second is None:
        return struct.pack("<BII2d", 1, 0x20000001, 4326, *point).hex()
    return struct.pack("<BIII4d", 1, 0x20000002, 4326, 2, *point, *second).hex()


def inputs(row):
    return ewkb(row.a, row.b if row.kind else None), ewkb(row.c, row.d), row.radius


def capture(rows, *, spheroid=False):
    values = []
    for ordinal, row in enumerate(rows):
        a, b, radius = inputs(row)
        values.append(f"({ordinal},'{a}','{b}','{radius}'::double precision)")
    mode = "true" if spheroid else "false"
    return f"""
CREATE FUNCTION pg_temp.measure(a geography, b geography, r double precision)
RETURNS jsonb LANGUAGE plpgsql AS $observe$
DECLARE within_value boolean; within_state text; distance_value double precision; distance_state text;
BEGIN
  BEGIN within_value := ST_DWithin(a,b,r,{mode}); EXCEPTION WHEN OTHERS THEN within_state := SQLSTATE; END;
  BEGIN distance_value := ST_Distance(a,b,{mode}); EXCEPTION WHEN OTHERS THEN distance_state := SQLSTATE; END;
  RETURN jsonb_build_array(within_value,within_state,distance_value,distance_state);
END;
$observe$;
WITH inputs(i, a, b, r) AS (VALUES
""" + ",\n".join(values) + """)
SELECT jsonb_build_array(i, encode(ST_AsEWKB(x::geometry), 'hex'), encode(ST_AsEWKB(y::geometry), 'hex'),
                         encode(float8send(r), 'hex'), pg_temp.measure(x,y,r))
FROM inputs, LATERAL (SELECT ST_GeogFromWKB(decode(a,'hex')) x, ST_GeogFromWKB(decode(b,'hex')) y) z
ORDER BY i;
"""


def rows_tsv(rows):
    lines = ["# endpoint longitude/latitude, radius in meters, arc pair, mathematical result"]
    for row in rows:
        fields = [value.hex() for value in (*row.a, *row.b, *row.c, *row.d, row.radius)]
        lines.append("\t".join([*fields, str(row.kind), str(int(row.expected))]))
    return ("\n".join(lines) + "\n").encode()


def verify_native(rows, raw):
    native = [json.loads(line) for line in raw.splitlines()]
    if len(native) != len(rows) or not native:
        raise ValueError("native spherical arc capture has a different row count")
    counts = Counter()
    defects = {"native-error": [], "false-zero-radius": [], "distance-exceeds-tolerance": []}
    for index, ((ordinal, a, b, bits, result), row) in enumerate(zip(native, rows, strict=True)):
        left, right, radius = inputs(row)
        if (ordinal, a, b, bits) != (index, left, right, struct.pack(">d", radius).hex()):
            raise ValueError(f"native spherical arc capture differs from authored row {index}")
        within, within_state, distance, distance_state = result
        for value, state, types in ((within, within_state, {bool}), (distance, distance_state, {int, float})):
            valid = (state is None and type(value) in types or
                     type(state) is str and re.fullmatch("[0-9A-Z]{5}", state) and value is None)
            if not valid:
                raise ValueError(f"invalid native result at row {index}")
        if within_state is not None:
            counts["predicate errors"] += 1
            defects["native-error"].append(index)
        elif within != row.expected:
            counts["predicate differences"] += 1
            if row.radius == 0 and within and not Decimal(row.distance).is_zero():
                defects["false-zero-radius"].append(index)
            elif abs(row.radius - float(row.distance)) <= 2 * ulp(float(row.distance)):
                counts["adjacent-radius differences"] += 1
        if distance_state is None and abs(distance - float(row.distance)) > 1e-6:
            defects["distance-exceeds-tolerance"].append(index)
    return counts, defects


def case_names(rows):
    return sorted({row.group for row in rows})


def manifest_sets():
    return {DIRECTORY: {"cases": case_names(cases())}}


def fields(rows, defects):
    return {
        "generator": "tools/spherical_arc_threshold_fixture.py",
        "cases": case_names(rows),
        "independent_model": {
            "engine": "mpmath", "version": mp.__version__, "decimal_digits": [135, 270, 420, 840],
            "metric": "sphere normalized projection and supporting-plane intersections",
            "opposite_spheroid": "Exact rational complete elliptic-integral series through term 64, "
            "tail bounded by m^65/(1-m), and 96-term alternating Machin bounds enclose the half-meridian. "
            "Triangle inequality and the 6400000 meters/radian metric stretch bound motion along "
            "the short arc by 6400000*2*gap*pi/180, strictly within adjacent false/true radii.",
        },
        "reference_defects": defects,
    }


def check(directory, rows):
    counts, defects = verify_native(rows, (directory / "native.jsonl").read_bytes())
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if not isinstance(manifest.get("reference"), dict) or manifest["reference"].get("kind") != "native":
        raise ValueError("expected a native reference identity")
    manifest_cases.check(directory / "manifest.json", {"cases": case_names(rows)})
    oracle_manifest.check(directory, manifest, rendered={"rows.tsv": rows_tsv(rows), "opposite.hpp": opposite_header()},
                          fields=fields(rows, defects), capture=capture(rows))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "check", "render-native"))
    parser.add_argument("--native-capture", type=Path)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    rows = cases()
    sql = capture(rows)
    if args.command == "render-native":
        print(sql, end="")
        return
    if args.command == "generate":
        if args.native_capture is None or args.identity is None:
            parser.error("generate requires a native capture and identity")
        identity = json.loads(args.identity.read_bytes())
        oracle_manifest.check_identity(identity["reference"])
        if identity["reference"].get("kind") != "native":
            raise ValueError("expected a native build identity")
        raw = args.native_capture.read_bytes()
        _, defects = verify_native(rows, raw)
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        (DIRECTORY / "rows.tsv").write_bytes(rows_tsv(rows))
        (DIRECTORY / "opposite.hpp").write_bytes(opposite_header())
        (DIRECTORY / "native.jsonl").write_bytes(raw)
        (DIRECTORY / "manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**fields(rows, defects), "reference": identity["reference"]}, capture=sql))
    counts = check(DIRECTORY, rows)
    print(f"{len(rows)} authored spherical arc thresholds, {dict(counts)}")


if __name__ == "__main__":
    main()
