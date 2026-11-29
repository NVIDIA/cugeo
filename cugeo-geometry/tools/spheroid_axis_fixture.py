#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check frozen WGS84 sphere-edge axis threshold references."""

import argparse
from fractions import Fraction
import json
from math import inf, ldexp, nextafter
from pathlib import Path
import random

import mpmath as mp

import oracle_manifest
from point_threshold_model import ellipsoid
from spherical_arc_threshold_fixture import Threshold, capture, rows_tsv, verify_native

DIRECTORY = Path(__file__).resolve().parents[1] / (
    "backends/cuda/tests/geometry/fixtures/geography-spheroid-axis"
)

def equator_longitude(x, a, b):
    angles = tuple(Fraction(v) for v in (x, a, b))
    query, left, right = angles
    step = (right - left) % 360
    if step > 180:
        step = 360 - step
        left = right
    return (query - left) % 360 <= step

def distance(a, b):
    low, high = ellipsoid(a, b)
    if low != high and high - low > mp.mpf("1e-80"):
        raise RuntimeError((a, b, low, high))
    return high

def cases():
    cases = []
    def add(a, b, c, d, kind, witnesses):
        with mp.workdps(140):
            dmin = min(distance(*pair) for pair in witnesses)
            rounded = float(dmin)
            radii = dict.fromkeys((0., max(0., nextafter(rounded, -inf)), rounded, nextafter(rounded, inf)))
            for radius in radii:
                answer = mp.mpf(radius) >= dmin
                for lc, ld, rc, rd in ((a,b,c,d),(a,b,d,c)) if not kind else ((a,b,c,d),(c,d,b,a)):
                    cases.append(Threshold('ellipsoid-axis',lc,ld,rc,rd,radius,kind,answer,mp.nstr(dmin,110)))

    for longitude, latitude, start, stop in [
            (0., 65., -11., 4.), (177., 25., 160., -150.), (-180., -37., 165., -174.),
            (180., 90., 15., 40.), (0., -90., -20., 25.),
            (82., 22., -65., -61.), (-161., 38., -18.5, -3.6),
            (0., ldexp(1., -1074), -1., 1.), (0., ldexp(1., -400), -1., 1.),
            (0., 0., -ldexp(1., -1074), ldexp(1., -1074)),
            (0., 0., ldexp(1., -1074), 2*ldexp(1., -1074)),
            (45., 33., -143., nextafter(37., -inf)),
            (45., 33., -143., nextafter(37., inf))]:
        p, a, b = (longitude,latitude), (start,0.), (stop,0.)
        witnesses = [(p, (longitude,0.))] if equator_longitude(longitude,start,stop) else [(p,a),(p,b)]
        add(p,p,a,b,0,witnesses)

    for first,second in [((-100.,-95.), (60.,65.)), ((177.,-178.),(-177.,-174.)),
                         ((180.,-177.),(168.,179.)), ((-130.,-100.),(-110.,-105.)),
                         ((0.,3.), (3.,5.)), ((0.,2**-1074),(2*2**-1074,3*2**-1074))]:
        a,b,c,d = tuple((x,0.) for x in (*first,*second))
        points = [p for p in (a,b) if equator_longitude(p[0],c[0],d[0])]
        points += [p for p in (c,d) if equator_longitude(p[0],a[0],b[0])]
        witnesses = [(p,p) for p in points] or [(p,q) for p in (a,b) for q in (c,d)]
        add(a,b,c,d,1,witnesses)

    for a,b,c,d,foot in (
        ((0.,0.), (42.,0.), (1.,.001), (41.,.001), (1.,.001)),
        ((0.,0.), (42.,0.), (1.,-.001), (41.,-.005), (1.,-.001)),
        ((160.,0.), (-160.,0.), (180.,38.), (-177.,34.), (-177.,34.)),
        ((-10.,0.), (10.,0.), (1.,ldexp(1.,-1074)), (4.,1e-200), (1.,ldexp(1.,-1074))),
        ((0.,0.), (4.,0.), (1.,0.), (3.,20.), (1.,0.)),
        ((10.,0.), (20.,0.), (-10.,10.), (12.,10.), (12.,10.)),
    ):
        add(a,b,c,d,1,[(foot,(foot[0],0.))])
    rng = random.Random(24156)
    for _ in range(25):
        lon=rng.uniform(-180,180)
        a,b,c,d=tuple((lon,rng.uniform(-90,90)) for _ in range(4))
        la,ha=sorted((a[1],b[1]))
        lb,hb=sorted((c[1],d[1]))
        low, high = max(la,lb), min(ha,hb)
        witnesses = [((lon,low),(lon,high))] if low > high else [((lon,low),(lon,low))]
        add(a,b,c,d,1,witnesses)
        point_witness=(lon, min(hb,max(lb,a[1])))
        add(a,a,c,d,0,[(a,point_witness)])
    for p, a, b, endpoint in [
            ((71.852, 10.529), (71.852, 10.673), (71.706, 10.673), 0),
            ((-37.512, -51.12), (-38., -52.01), (-37.512, -51.42), 1),
            ((160., -3.), (179., 5.), (160., 4.), 1),
            ((-12., 90.), (167., -91. / 2), (-165., -51.), 0),
    ]:
        add(p, p, a, b, 0, [(p, (a, b)[endpoint])])
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render-native", "freeze", "check"))
    parser.add_argument("--native-capture", type=Path)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    rows = cases()
    sql = capture(rows, spheroid=True)
    if args.command == "render-native":
        print(sql, end="")
        return
    if args.command == "freeze":
        if args.native_capture is None or args.identity is None:
            parser.error("freeze requires an external native capture and build identity")
        identity = json.loads(args.identity.read_bytes())
        reference = identity["reference"]
        oracle_manifest.check_identity(reference)
        if reference.get("kind") != "native":
            raise ValueError("expected a native build identity")
        raw = args.native_capture.read_bytes()
    else:
        raw = (DIRECTORY / "native.jsonl").read_bytes()
    counts, defects = verify_native(rows, raw)
    fields = {
        "generator": "tools/spheroid_axis_fixture.py",
        "case_count": len(rows),
        "independent_model": "exact circular longitude membership and WGS84 bounded point inverse",
        "reference_defects": defects,
    }
    rendered = {"rows.tsv": rows_tsv(rows)}
    if args.command == "freeze":
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        (DIRECTORY / "rows.tsv").write_bytes(rendered["rows.tsv"])
        (DIRECTORY / "native.jsonl").write_bytes(raw)
        (DIRECTORY / "manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**fields, "reference": reference}, capture=sql))
    stored = json.loads((DIRECTORY / "manifest.json").read_text())
    if stored.get("reference", {}).get("kind") != "native":
        raise ValueError("expected native capture provenance")
    oracle_manifest.check(DIRECTORY, stored, fields=fields, rendered=rendered, capture=sql)
    print(f"{len(rows)} authored WGS84 axis comparisons, {dict(counts)}")


if __name__ == "__main__":
    main()
